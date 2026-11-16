"""House-isolated adapted DQ training and standalone RGB inference."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from portallayout.datasets.zind_floor_dataset import safe_path
from portallayout.utils.room_feature_cache import content_hash, fingerprint, write_json_atomic
from .adapters import dq_candidates, prediction_record
from .data import validate_public_input
from .dq import UPSTREAM_COMMIT, UPSTREAM_MODEL_SHA256, decode_dq, dq_loss, load_architecture, reviewed_door_targets
from .model import supervised_tokens
from .resume import random_state, resume_epoch, save_atomic
from .semantics import DQ_TARGET_SEMANTICS, target_instance

RAW_DQ_TARGET_SEMANTICS = "zind_layout_raw_doors_all_states_unreviewed"


class DoorDataset(Dataset):
    def __init__(self, labels, raw_root, channel_order, raw_zind=False):
        if channel_order not in ("BGR", "RGB"):
            raise ValueError("channel order must be BGR or RGB")
        self.raw_root, self.channel_order = Path(raw_root).resolve(), channel_order
        self.rows, self.skipped = [], []
        for label in labels:
            if raw_zind and label.get("label_source") != "zind_layout_raw_projected_not_human_verified":
                raise ValueError("raw ZInD mode requires raw projected labels")
            if not raw_zind and label.get("review_status") != "reviewed":
                raise ValueError("DQ training requires reviewed images")
            if raw_zind and label.get("source_issues"):
                self.skipped.append({"pano_id": label["pano_id"], "reason": "source_issues", "details": label["source_issues"]}); continue
            try:
                targets = reviewed_door_targets(label, raw_zind=True) if raw_zind else reviewed_door_targets(label)
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                if not raw_zind: raise
                self.skipped.append({"pano_id": label["pano_id"], "reason": "invalid_door_geometry", "details": str(exc)}); continue
            if raw_zind:
                valid = np.ones(1024, dtype=bool)
            else:
                _, valid = supervised_tokens(label, 1024)
            if not valid.any():
                self.skipped.append(label["pano_id"]); continue
            path = safe_path(self.raw_root, label["image_relative_path"])
            if not path.is_file(): raise FileNotFoundError(str(path))
            self.rows.append((label["pano_id"], path, targets, valid))
        if not self.rows:
            raise ValueError("no reviewed DQ supervision")

    def __len__(self): return len(self.rows)

    def __getitem__(self, index):
        uid, path, targets, valid = self.rows[index]
        with Image.open(path) as image:
            arr = np.asarray(image.convert("RGB").resize((1024, 512), Image.BILINEAR), dtype=np.float32) / 255
        if self.channel_order == "BGR": arr = arr[:, :, ::-1]
        return {"pano_id": uid, "image": torch.from_numpy(arr.transpose(2, 0, 1).copy()),
                "targets": targets, "valid": torch.from_numpy(valid)}


def collate_dq(rows):
    return {"pano_id": [x["pano_id"] for x in rows], "image": torch.stack([x["image"] for x in rows]),
            "targets": [x["targets"] for x in rows], "valid": torch.stack([x["valid"] for x in rows])}


def _epoch(model, loader, optimizer, device, train, radius, progress_path=None, epoch_number=None, total_epochs=None):
    model.train(train)
    loss_sum, images = 0.0, 0
    with torch.set_grad_enabled(train):
        for batch_index, batch in enumerate(loader, 1):
            image, valid = batch["image"].to(device), batch["valid"].to(device)
            if train: optimizer.zero_grad()
            logits, boxes = model(image)
            loss = dq_loss(logits, boxes, batch["targets"], valid, radius)
            if train:
                loss["loss_total"].backward()
                optimizer.step()
            loss_sum += float(loss["loss_total"].detach()) * len(image)
            images += len(image)
            if progress_path and (batch_index == 1 or batch_index % 100 == 0):
                write_json_atomic(progress_path, {"status": "running", "phase": "training" if train else "selection",
                    "epoch": epoch_number, "completed_epochs": epoch_number - 1, "total_epochs": total_epochs,
                    "batch": batch_index, "batches_in_epoch": len(loader), "target_semantics": RAW_DQ_TARGET_SEMANTICS})
    return {"loss": loss_sum / images, "images": images}


def train_dq(train_labels, val_labels, protocol, raw_root, upstream_model_file, output,
             seed=123, epochs=50, batch_size=1, lr=.00035, radius=29, device="cpu",
             channel_order="BGR", imagenet_state_path=None, provenance=None,
             diagnostic_allow_unverified=False, artifact_hashes=None, resume=False, raw_zind=False,
             early_stop_patience=None, min_epochs=1):
    if epochs < 1 or batch_size < 1 or lr <= 0: raise ValueError("invalid training settings")
    if early_stop_patience is not None and (type(early_stop_patience) is not int or early_stop_patience < 1):
        raise ValueError("early stopping patience must be a positive integer")
    if type(min_epochs) is not int or not 1 <= min_epochs <= epochs:
        raise ValueError("min_epochs must be between 1 and epochs")
    roles = {k: set(map(str, protocol[k])) for k in ("fit", "selection", "calibration", "test_candidate")}
    if any(a & b for i, a in enumerate(roles.values()) for b in list(roles.values())[i+1:]):
        raise ValueError("house protocol overlaps")
    for labels, role in ((train_labels, "fit"), (val_labels, "selection")):
        if not labels or any(x["house_id"] not in roles[role] for x in labels):
            raise ValueError("DQ labels not confined to " + role + " houses")
        if not any(i.get("category") == "door" and (raw_zind or target_instance(i)) for x in labels for i in x.get("instances", [])):
            raise ValueError("DQ " + role + " has no confirmed visible open door")
    train_ids, val_ids = {x["pano_id"] for x in train_labels}, {x["pano_id"] for x in val_labels}
    if len(train_ids) != len(train_labels) or len(val_ids) != len(val_labels) or train_ids & val_ids:
        raise ValueError("duplicate or overlapping DQ images")
    provenance = provenance or {}
    init_sha = content_hash(imagenet_state_path) if imagenet_state_path else None
    if imagenet_state_path and provenance.get("checkpoint_sha256") != init_sha:
        raise ValueError("DQ initialization provenance hash mismatch")
    pretrained_houses = set(map(str, provenance.get("training_house_ids", [])))
    overlap = pretrained_houses & (roles["selection"] | roles["calibration"] | roles["test_candidate"])
    init_verified = not imagenet_state_path or (provenance.get("training_house_inventory_complete") is True and bool(provenance.get("evidence")))
    ready = init_verified and not overlap and protocol.get("test_freshness_status") == "audit_complete"
    if not ready and not diagnostic_allow_unverified:
        raise ValueError("DQ initialization exposure or test freshness unverified")
    if raw_zind:
        train_data, val_data = DoorDataset(train_labels, raw_root, channel_order, raw_zind=True), DoorDataset(val_labels, raw_root, channel_order, raw_zind=True)
    else:
        train_data, val_data = DoorDataset(train_labels, raw_root, channel_order), DoorDataset(val_labels, raw_root, channel_order)
    if not any(targets for _, _, targets, _ in train_data.rows) or not any(targets for _, _, targets, _ in val_data.rows):
        if raw_zind: raise ValueError("raw ZInD train and selection must each contain valid door targets")
    out = Path(output).resolve()
    if out.exists() and any(out.iterdir()) and not resume: raise ValueError("DQ output must be new or empty")
    if resume and not (out / "last.pt").is_file(): raise ValueError("resume requires an existing last.pt")
    out.mkdir(parents=True, exist_ok=True)
    image_hashes = {uid: content_hash(path) for dataset in (train_data, val_data)
                    for uid, path, _, _ in dataset.rows}
    if resume:
        if not (out / "image_hashes.json").is_file() or json.loads((out / "image_hashes.json").read_text()) != image_hashes:
            raise ValueError("DQ image content changed since checkpoint")
    else: write_json_atomic(out / "image_hashes.json", image_hashes)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = load_architecture(upstream_model_file, imagenet_state_path).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(.9, .999))
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=collate_dq, generator=generator)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, collate_fn=collate_dq)
    metadata = {"schema_version": "opening-benchmark.dq-checkpoint.v1", "model_type": "D",
        "upstream_commit": UPSTREAM_COMMIT, "upstream_model_sha256": UPSTREAM_MODEL_SHA256,
        "implementation": "adapted_empty_targets_circular_matching", "channel_order": channel_order,
        "target_semantics": RAW_DQ_TARGET_SEMANTICS if raw_zind else DQ_TARGET_SEMANTICS,
        "seed": seed, "training_house_ids": sorted({x["house_id"] for x in train_labels}),
        "selection_house_ids": sorted({x["house_id"] for x in val_labels}), "initialization_sha256": init_sha,
        "artifact_hashes": dict(artifact_hashes or {}), "input_images_fingerprint": fingerprint(image_hashes),
        "audit_status": "declared_disjoint_requires_evidence_review" if ready else "diagnostic_unverified_exposure",
        "initialization_house_overlap": sorted(overlap), "skipped_train_no_supervision": train_data.skipped,
        "skipped_selection_no_supervision": val_data.skipped,
        "settings": {"epochs": epochs, "batch_size": batch_size, "lr": lr, "radius": radius},
        "resume_contract": {"device": str(device), "train_labels": fingerprint(train_labels),
                            "selection_labels": fingerprint(val_labels), "protocol": fingerprint(protocol),
                            "provenance": fingerprint(provenance)},
        "parameter_count": sum(p.numel() for p in model.parameters())}
    history, best = [], float("inf")
    if early_stop_patience is not None:
        metadata["settings"].update(early_stop_patience=early_stop_patience, min_epochs=min_epochs,
                                    early_stop_metric="selection_loss", min_delta=0.0)
    start_epoch = 0
    if resume: start_epoch, history, best = resume_epoch(out / "last.pt", metadata, model, optimizer, generator, device)
    stale_epochs, observed_best = 0, float("inf")
    for entry in history:
        value = entry["selection"]["loss"]
        if value < observed_best: observed_best, stale_epochs = value, 0
        else: stale_epochs += 1
    if early_stop_patience is not None and start_epoch >= min_epochs and stale_epochs >= early_stop_patience:
        write_json_atomic(out / "status.json", {"status": "early_stopped", "phase": "complete",
            "epoch": start_epoch, "completed_epochs": start_epoch, "total_epochs": epochs,
            "stale_epochs": stale_epochs, "target_semantics": metadata["target_semantics"]})
        return dict(metadata, history=history, best_selection_loss=best, status="early_stopped")
    if start_epoch == epochs:
        return dict(metadata, history=history, best_selection_loss=best, status="complete")
    for epoch in range(start_epoch, epochs):
        if raw_zind:
            fit = _epoch(model, train_loader, optimizer, device, True, radius, out / "status.json", epoch + 1, epochs)
            selection = _epoch(model, val_loader, None, device, False, radius, out / "status.json", epoch + 1, epochs)
        else:
            fit = _epoch(model, train_loader, optimizer, device, True, radius)
            selection = _epoch(model, val_loader, None, device, False, radius)
        if not math.isfinite(selection["loss"]) or not math.isfinite(fit["loss"]):
            raise ValueError("nonfinite training or selection loss")
        history.append({"epoch": epoch+1, "fit": fit, "selection": selection})
        is_best = selection["loss"] < best
        stale_epochs = 0 if is_best else stale_epochs + 1
        best = min(best, selection["loss"])
        early_stopped = early_stop_patience is not None and epoch + 1 >= min_epochs and stale_epochs >= early_stop_patience
        training_status = "early_stopped" if early_stopped else "complete" if epoch + 1 == epochs else "running"
        payload = dict(metadata, epoch=epoch+1, state_dict=model.state_dict(), history=history,
                       optimizer_state=optimizer.state_dict(), random_state=random_state(generator, device),
                       best_selection_loss=best)
        if is_best: save_atomic(out / "best.pt", payload)
        save_atomic(out / "last.pt", payload)
        write_json_atomic(out / "training_report.json", dict(metadata, history=history, status=training_status, stale_epochs=stale_epochs))
        if raw_zind:
            write_json_atomic(out / "status.json", {"status": training_status,
                "phase": "epoch_completed", "epoch": epoch + 1, "completed_epochs": epoch + 1,
                "total_epochs": epochs, "stale_epochs": stale_epochs, "target_semantics": RAW_DQ_TARGET_SEMANTICS})
        if early_stopped: break
    return dict(metadata, history=history, best_selection_loss=best, status=training_status)


def predict_dq(inputs, raw_root, upstream_model_file, checkpoint_path, threshold, radius=29, device="cpu"):
    inputs = [validate_public_input(x) for x in inputs]
    payload = torch.load(str(checkpoint_path), map_location="cpu")
    if payload.get("schema_version") != "opening-benchmark.dq-checkpoint.v1":
        raise ValueError("standalone inference requires an adapted DQ checkpoint")
    if payload.get("target_semantics") not in (DQ_TARGET_SEMANTICS, RAW_DQ_TARGET_SEMANTICS):
        raise ValueError("unknown DQ checkpoint target semantics; expected confirmed-open-door or raw ZInD contract")
    if payload.get("upstream_model_sha256") != UPSTREAM_MODEL_SHA256:
        raise ValueError("DQ checkpoint architecture identity mismatch")
    channel_order = payload["channel_order"]
    model = load_architecture(upstream_model_file).to(device)
    model.load_state_dict(payload["state_dict"], strict=True); model.eval()
    sha = content_hash(checkpoint_path)
    result = []
    for view in inputs:
        base = (view["pano_id"], view["house_id"], view["floor_id"], "D")
        path = safe_path(raw_root, view["image_relative_path"])
        if not path.is_file():
            result.append(prediction_record(*base, "input_missing")); continue
        try:
            with Image.open(path) as image:
                arr = np.asarray(image.convert("RGB").resize((1024, 512), Image.BILINEAR), dtype=np.float32)/255
            if channel_order == "BGR": arr = arr[:, :, ::-1]
            x = torch.from_numpy(arr.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
            with torch.inference_mode():
                logits, boxes = model(x)
            peaks = decode_dq(logits[0, 0].cpu().numpy(), boxes[0].cpu().numpy(), threshold, radius)
            try:
                candidates = dq_candidates(peaks)
            except ValueError as exc:
                result.append(prediction_record(*base, "conversion_failed", raw_peaks=peaks,
                                                error=str(exc), checkpoint_sha256=sha)); continue
            result.append(prediction_record(*base, "ok" if candidates else "no_candidates", candidates,
                checkpoint_sha256=sha, threshold=threshold, radius=radius, channel_order=channel_order,
                invalid_vertical_count=sum(c["raw_coordinates"]["vertical_status"] == "invalid" for c in candidates),
                score_semantics="sigmoid_of_native_column_logit", target_semantics=payload["target_semantics"]))
        except (OSError, RuntimeError, ValueError) as exc:
            result.append(prediction_record(*base, "inference_failed", error=str(exc), checkpoint_sha256=sha))
    return result


def preflight_dq(upstream_model_file, output, device="cpu"):
    """One synthetic forward/backward, with no optimizer or real data access."""
    output = Path(output)
    if output.exists(): raise ValueError("refusing to overwrite DQ preflight report")
    if device.startswith("cuda") and not torch.cuda.is_available(): raise ValueError("CUDA unavailable")
    if device.startswith("cuda"): torch.cuda.reset_peak_memory_stats()
    model = load_architecture(upstream_model_file).to(device).train()
    image = torch.zeros((1, 3, 512, 1024), device=device)
    logits, boxes = model(image)
    targets = [[{"u": .2, "box": [.3, .8, .1, .3, .8]}]]
    loss = dq_loss(logits, boxes, targets, torch.ones((1, 1024), dtype=torch.bool, device=device))["loss_total"]
    loss.backward()
    if device.startswith("cuda"): torch.cuda.synchronize()
    finite = bool(torch.isfinite(loss).item()) and all(torch.isfinite(x.grad).all().item() for x in model.parameters() if x.grad is not None)
    result = {"schema_version": "opening-benchmark.dq-preflight.v1", "status": "passed" if finite else "failed_nonfinite",
        "synthetic_only": True, "real_images_used": False, "optimizer_updates": 0,
        "input_shape": [1, 3, 512, 1024], "logits_shape": list(logits.shape), "boxes_shape": list(boxes.shape),
        "device": device, "dtype": "float32", "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda, "gpu_name": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if device.startswith("cuda") else None,
        "upstream_model_sha256": content_hash(upstream_model_file),
        "limitation": "synthetic gradient check excludes optimizer state and does not measure real training time or memory"}
    write_json_atomic(output, result)
    return result
