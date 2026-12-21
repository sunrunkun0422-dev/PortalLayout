"""Frozen-feature A/B training for explicitly reviewed single-view labels."""
from __future__ import annotations

import copy
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from portallayout.models.cross_scene_matcher import OpeningSignalHead
from portallayout.utils.room_feature_cache import content_hash, fingerprint, write_json_atomic
from .model import VisualOnlyOpeningHead, masked_opening_loss, supervised_tokens, raw_zind_supervised_tokens
from .resume import random_state, resume_epoch, save_atomic
from .semantics import HEAD_TARGET_SEMANTICS, RAW_HEAD_TARGET_SEMANTICS, target_instance


def create_controlled_heads(feature_dim, hidden_dim=128, kernel_size=5,
                            prior_strength=4.0, prior_relative_scale=0.1, seed=123):
    """Initialize common feature/context weights identically for A and B."""
    torch.manual_seed(seed)
    geometry = OpeningSignalHead(feature_dim, hidden_dim, kernel_size,
                                 prior_strength, prior_relative_scale)
    visual = VisualOnlyOpeningHead(feature_dim, hidden_dim, kernel_size)
    with torch.no_grad():
        visual.feature_norm.load_state_dict(geometry.feature_norm.state_dict())
        visual.input_projection.weight.copy_(geometry.input_projection.weight[:, :feature_dim, :])
        visual.input_projection.bias.copy_(geometry.input_projection.bias)
        visual.context.load_state_dict(geometry.context.state_dict())
        visual.output.load_state_dict(geometry.output.state_dict())
    return geometry, visual


def audit_training_inputs(train_labels, val_labels, cache_index, protocol, provenance,
                          diagnostic_allow_unverified=False, raw_zind=False):
    """Check identities and declared exposure before loading any feature tensors."""
    if cache_index.get("schema_version") != "opening-benchmark.features.v1":
        raise ValueError("invalid feature cache schema")
    roles = {key: set(map(str, protocol[key])) for key in ("fit", "selection", "calibration", "test_candidate")}
    if any(a & b for i, a in enumerate(roles.values()) for b in list(roles.values())[i+1:]):
        raise ValueError("house protocol overlaps")
    for group, role in ((train_labels, "fit"), (val_labels, "selection")):
        if not group or any(str(x["house_id"]) not in roles[role] for x in group):
            raise ValueError(role + " labels not confined to declared houses")
        if raw_zind and any(x.get("label_source") != "zind_layout_raw_projected_not_human_verified" or x.get("source_issues") for x in group):
            raise ValueError(role + " contains invalid raw ZInD annotations")
        if not raw_zind and any(x.get("review_status") != "reviewed" for x in group):
            raise ValueError(role + " contains images without explicit review")
        if not any(i.get("category") == "door" and (raw_zind or target_instance(i)) for x in group for i in x.get("instances", [])):
            raise ValueError(role + " has no confirmed visible open door")
    train_ids = {x["pano_id"] for x in train_labels}
    val_ids = {x["pano_id"] for x in val_labels}
    if len(train_ids) != len(train_labels) or len(val_ids) != len(val_labels) or train_ids & val_ids:
        raise ValueError("duplicate or overlapping images")
    items = cache_index.get("items", [])
    item_map = {x["pano_id"]: x for x in items}
    if len(item_map) != len(items) or not train_ids.union(val_ids) <= set(item_map):
        raise ValueError("feature cache does not cover unique requested inputs")
    if any(item_map[x].get("status") != "ok" for x in train_ids | val_ids):
        raise ValueError("requested feature cache contains failed inputs")
    checkpoint_hash = cache_index.get("backbone_checkpoint_sha256")
    if provenance.get("checkpoint_sha256") != checkpoint_hash:
        raise ValueError("backbone provenance and cache checkpoint differ")
    source_houses = set(map(str, provenance.get("training_house_ids", [])))
    selection_houses = set(map(str, provenance.get("model_selection_house_ids", [])))
    overlap = (source_houses & (roles["selection"] | roles["calibration"] | roles["test_candidate"])) | \
              (selection_houses & (roles["calibration"] | roles["test_candidate"]))
    audit_ready = (provenance.get("training_house_inventory_complete") is True and
                   provenance.get("model_selection_house_inventory_complete") is True and
                   bool(provenance.get("evidence")) and not overlap and
                   protocol.get("test_freshness_status") == "audit_complete")
    if not audit_ready and not diagnostic_allow_unverified:
        raise ValueError("backbone exposure or test freshness unverified; diagnostic override required")
    return {"status": "declaration_disjoint_requires_evidence_review" if audit_ready else "diagnostic_unverified_exposure",
            "backbone_house_overlap": sorted(overlap),
            "note": "provided provenance is a declaration, not independent verification"}


class FrozenFeatureDataset(Dataset):
    def __init__(self, labels, cache_index, cache_root, raw_zind=False):
        self.labels = list(labels)
        self.cache_root = Path(cache_root).resolve()
        mapping = {x["pano_id"]: x for x in cache_index["items"]}
        self.rows = []
        self.skipped_no_supervision = []
        for label in self.labels:
            entry = mapping[label["pano_id"]]
            path = (self.cache_root / entry["feature_file"]).resolve()
            path.relative_to(self.cache_root)
            if not path.is_file() or content_hash(path) != entry["feature_sha256"]:
                raise ValueError("feature cache missing or corrupt: " + str(path))
            with np.load(path, allow_pickle=False) as data:
                feature = np.asarray(data["feature_1d"], dtype=np.float32)
                enclosed = np.asarray(data["depth_enclosed"], dtype=np.float32)
                extended = np.asarray(data["depth_extended"], dtype=np.float32)
            if feature.ndim != 2 or enclosed.shape != (len(feature),) or extended.shape != (len(feature),):
                raise ValueError("invalid cached feature shape")
            if not all(np.isfinite(x).all() for x in (feature, enclosed, extended)):
                raise ValueError("nonfinite cached features")
            target, valid = (raw_zind_supervised_tokens(label, len(feature)) if raw_zind else supervised_tokens(label, len(feature)))
            if not valid.any():
                self.skipped_no_supervision.append(label["pano_id"])
                continue
            self.rows.append((label["pano_id"], feature, enclosed, extended, target, valid))
        if not self.rows:
            raise ValueError("no reviewed supervised tokens in dataset")
        shapes = {(x[1].shape[0], x[1].shape[1]) for x in self.rows}
        if len(shapes) != 1:
            raise ValueError("feature shapes differ")
        self.token_count, self.feature_dim = next(iter(shapes))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        uid, feature, enclosed, extended, target, valid = self.rows[idx]
        return {"pano_id": uid, "feature": torch.from_numpy(feature),
                "enclosed": torch.from_numpy(enclosed), "extended": torch.from_numpy(extended),
                "target": torch.from_numpy(target), "valid": torch.from_numpy(valid)}


def _epoch(model, loader, optimizer, device, seed, train, progress_path=None, epoch_number=None, total_epochs=None):
    model.train(train)
    rng = np.random.default_rng(seed)
    total, count, tokens = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for batch_index, batch in enumerate(loader, 1):
            feature = batch["feature"].to(device)
            enclosed = batch["enclosed"].to(device)
            extended = batch["extended"].to(device)
            target = batch["target"].to(device)
            valid = batch["valid"].to(device)
            if train:
                # Identical deterministic augmentation stream for the paired A/B run.
                for index in range(len(feature)):
                    shift, flip = int(rng.integers(0, feature.shape[1])), bool(rng.integers(0, 2))
                    for tensor in (feature, enclosed, extended, target, valid):
                        sample = torch.roll(tensor[index], shift, dims=0)
                        tensor[index] = sample.flip(0) if flip else sample
                optimizer.zero_grad()
            output = model(feature, enclosed, extended)
            loss = masked_opening_loss(output["opening_logits"], target, valid)
            if train:
                loss["loss_total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            total += float(loss["loss_total"].detach()) * len(feature)
            count += len(feature)
            tokens += loss["supervised_tokens"]
            if progress_path and (batch_index == 1 or batch_index % 25 == 0):
                write_json_atomic(progress_path, {"status":"running", "phase":"training" if train else "selection",
                    "epoch":epoch_number, "completed_epochs":epoch_number-1, "total_epochs":total_epochs,
                    "batch":batch_index, "batches_in_epoch":len(loader)})
    return {"loss": total / count, "images": count, "supervised_tokens": tokens}


def train_head(train_labels, val_labels, cache_index, cache_root, protocol, provenance,
               output_dir, model_type, seed=123, epochs=25, batch_size=64, lr=1e-3,
               device="cpu", diagnostic_allow_unverified=False, artifact_hashes=None, resume=False,
               raw_zind=False, initial_head_path=None, early_stop_patience=None, min_epochs=1,
               geometry_prior="fixed", dataset_type=None):
    if model_type not in ("A", "B") or epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("invalid training settings")
    if raw_zind and model_type != "A": raise ValueError("raw ZInD mode currently supports A")
    if early_stop_patience is not None and (type(early_stop_patience) is not int or early_stop_patience < 1): raise ValueError("invalid early stop patience")
    if type(min_epochs) is not int or not 1 <= min_epochs <= epochs: raise ValueError("invalid minimum epochs")
    audit = audit_training_inputs(train_labels, val_labels, cache_index, protocol, provenance,
                                  diagnostic_allow_unverified, raw_zind=raw_zind)
    dataset_type = dataset_type or FrozenFeatureDataset
    train_data = dataset_type(train_labels, cache_index, cache_root, raw_zind=True) if raw_zind else dataset_type(train_labels, cache_index, cache_root)
    val_data = dataset_type(val_labels, cache_index, cache_root, raw_zind=True) if raw_zind else dataset_type(val_labels, cache_index, cache_root)
    if (train_data.token_count, train_data.feature_dim) != (val_data.token_count, val_data.feature_dim):
        raise ValueError("train/selection feature shapes differ")
    out = Path(output_dir).resolve()
    if out.exists() and any(out.iterdir()) and not resume:
        raise ValueError("training output directory must be new or empty")
    if resume and not (out / "last.pt").is_file(): raise ValueError("resume requires an existing last.pt")
    out.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    a, b = create_controlled_heads(train_data.feature_dim, seed=seed)
    model = (a if model_type == "A" else b).to(device)
    initial_head_sha256 = None
    if initial_head_path:
        if model_type != "A": raise ValueError("legacy initialization is only supported for A")
        initial_head_sha256 = content_hash(initial_head_path)
        initial = torch.load(str(initial_head_path), map_location="cpu")
        expected = {"feature_dim":train_data.feature_dim, "hidden_dim":128, "kernel_size":5, "prior_strength":4.0, "prior_relative_scale":0.1, "branch_order":"extended_first"}
        if any(initial.get("model", {}).get(k) != v for k,v in expected.items()): raise ValueError("legacy opening head contract mismatch")
        model.load_state_dict(initial["opening_head_state_dict"], strict=True)
    if geometry_prior != "fixed":
        if model_type != "A":
            raise ValueError("geometry prior ablation requires the A detector")
        from .geometry_prior import GeometryPriorAblation
        model = GeometryPriorAblation(model, geometry_prior).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    history, best_loss = [], float("inf")
    metadata = {"schema_version": "opening-benchmark.head-checkpoint.v1", "model_type": model_type,
        "seed": seed, "feature_dim": train_data.feature_dim, "hidden_dim": 128, "kernel_size": 5,
        "target_semantics": RAW_HEAD_TARGET_SEMANTICS if raw_zind else HEAD_TARGET_SEMANTICS,
        "prior_strength": 4.0, "prior_relative_scale": 0.1, "token_count": train_data.token_count,
        "backbone_checkpoint_sha256": cache_index["backbone_checkpoint_sha256"],
        "cache_contract_fingerprint": cache_index["contract_fingerprint"], "audit": audit,
        "training_house_ids": sorted({x["house_id"] for x in train_labels}),
        "selection_house_ids": sorted({x["house_id"] for x in val_labels}),
        "artifact_hashes": dict(artifact_hashes or {}),
        "skipped_train_no_supervision": train_data.skipped_no_supervision,
        "skipped_selection_no_supervision": val_data.skipped_no_supervision,
        "settings": {"epochs": epochs, "batch_size": batch_size, "lr": lr, "weight_decay": 1e-4},
        "resume_contract": {"device": str(device), "train_labels": fingerprint(train_labels),
                            "selection_labels": fingerprint(val_labels), "cache_index": fingerprint(cache_index),
                            "protocol": fingerprint(protocol), "provenance": fingerprint(provenance)},
        "parameter_count": sum(p.numel() for p in model.parameters())}
    if geometry_prior != "fixed":
        metadata["geometry_prior"] = geometry_prior
        metadata["schema_version"] = "opening-benchmark.prior-ablation.v1"
    if initial_head_path: metadata["initial_head_sha256"] = initial_head_sha256
    if early_stop_patience is not None: metadata["settings"].update(early_stop_patience=early_stop_patience, min_epochs=min_epochs, early_stop_metric="selection_loss", min_delta=0.0)
    start_epoch = 0
    if resume:
        start_epoch, history, best_loss = resume_epoch(out / "last.pt", metadata, model, optimizer, generator, device)
    stale_epochs, observed_best = 0, float("inf")
    for entry in history:
        if entry["selection"]["loss"] < observed_best: observed_best, stale_epochs = entry["selection"]["loss"], 0
        else: stale_epochs += 1
    if early_stop_patience is not None and start_epoch >= min_epochs and stale_epochs >= early_stop_patience:
        return dict(metadata, history=history, best_selection_loss=best_loss, status="early_stopped")
    if start_epoch == epochs: return dict(metadata, history=history, best_selection_loss=best_loss, status="complete")
    for epoch in range(start_epoch, epochs):
        if raw_zind:
            train_result = _epoch(model, train_loader, optimizer, device, seed + epoch, True, out / "status.json", epoch + 1, epochs)
            val_result = _epoch(model, val_loader, None, device, seed + epoch, False, out / "status.json", epoch + 1, epochs)
        else:
            train_result = _epoch(model, train_loader, optimizer, device, seed + epoch, True)
            val_result = _epoch(model, val_loader, None, device, seed + epoch, False)
        if not math.isfinite(train_result["loss"]) or not math.isfinite(val_result["loss"]): raise ValueError("nonfinite head loss")
        history.append({"epoch": epoch + 1, "fit": train_result, "selection": val_result})
        is_best = val_result["loss"] < best_loss
        stale_epochs = 0 if is_best else stale_epochs + 1
        best_loss = min(best_loss, val_result["loss"])
        stopped = early_stop_patience is not None and epoch + 1 >= min_epochs and stale_epochs >= early_stop_patience
        status = "early_stopped" if stopped else "complete" if epoch + 1 == epochs else "running"
        checkpoint = dict(metadata, epoch=epoch + 1, state_dict=model.state_dict(), history=copy.deepcopy(history),
                          optimizer_state=optimizer.state_dict(), random_state=random_state(generator, device),
                          best_selection_loss=best_loss)
        if is_best: save_atomic(out / "best.pt", checkpoint)
        save_atomic(out / "last.pt", checkpoint)
        write_json_atomic(out / "training_report.json", dict(metadata, history=history, status=status, stale_epochs=stale_epochs))
        if raw_zind:
            write_json_atomic(out / "status.json", {"status":status,"phase":"epoch_completed","epoch":epoch+1,
                "completed_epochs":epoch+1,"total_epochs":epochs,"stale_epochs":stale_epochs})
        if stopped: break
    return dict(metadata, history=history, best_selection_loss=best_loss, status=status)
