"""RGB-only frozen Bi-Layout features and A/B prediction export."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from portallayout.datasets.zind_floor_dataset import safe_path
from portallayout.engine.single_view_prediction import load_bi_layout
from portallayout.models.cross_scene_matcher import OpeningSignalHead, resolve_enclosed_extended_depth
from portallayout.utils.room_feature_cache import content_hash, fingerprint, write_json_atomic

from .adapters import prediction_record, probability_candidates
from .data import validate_public_input
from .model import VisualOnlyOpeningHead


def export_frozen_features(inputs, raw_root, config, checkpoint, output_dir, device="cpu"):
    """Encode only public RGB inputs; every failed image remains in the index."""
    inputs = [validate_public_input(x) for x in inputs]
    if len({x["pano_id"] for x in inputs}) != len(inputs):
        raise ValueError("duplicate input pano ID")
    out = Path(output_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("feature output directory must be new or empty")
    contract = {"config_sha256": content_hash(config), "checkpoint_sha256": content_hash(checkpoint),
        "code_sha256": {str(Path(p).resolve()): content_hash(p) for p in (
            __file__, Path(__file__).resolve().parents[1] / "models/bi_layout.py",
            Path(__file__).resolve().parents[1] / "models/cross_scene_matcher.py")},
        "preprocess": {"mode": "RGB", "resize_wh": [1024, 512], "resize": "PIL_BICUBIC", "range": "0_1"},
        "matcher_features": {"pyramid_level": 2, "adaptive_pool_hw": [16, 64]},
        "branch_order": "extended_first", "uses_ground_truth": False, "dtype": "float32"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "features").mkdir()
    model, model_report = load_bi_layout(str(config), str(checkpoint), torch.device(device), True,
                                         strict_checkpoint=True)
    rows = []
    for view in inputs:
        path = safe_path(raw_root, view["image_relative_path"])
        entry = {"pano_id": view["pano_id"], "status": "input_missing"}
        if not path.is_file():
            rows.append(entry); continue
        try:
            with Image.open(path) as image:
                image = image.convert("RGB").resize((1024, 512), Image.BICUBIC)
                array = np.asarray(image, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
            with torch.inference_mode():
                result = model(tensor, return_features=True, return_feature_pyramid=True)
                enclosed, extended = resolve_enclosed_extended_depth(result, "extended_first")
                spatial = result["feature_2d_pyramid"][2]
                if spatial.shape[-2] < 16 or spatial.shape[-1] < 64:
                    raise ValueError("feature pyramid too small for matcher cache")
                spatial = F.adaptive_avg_pool2d(spatial, (16, 64))
            arrays = {"feature_1d": result["layout_feature"][0].float().cpu().numpy(),
                      "feature_2d": spatial[0].float().cpu().numpy(),
                      "depth_enclosed": enclosed[0].float().cpu().numpy(),
                      "depth_extended": extended[0].float().cpu().numpy(),
                      "ratio": result["ratio"][0].reshape(1).float().cpu().numpy()}
            if not all(np.isfinite(x).all() for x in arrays.values()):
                raise ValueError("nonfinite model output")
            name = hashlib.sha256(view["pano_id"].encode()).hexdigest() + ".npz"
            np.savez(out / "features" / name, **arrays)
            entry.update(status="ok", feature_file="features/" + name,
                         feature_sha256=content_hash(out / "features" / name), image_sha256=content_hash(path))
        except (OSError, ValueError, RuntimeError) as exc:
            entry.update(status="inference_failed", error=str(exc))
        rows.append(entry)
    index = {"schema_version": "opening-benchmark.features.v1", "contract": contract,
        "contract_fingerprint": fingerprint(contract), "backbone_checkpoint_sha256": contract["checkpoint_sha256"],
        "model_report": model_report, "items": rows}
    write_json_atomic(out / "index.json", index)
    return index


def _load_head(checkpoint_path, device):
    from .semantics import HEAD_TARGET_SEMANTICS, RAW_HEAD_TARGET_SEMANTICS
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    if checkpoint.get("schema_version") not in ("opening-benchmark.head-checkpoint.v1", "opening-benchmark.prior-ablation.v1"):
        raise ValueError("not an opening benchmark A/B checkpoint")
    if checkpoint.get("target_semantics") not in (HEAD_TARGET_SEMANTICS, RAW_HEAD_TARGET_SEMANTICS):
        raise ValueError("A/B checkpoint does not use the confirmed-open-door training contract")
    kind = checkpoint["model_type"]
    args = [checkpoint["feature_dim"], checkpoint["hidden_dim"], checkpoint["kernel_size"]]
    if kind == "A":
        head = OpeningSignalHead(*args, checkpoint["prior_strength"], checkpoint["prior_relative_scale"])
    elif kind == "B":
        head = VisualOnlyOpeningHead(*args)
    else:
        raise ValueError("unknown head model type")
    if checkpoint.get("schema_version") == "opening-benchmark.prior-ablation.v1":
        from .geometry_prior import GeometryPriorAblation
        head = GeometryPriorAblation(head, checkpoint["geometry_prior"])
    head.load_state_dict(checkpoint["state_dict"], strict=True)
    return head.to(device).eval(), checkpoint


def predict_from_cache(inputs, index, cache_root, checkpoint_path, threshold, min_width=2,
                       max_candidates=None, device="cpu"):
    inputs = [validate_public_input(x) for x in inputs]
    cache_root = Path(cache_root).resolve()
    head, checkpoint = _load_head(checkpoint_path, device)
    if (index["backbone_checkpoint_sha256"] != checkpoint["backbone_checkpoint_sha256"] or
            index["contract_fingerprint"] != checkpoint["cache_contract_fingerprint"]):
        raise ValueError("head checkpoint and backbone cache contract differ")
    lookup = {x["pano_id"]: x for x in index["items"]}
    if len(lookup) != len(index["items"]):
        raise ValueError("duplicate cached views")
    records = []
    for view in inputs:
        item = lookup.get(view["pano_id"])
        method = checkpoint["model_type"]
        base = (view["pano_id"], view["house_id"], view["floor_id"], method)
        if item is None or item.get("status") != "ok":
            records.append(prediction_record(*base, "input_missing" if item is None else item["status"]))
            continue
        try:
            path = (cache_root / item["feature_file"]).resolve()
            path.relative_to(cache_root)
            if content_hash(path) != item["feature_sha256"]:
                raise ValueError("feature tensor hash mismatch")
            with np.load(path, allow_pickle=False) as arrays:
                feature = torch.from_numpy(arrays["feature_1d"].astype(np.float32)).unsqueeze(0).to(device)
                enclosed = torch.from_numpy(arrays["depth_enclosed"].astype(np.float32)).unsqueeze(0).to(device)
                extended = torch.from_numpy(arrays["depth_extended"].astype(np.float32)).unsqueeze(0).to(device)
            with torch.inference_mode():
                prob = head(feature, enclosed, extended)["opening_probability"][0].cpu().numpy()
            candidates, dropped = probability_candidates(prob, threshold, min_width, max_candidates)
            records.append(prediction_record(*base, "ok" if candidates else "no_candidates", candidates,
                threshold=float(threshold), min_width_tokens=min_width, max_candidates=max_candidates,
                dropped_candidates=dropped, probability=prob.tolist(), checkpoint_sha256=content_hash(checkpoint_path)))
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            records.append(prediction_record(*base, "inference_failed", error=str(exc)))
    return records
