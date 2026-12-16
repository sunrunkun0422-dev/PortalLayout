"""Four posed panoramas to single-view 1D depth and finite opening observations."""
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from portallayout.datasets.zind_pair_mining import zind_transform_matrix
from portallayout.geometry.candidate_local_portal_geometry import (
    bi_to_zind, estimate_candidate_local_portal_geometry, panorama_ray,
)

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "checkpoints/End_To_End/zind_observable_v1/best1_balanced_seed123_20260910/best.pt"
CHECKPOINT_SHA256 = "863af5221762b30a13e09d4d2581ffebe8a56b58ba09e086e8b249ccd2e3c1b9"
OPENING_THRESHOLD = 0.47


@lru_cache(maxsize=1)
def _models(device):
    import torch
    from tools.evaluate_zind_portal_geometry_val import parse_args, _load_models

    checksum = hashlib.sha256()
    with CHECKPOINT.open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            checksum.update(block)
    if checksum.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("unexpected September 2026 joint frontend checkpoint")
    config = parse_args(["--checkpoint", str(CHECKPOINT)])
    backbone, matcher, threshold, _ = _load_models(config, torch.device(device))
    if not np.isclose(threshold["value"], OPENING_THRESHOLD):
        raise ValueError("checkpoint opening threshold differs from the frozen contract")
    return backbone, matcher.opening_head


def world_rays(count, rotation):
    """World XY rays for ERP column centers. Positive native ZInD yaw is CCW."""
    local = np.stack([panorama_ray(i, count) for i in range(count)])
    matrix = zind_transform_matrix({"scale": 1, "rotation": rotation, "translation": [0, 0]})
    return bi_to_zind(local) @ matrix[:2, :2].T


def _observation(view, enclosed, extended, probability, intervals, ratio):
    center = np.asarray(view["center"], dtype=float)
    height = float(view["camera_height_m"])
    yaw = float(view["rotation"])
    if center.shape != (2,) or height <= 0 or not np.isfinite([*center, height, yaw]).all():
        raise ValueError("invalid metric horizontal pose or camera height")
    if not np.isfinite([enclosed, extended, probability]).all():
        raise ValueError("nonfinite 1D prediction")
    count = len(enclosed)
    enclosed = np.maximum(np.abs(enclosed), 1e-3) * height
    extended = np.maximum(np.abs(extended), 1e-3) * height
    rays = world_rays(count, yaw)
    local = np.stack([panorama_ray(i, count) for i in range(count)]) * enclosed[:, None]
    matrix = zind_transform_matrix({"rotation": yaw, "scale": 1, "translation": center})
    openings = []
    for start, end in intervals:
        tokens = (np.arange((end - start) % count + 1) + start) % count
        geometry = estimate_candidate_local_portal_geometry(local, [start, end], count, probability)
        if not geometry.geometry_valid:
            continue
        segment = np.asarray(geometry.primary.endpoints_local_zind_xy) @ matrix[:2, :2].T + center
        openings.append({"endpoints": segment.tolist(), "confidence": float(probability[tokens].mean()),
                         "interval": [start, end]})
    # The pretrained target is (ceiling_height - camera_height) / camera_height.
    ceiling = height * (1. + ratio) if np.isfinite(ratio) and ratio > 0 else None
    return {"center": center.tolist(), "rays": rays.tolist(), "enclosed": enclosed.tolist(),
            "extended": extended.tolist(), "openings": openings, "detected_intervals": len(intervals),
            "raw_intervals": [list(pair) for pair in intervals], "opening_probability": probability.tolist(),
            "ceiling_m": ceiling}


def predict(views, device="cuda"):
    """Read four RGBs and known poses. Only the backbone and 1D opening head run."""
    import torch
    from portallayout.models.cross_scene_matcher import (
        opening_probabilities_to_intervals, resolve_enclosed_extended_depth,
    )

    if len(views) != 4:
        raise ValueError("exactly four posed panoramas required")
    model, head = _models(str(device))
    result = []
    with torch.inference_mode():
        for view in views:
            with Image.open(view["image_path"]) as image:
                rgb = image.convert("RGB").resize((1024, 512), getattr(Image, "Resampling", Image).BICUBIC)
                array = np.asarray(rgb, dtype=np.float32) / 255.
            tensor = torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
            output = model(tensor, return_features=True)
            closed, visible = resolve_enclosed_extended_depth(output, "extended_first")
            probability = head(output["layout_feature"], closed, visible)["opening_probability"][0].cpu()
            intervals = opening_probabilities_to_intervals(probability, OPENING_THRESHOLD, 2, 12)
            result.append(_observation(view, closed[0].cpu().numpy(), visible[0].cpu().numpy(),
                                       probability.numpy(), intervals, float(output["ratio"].item())))
    return result
