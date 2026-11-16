"""DQ-HorizonNet bridge with offline weights and empty-target handling.

The upstream architecture is loaded from a separately obtained, pinned source
file; no network access, Lightning import, or pretrained-weight download occurs.
Training and inference below are an explicitly adapted implementation.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import maximum_filter1d
from scipy.optimize import linear_sum_assignment

from portallayout.utils.room_feature_cache import content_hash
from .circular import CircularInterval
from .data import project_segment
from .model import supervised_tokens
from .semantics import target_instance


UPSTREAM_COMMIT = "1f6569db9cb19991e066f3049eba54ebabcc8253"
UPSTREAM_MODEL_SHA256 = "b3d01cf9310cc86f2fad020f520a0b41705d0c335f693a0772835d9dae28ef78"


def load_architecture(upstream_model_file, imagenet_state_path=None):
    """Instantiate pinned model without the upstream implicit weight download."""
    path = Path(upstream_model_file).resolve()
    if content_hash(path) != UPSTREAM_MODEL_SHA256:
        raise ValueError("DQ upstream HorizonNet.py differs from pinned version")
    spec = importlib.util.spec_from_file_location("portallayout_pinned_dq_horizon", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module.models.resnet50
    initialization = None if imagenet_state_path is None else torch.load(str(imagenet_state_path), map_location="cpu")
    if isinstance(initialization, dict) and "state_dict" in initialization:
        initialization = initialization["state_dict"]
    def offline_resnet50(*args, **kwargs):
        kwargs.pop("weights", None)
        kwargs.pop("pretrained", None)
        model = original(*args, weights=None, **kwargs)
        if initialization is not None:
            model.load_state_dict(initialization, strict=True)
        return model
    with patch.object(module.models, "resnet50", side_effect=offline_resnet50):
        return module.HorizonNet(backbone="resnet50", use_rnn=True)


def reviewed_door_targets(label, raw_zind=False):
    """Build DQ's two vertical sticks from reviewed ZInD local geometry."""
    targets = []
    for item in label.get("instances", []):
        if not (item.get("category") == "door" and (raw_zind or target_instance(item))):
            continue
        interval = CircularInterval.from_record(item)
        if interval.full_circle:
            raise ValueError("full-circle door cannot provide DQ sticks")
        if item.get("vertical_endpoints") is not None:
            vertical = list(map(float, item["vertical_endpoints"]))
            if len(vertical) != 4 or not all(math.isfinite(x) and 0 <= x <= 1 for x in vertical):
                raise ValueError("reviewed vertical endpoints must contain four normalized values")
            top0, bottom0, top1, bottom1 = vertical
        else:
            endpoints, heights = item.get("local_endpoints"), item.get("vertical_extent")
            if endpoints is None or heights is None:
                raise ValueError("DQ requires reviewed vertical endpoints or original ZInD geometry")
            original = project_segment(endpoints)
            if abs(original.width - interval.width) > 1e-6 or min(abs(original.start-interval.start), 1-abs(original.start-interval.start)) > 1e-6:
                raise ValueError("corrected door interval requires corrected vertical endpoints")
            bottom_z, top_z = map(float, heights)
            if bottom_z >= top_z:
                raise ValueError("invalid vertical extent ordering")
            points = list(endpoints)
            first_u = (math.atan2(-float(points[0][0]), float(points[0][1])) / (2*math.pi) + .5) % 1
            if min(abs(first_u - interval.start), 1 - abs(first_u - interval.start)) > 1e-6:
                points.reverse()
            radii = [math.hypot(float(x), float(y)) for x, y in points]
            top0, top1 = (0.5 - math.atan2(top_z, r) / math.pi for r in radii)
            bottom0, bottom1 = (0.5 - math.atan2(bottom_z, r) / math.pi for r in radii)
        if not (0 <= top0 <= bottom0 <= 1 and 0 <= top1 <= bottom1 <= 1):
            raise ValueError("door vertical endpoints are inverted")
        targets.append({"instance_id": item["instance_id"], "u": interval.start,
                        "box": [top0, bottom0, interval.width, top1, bottom1]})
    return targets


def dq_loss(logits, boxes, targets_by_image, valid_masks, radius=29, c=0.96):
    """Dynamic peak/assignment loss, adapted for seam and zero-door images."""
    if logits.ndim != 3 or logits.shape[1] != 1 or boxes.shape != (logits.shape[0], 5, logits.shape[2]):
        raise ValueError("DQ outputs must be [B,1,N] and [B,5,N]")
    if len(targets_by_image) != logits.shape[0] or valid_masks.shape != (logits.shape[0], logits.shape[2]):
        raise ValueError("invalid DQ target batch")
    if type(radius) is not int or radius < 1 or not 0 < c < 1:
        raise ValueError("invalid peak radius or soft label decay")
    n = logits.shape[2]
    valid = valid_masks.to(logits.device, dtype=logits.dtype)
    if not valid.any():
        raise ValueError("no reviewed supervision in DQ batch")
    cls_targets = torch.zeros_like(logits[:, 0])
    regression = logits.sum() * 0
    for batch, targets in enumerate(targets_by_image):
        if not targets:
            continue
        us = np.asarray([x["u"] for x in targets], dtype=np.float64)
        if not np.isfinite(us).all() or ((us < 0) | (us >= 1)).any():
            raise ValueError("invalid DQ GT left endpoints")
        columns = torch.arange(n, device=logits.device, dtype=logits.dtype)
        delta = (columns[None, :] - logits.new_tensor(us[:, None]) * n).abs()
        delta = torch.minimum(delta, n-delta)
        cls_targets[batch] = (float(c) ** delta).amax(dim=0)
        signal = logits[batch, 0].detach().cpu().numpy()
        peaks = np.flatnonzero(signal == maximum_filter1d(signal, size=radius, mode="wrap"))
        peaks = sorted(peaks.tolist(), key=lambda x: (-signal[x], x))[:len(targets)]
        if not peaks:
            raise ValueError("no DQ maxima")
        dist = np.abs(np.asarray(peaks)[:, None] / n - us[None, :])
        dist = np.minimum(dist, 1-dist)
        pi, gi = linear_sum_assignment(dist)
        box_target = logits.new_tensor([targets[j]["box"] for j in gi.tolist()])
        # Preserve upstream per-target scaling but use circular u assignment.
        regression = regression + F.l1_loss(boxes[batch, :, peaks].T[pi], box_target) / len(targets)
    cls = F.binary_cross_entropy_with_logits(logits[:, 0], cls_targets, reduction="none")
    cls = (cls * valid).sum() / valid.sum()
    regression = regression / logits.shape[0]
    return {"loss_total": cls + regression, "loss_cls": cls, "loss_box": regression}


def decode_dq(logits, boxes, threshold, radius=29):
    """Decode prediction-only logits and 5D regression; score is sigmoid(logit)."""
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.shape != (5, len(logits)) or not np.isfinite(logits).all() or not np.isfinite(boxes).all():
        raise ValueError("invalid DQ output tensors")
    if not 0 <= threshold <= 1 or radius < 1:
        raise ValueError("invalid DQ operating point")
    probability = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
    peaks = np.flatnonzero((logits == maximum_filter1d(logits, size=radius, mode="wrap")) &
                           (probability >= threshold))
    return [{"u": float(i / len(logits)), "du": float(boxes[2, i]), "score": float(probability[i]),
             "vertical_endpoints": [float(boxes[j, i]) for j in (0, 1, 3, 4)],
             "raw_logit": float(logits[i])} for i in peaks]
