"""Estimate the benefit of an already reconstructed split in 2D IoU units."""
import hashlib

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union


def _union(prediction):
    if prediction.get("status") != "ok":
        return None
    pieces = [Polygon(ring) for ring in prediction["polygons"]]
    if not pieces or any(p.is_empty or not p.is_valid or p.area <= 0 for p in pieces):
        return None
    return unary_union(pieces)


def depth_disagreement(shape, observations):
    """Nearest positive ray intersection with any exterior or interior boundary."""
    pieces = [shape] if shape.geom_type == "Polygon" else list(shape.geoms)
    rings = [np.asarray(ring.coords) for piece in pieces for ring in [piece.exterior, *piece.interiors]]
    starts = np.concatenate([ring[:-1] for ring in rings])
    edges = np.concatenate([np.diff(ring, axis=0) for ring in rings])

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    per_view = []
    for obs in observations:
        rays = np.asarray(obs["rays"])[:, None, :]
        offsets = starts - np.asarray(obs["center"])
        determinant = cross(rays, edges)
        determinant = np.where(np.abs(determinant) > 1e-9, determinant, np.nan)
        distance = cross(offsets, edges) / determinant
        position = cross(offsets, rays) / determinant
        hit = np.min(np.where((position >= 0) & (position <= 1) & (distance > 0), distance, np.inf), axis=1)
        depths = np.asarray(obs["extended"], dtype=float)
        known = np.isfinite(depths) & (depths > 0)
        if known.any():
            relative = np.abs(hit[known] - depths[known]) / np.maximum(depths[known], 0.25)
            per_view.append(np.minimum(relative, 1.).mean())
    return float(np.mean(per_view)) if per_view else 1.


def features(proposal, observations, whole, split):
    parent = _union(whole)
    parts = split.get("parts", [])
    if parent is None or len(parts) != 2:
        return {}, "missing_geometry"
    a, b = [_union(part) for part in parts]
    if a is None or b is None:
        return {}, "failed_component"
    combined = a.union(b)
    if combined.geom_type != "Polygon" or not combined.is_valid:
        return {}, "disconnected_split"
    metric = {str(k): float(v) for k, v in proposal.get("features", {}).items()}
    metric.update(
        relative_overlap=a.intersection(b).area / min(a.area, b.area),
        side_area_ratio=min(a.area, b.area) / max(a.area, b.area),
        area_change=(combined.area - parent.area) / parent.area,
        ray_error_split=depth_disagreement(combined, observations),
        ray_error_whole=depth_disagreement(parent, observations),
        boundary_complexity_change=len(combined.exterior.coords) -
        sum(len(p.exterior.coords) for p in ([parent] if parent.geom_type == "Polygon" else parent.geoms)),
    )
    metric["ray_error_reduction"] = metric["ray_error_whole"] - metric["ray_error_split"]
    if not all(np.isfinite(v) for v in metric.values()):
        return {}, "nonfinite_evidence"
    return metric, "eligible"


def _fit(x, y, alpha):
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std < 1e-7] = 1.
    z = (x - mean) / std
    coef = np.linalg.solve(z.T @ z + alpha * np.eye(x.shape[1]), z.T @ (y - y.mean()))
    return dict(mean=mean.tolist(), std=std.tolist(), coef=coef.tolist(), intercept=float(y.mean()))


def _predict(x, model):
    return ((x - model["mean"]) / model["std"]) @ model["coef"] + model["intercept"]


def _matrix(records, names):
    return np.array([[r["gate_features"][col] for col in names] for r in records], dtype=float)


def fit(train, val, tolerance=0.01):
    """Choose ridge penalty out of house on train, then choose a threshold on validation."""
    if any(r["split"] != label or r["protocol"] != "natural" for label, rows in
           (("train", train), ("val", val)) for r in rows):
        raise ValueError("Gate fitting requires natural train and validation inputs")

    def houses(records):
        return sorted({r["house"] for r in records})

    if set(houses(train)) & set(houses(val)):
        raise ValueError("Training and validation houses overlap")

    def supported(rows):
        return [r for r in rows if r["gate_reason"] == "eligible" and
                r.get("delta") is not None and np.isfinite(r["delta"])]

    tr, va = supported(train), supported(val)
    contracts = {r["contract"] for r in train + val}
    if len(contracts) > 1:
        raise ValueError("Mixed input or inference contracts")
    result = dict(status="unavailable", train_rooms=len(train), validation_rooms=len(val),
                  train_eligible=len(tr), validation_eligible=len(va), train_houses=houses(tr),
                  validation_houses=houses(va), tolerance=tolerance, contract=next(iter(contracts), None))
    if len(houses(tr)) < 2 or not va:
        return dict(result, reason="insufficient_train_houses_or_validation_candidates")
    names = sorted(tr[0]["gate_features"])
    if not names or any(set(r["gate_features"]) != set(names) for r in tr + va):
        raise ValueError("Inconsistent feature contract")
    x, xv = _matrix(tr, names), _matrix(va, names)
    y, yv = (np.array([r["delta"] for r in records]) for records in (tr, va))
    folds = min(5, len(houses(tr)))
    shuffled = sorted(houses(tr), key=lambda h: hashlib.sha256(h.encode()).digest())
    fold_by_house = {h: i % folds for i, h in enumerate(shuffled)}
    fold_ids = np.array([fold_by_house[r["house"]] for r in tr])
    losses = {}
    for alpha in (0.1, 1., 10., 100.):
        estimates = np.zeros_like(y)
        for fold in range(folds):
            use = fold_ids != fold
            estimates[~use] = _predict(x[~use], _fit(x[use], y[use], alpha))
        losses[alpha] = float(np.mean((estimates - y) ** 2))
    alpha = min(losses, key=lambda a: (losses[a], -a))
    model = _fit(x, y, alpha)
    estimates = _predict(xv, model)
    ordinary = np.array([r["ordinary"] for r in va], dtype=bool)
    ordinary_total = sum(r["ordinary"] for r in val)
    best_gain, threshold = 0., None
    for cutoff in sorted({0., *(float(z) for z in estimates if z >= 0)}, reverse=True):
        accept = estimates >= cutoff
        ordinary_delta = yv[ordinary & accept].sum() / max(ordinary_total, 1)
        gain = yv[accept].sum() / len(val)
        if ordinary_delta >= -tolerance and gain > best_gain:
            best_gain, threshold = float(gain), float(cutoff)
    return dict(result, status="fitted", threshold=threshold, names=names, model=model,
                alpha=alpha, train_oof_mse=losses, folds=folds,
                validation_gain=best_gain, policy="reject_all" if threshold is None else "threshold")


def decide(record, model):
    if record["gate_reason"] != "eligible":
        return False, None, record["gate_reason"]
    if model is None or model.get("status") != "fitted":
        return False, None, "uncalibrated"
    if model["contract"] != record["contract"]:
        raise ValueError("Frozen gate and inference record have different contracts")
    value = float(_predict(_matrix([record], model["names"]), model["model"])[0])
    threshold = model["threshold"]
    accepted = threshold is not None and value >= threshold
    return accepted, value, "accepted" if accepted else "predicted_gain_insufficient"
