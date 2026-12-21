"""Frozen ZInD development ablations. Prediction helpers take observations only."""
import numpy as np
from shapely.geometry import Polygon

from portallayout.continuation import verify
from portallayout.continuity_evidence.pool import SAMPLING


def five_fits(obs, depth):
    result = []
    for stride, offset in SAMPLING:
        cols = slice(offset, None, stride)
        sample = {k: v if k in ("centers", "ceiling") else v[:, cols]
                  for k, v in obs.items()}
        result.append(verify.geometry.solve(sample, "T2", depth[:, cols]))
    return result


def select(pool, obs, depth, mask):
    costs = [verify.cost(p, obs, depth, mask) for p in pool]
    i = int(np.argmin(costs))
    return (i, pool[i]) if np.isfinite(costs[i]) else (-1, None)


def predict(obs, single, fused):
    """Cross target correction and scoring masks at fixed sampling phases."""
    current, corrected, audit, _ = verify.variants(obs, fused, 1, include_review=False)
    mask = np.zeros_like(fused, dtype=bool)
    for view, column in audit["columns"]:
        mask[view, column] = True
    raw = five_fits(obs, fused)
    revised = five_fits(obs, corrected) if mask.any() else raw
    preds = dict(T1=verify.geometry.solve(obs, "T1", single), B=raw[0],
                 C=current["adaptive"], corrected=revised[0])
    info = dict(changed=int(mask.sum()), current_choice=audit["choice"])
    for name, pool in (("raw", raw), ("revised", revised)):
        info[name + "_failures"] = sum(p["status"] != "ok" for p in pool)
        for label, active in (("plain", np.zeros_like(mask)), ("masked", mask)):
            key = name + "_" + label
            info[key + "_index"], preds[key] = select(pool, obs, fused, active)
    return preds, info


def evaluate_fits(job):
    uid, seed, obs, single, fused, ring = job
    preds, info = predict(obs, single, fused)
    gt = Polygon(ring)
    row = dict(uid=uid, views=len(fused), seed=seed, **info)
    for key, pred in preds.items():
        row[key] = None
        if pred is not None and pred["status"] == "ok":
            poly = Polygon(pred["polygon"])
            overlap = poly.intersection(gt).area
            row[key] = overlap / (gt.area + poly.area - overlap)
    return row


def column_sweep(centers, rays, visual):
    """Top-1 metric distance from projected cosine scores and a 90-degree control."""
    views, width = rays.shape[:2]
    grid = np.arange(1, 65) * .25
    x = visual.astype(np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    sim = np.zeros((2, views, width, len(grid)))
    rows = np.arange(width)[:, None]
    for i in range(views):
        points = centers[i] + rays[i, :, None] * grid[:, None]
        for j in range(views):
            if i == j:
                continue
            # The first ray is the centre of column zero. Support either ERP handedness.
            delta = points - centers[j]
            a, b = rays[j, :2]
            angle = np.arctan2(a[0]*delta[..., 1] - a[1]*delta[..., 0], delta @ a)
            u = angle * np.sign(np.linalg.det([a, b])) * width / (2*np.pi)
            left = np.floor(u).astype(int)
            t = u - left
            cos = x[i] @ x[j].T
            for k, shift in enumerate((0, width // 4)):
                col = (left + shift) % width
                sim[k, i] += (1-t)*cos[rows, col] + t*cos[rows, (col+1) % width]
    return grid[sim.argmax(axis=-1)]


def evaluate_sweep(uid, sample, views):
    aligned, shifted = column_sweep(*(sample[key][:views] for key in ("centers", "rays", "visual")))
    gt = sample["gt"][:views]
    valid = sample["valid"][:views] & np.isfinite(gt) & (gt > 0)
    near, far = sample["near"][:views], sample["far"][:views]
    hard = valid & (abs(near-gt) > .25) & (abs(far-gt) > .25)
    for group, mask in (("valid", valid), ("both_wrong", hard)):
        yield dict(uid=uid, views=views, group=group, n=int(mask.sum()),
                   aligned=int(((abs(aligned-gt) <= .25) & mask).sum()),
                   shifted=int(((abs(shifted-gt) <= .25) & mask).sum()))
