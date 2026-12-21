"""Run a blind three-seed developer diagnostic using frozen all-view predictions."""
from pathlib import Path
from time import monotonic

import numpy as np
from shapely.geometry import Polygon

from portallayout.continuation import termination, verify
from portallayout.continuation.inputs import SEEDS, digest, read, save
from portallayout.continuation.reprojection import first_hits
from portallayout.continuity_evidence import records
from portallayout.partition import reconstruction

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "experiments/partition_transfer/runs/main"
OUT = PROJECT / "experiments/innovation_20261216/termination"
GROUPS = ("selection", "calibration", "target_val")


def plan():
    manifest = read(ROOT / "manifest.json")
    development = [(g, u) for g in GROUPS for u in manifest[g]]
    jobs = []
    registry = {}
    for key in ("source", "weak", "evaluation"):
        registry.update(read(ROOT / "cache" / (key + ".json")))
    for g, uid in development:
        if uid in manifest["test"] or len(registry[uid]["views"]) < 4:
            raise ValueError("Not a valid development room")
        key = "all/" + uid
        jobs.append((g, uid, registry[uid]["files"][key], registry[uid]["views"]))
    if len(jobs) != 53 or len({job[1] for job in jobs}) != len(jobs):
        raise ValueError("Development strata differ from the frozen protocol")
    return jobs


def _rate(result, key, keep, event):
    n = int(keep.sum())
    hits = int((event & keep).sum())
    result[key] = hits / n if n else None
    result[key + "_counts"] = [hits, n]


def ray_scores(obs, target, labels, d):
    valid, gt = target["valid"], target["gt"]
    inside = valid & np.isfinite(d)
    err = d - gt
    both = verify.targets(obs["near"], obs["far"], gt, inside)[2]
    result = {"invalid_hit": int((valid & ~np.isfinite(d)).sum())}
    _rate(result, "over", inside, err > 0.5)
    _rate(result, "short", inside, err < -0.5)
    _rate(result, "stop_over", inside & (labels == 0), err > 0.5)
    _rate(result, "cross_short", inside & (labels == 1), err < -0.5)
    _rate(result, "far_keep", inside & (labels == 1), np.abs(err) <= 0.25)
    _rate(result, "both_recovered", both, np.abs(err) <= 0.25)
    return result


def _measure(obs, targets, labels, polygon, row):
    pred, audit = row
    out = dict(audit, status=pred["status"], iou=None, wkt=None)
    if pred["status"] != "ok":
        out["reason"] = pred.get("reason", "solver failed")
        return out
    ring = pred["polygon"]
    shape = Polygon(ring)
    out.update(wkt=shape.wkt, iou=shape.intersection(polygon).area / shape.union(polygon).area,
               missed=polygon.difference(shape).area / polygon.area,
               extra=shape.difference(polygon).area / polygon.area)
    out.update(ray_scores(obs, targets, labels, first_hits(obs, ring)))
    return out


def _score(uid, group, seed, ids, obs, predictions, seconds):
    # Called after predictions have been generated for this room, with no GT in obs.
    results, depths, third = predictions
    raw = records.room(uid)
    if raw["split"] != "val":
        raise ValueError("Not a validation room")
    truth = Polygon(raw["room_polygon"])
    targets = records.data._targets(raw, ids, obs["centers"], obs["rays"], supervised=False)
    labels = records.labels(dict(targets, centers=obs["centers"], rays=obs["rays"], view_ids=ids),
                            raw)["y"]
    arms = {k: _measure(obs, targets, labels, truth, v) for k, v in results.items()}
    prefit = {k: ray_scores(obs, targets, labels, v) for k, v in depths.items()}
    return dict(uid=uid, group=group, seed=int(seed), view_ids=ids,
                proposed_rays=int(np.isfinite(third).sum()), arms=arms,
                prefit=prefit, seconds=seconds)


def run_room(job):
    group, uid, sha, ids = job
    path = ROOT / "cache" / "all" / (uid + ".npz")
    if digest(path) != sha:
        raise ValueError("Cache fingerprint mismatch " + uid)
    with np.load(path, allow_pickle=False) as data:
        if data["view_ids"].tolist() != ids:
            raise ValueError("View order mismatch")
        cache = {k: data[k] for k in data.files if k != "features"}
    rows = []
    for seed in SEEDS:
        obs = reconstruction.observation(cache, seed)
        t0 = monotonic()
        pred = termination.predict(obs)
        elapsed = monotonic() - t0
        rows.append(_score(uid, group, seed, ids, obs, pred, elapsed))
    return rows
