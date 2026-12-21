"""Paired single-fit and five-fit evaluation of frozen room depth predictions."""
from functools import lru_cache

import numpy as np

from portallayout.continuation import inputs, module_study
from portallayout.continuation.reprojection import first_hits
from portallayout.evaluation import benchmark_geometry as geometry
from portallayout.evaluation import stanford_portal as stanford


@lru_cache(maxsize=1)
def _stanford_index():
    """The released observation shards contain two consecutive pairs each."""
    records = stanford.inputs()
    prior = inputs.read(stanford.OUT / "contract.json")["height_m"]
    index = {}
    for i, (uid, rows) in enumerate(records.items()):
        floor = float(np.median([r["center_xyz_m"][2] for r in rows]) - prior)
        index[uid] = (i - i % 2, i % 2, [r["uid"] for r in rows], floor)
    return index


@lru_cache(maxsize=80)
def _stanford_shard(i):
    with np.load(stanford.OUT / "observations" / f"{i:03d}.npz", allow_pickle=False) as f:
        return {key: f[key] for key in (*inputs.old.OBSERVATIONS, "view_ids")}


def _stanford_room(uid):
    i, j, ids, floor = _stanford_index()[uid]
    pack = _stanford_shard(i)
    pair = slice(2*j, 2*j+2)
    if pack["view_ids"][pair].tolist() != ids:
        raise ValueError(f"Stanford view order changed for {uid}")
    obs = {key: pack[key][pair] for key in inputs.old.OBSERVATIONS}
    return obs, floor


@lru_cache(maxsize=210)
def _zind_room(uid):
    keys = (*inputs.old.OBSERVATIONS, "polygon", "gt", "valid")
    return inputs.old.read_room(inputs.old.ROOT, uid, keys)


def _ray_metrics(obs, depth, gt, valid):
    valid = valid & np.isfinite(gt) & (gt > 0)
    near_err, far_err = abs(obs["near"] - gt), abs(obs["far"] - gt)
    hard = valid & (near_err > .25) & (far_err > .25)
    easy = valid & ((near_err <= .25) | (far_err <= .25))
    error = abs(depth - gt)
    mae = float(error[valid].mean()) if valid.any() else None
    return dict(n_valid=int(valid.sum()), n_hard=int(hard.sum()),
                rescued=int((hard & (error <= .25)).sum()),
                damaged=int((easy & (error > .25)).sum()),
                mae_m=mae if mae is not None and np.isfinite(mae) else None)


def _score(job):
    split, views, uid, depth = job
    if split == "stanford":
        obs, floor = _stanford_room(uid)
        scale = stanford.MIRROR
    else:
        room = _zind_room(uid)
        obs = {key: room[key][:views] for key in inputs.old.OBSERVATIONS}
        floor, scale = 0., 1.

    candidates = module_study.five_fits(obs, depth)
    index, chosen = module_study.select(candidates, obs, depth, np.zeros_like(depth, dtype=bool))

    # Only the scoring step sees wall labels. Stanford fits use a reflected X axis.
    if split == "stanford":
        gt_xy = geometry._cuboid(geometry._read(geometry.STANFORD)[uid])["xy"]
        gt = first_hits(obs, np.asarray(gt_xy) * scale)
        valid = np.isfinite(gt)
    else:
        gt_xy = room["polygon"].tolist()
        gt, valid = room["gt"][:views], room["valid"][:views]

    def native(pred):
        if pred is not None and pred["status"] == "ok":
            return (np.asarray(pred["polygon"]) * scale).tolist()
        return None

    target = geometry._footprint(dict(xy=gt_xy))
    first = geometry._footprint(dict(xy=native(candidates[0])))
    xy = native(chosen)
    selected = geometry._footprint(dict(xy=xy))
    planar = geometry._planar(selected, target)
    row = dict(one=geometry._planar(first, target)["iou2d"], five=planar.pop("iou2d"),
               xy=xy, gt_xy=gt_xy, floor_m=floor, height_m=chosen["height_m"] if chosen else None,
               failed=selected is None, choice=index,
               failed_candidates=sum(p["status"] != "ok" for p in candidates), **planar)
    row.update(_ray_metrics(obs, depth, gt, valid))
    return uid, row


def score_depths(split, views, depths, pool=None):
    """Score all supplied rooms, including single-room subsets. IoUs are fractions."""
    if split == "stanford" and views == 2:
        allowed = _stanford_index()
    elif split in ("selection", "calibration") and views in (2, 4):
        allowed = inputs.groups()[split]
    else:
        raise ValueError(f"Unsupported split and view count: {split}, {views}")
    if not set(depths).issubset(allowed):
        raise ValueError(f"Predictions include rooms outside {split}")
    jobs = []
    for uid, depth in depths.items():
        if depth.shape != (views, 256):
            raise ValueError(f"Wrong depth shape for {uid}: {depth.shape}")
        jobs.append((split, views, uid, depth))
    return dict(map(_score, jobs) if pool is None else pool.map(_score, jobs, chunksize=2))
