"""Frozen ZInD and Stanford room reconstruction, using only posed RGB inputs."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np
from shapely.errors import ShapelyError
from shapely.geometry import Polygon

from portallayout.continuation import verify
from portallayout.continuation.inputs import ROOT as FROZEN, SEEDS, old, read, digest
from portallayout.evaluation import stanford_portal as stanford
from experiments.polylayout_continuation import data, evaluate
from experiments.polylayout_four_view import frontend, observe

PROJECT = Path(__file__).resolve().parents[2]
ZIND = PROJECT / "data/PortalLayout-ZInD-v1"
PUBLIC = old.OBSERVATIONS


@lru_cache(None)
def _contract(device):
    """Require the exact three checkpoints and one-vote rule used on Stanford."""
    spec = read(stanford.OUT / "contract.json")
    models = evaluate.frozen_models(old.ROOT, ["T2_%d" % seed for seed in SEEDS])
    if (models != spec["models"] or spec["frontend"] != frontend.CHECKPOINT_SHA256
            or digest(frontend.CHECKPOINT) != spec["frontend"]
            or read(FROZEN / "gate.json")["minimum"] != spec["votes"]
            or read(stanford.PRIOR)["height_m"] != spec["height_m"]):
        raise ValueError("Frozen PortalLayout model, calibration or height prior changed")
    for name, expected in spec["sources"].items():
        if digest(PROJECT / name) != expected:
            raise ValueError("Changed Stanford inference dependency " + name)
    return spec, observe.observation_contract(str(device))


@lru_cache(None)
def _model(device, seed):
    return evaluate.load_model(old.ROOT, "T2_%d" % seed, device)


@lru_cache(None)
def _pool(workers):
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


@lru_cache(None)
def _archive_index(signature):
    source = read(FROZEN / "inputs.json")
    if (source["inputs"]["frontend"] != signature or
            source["inputs"]["weights"] != frontend.CHECKPOINT_SHA256 or
            source["files"]["data.py"] != digest(Path(data.__file__))):
        return {}
    return read(FROZEN / "views.json")


@lru_cache(maxsize=1600)
def _archive(uid, signature):
    """Open only public arrays of a verified room cache. Never unpack supervision."""
    record = _archive_index(signature).get(uid)
    if not record or record["status"] != "ok":
        return {}
    path = FROZEN / "all" / (uid + ".npz")
    if not path.is_file():
        return {}
    if digest(path) != record["sha256"]:
        raise ValueError("Changed frozen observation file " + uid)
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["view_ids"].tolist()
        if ids != record["views"] or len(ids) != len(set(ids)):
            raise ValueError("Changed frozen camera IDs " + uid)
        arrays = {key: archive[key] for key in PUBLIC}
    return {pid: {key: arr[i] for key, arr in arrays.items()} for i, pid in enumerate(ids)}


@lru_cache(maxsize=8192)
def _verified_image(path, expected):
    if digest(path) != expected:
        raise ValueError("Changed panorama " + path.name)
    return path


def _pose(view, is_stanford, height):
    if is_stanford:
        return stanford.posed(view, height)
    path = ZIND / view["rgb_path"]
    return dict(id=view["observation_id"], center=view["center"], rotation=view["rotation"],
                camera_height_m=view["camera_height_m"], image_path=_verified_image(path, view["sha256"]))


def _validate(obs, pose, record=None):
    if (not np.allclose(obs["centers"], pose["center"], atol=1e-7, rtol=0)
            or not np.allclose(obs["rays"], frontend.world_rays(256, pose["rotation"]),
                               atol=1e-7, rtol=0)
            or any(np.shape(obs[k]) != (256,) or not np.isfinite(obs[k]).all()
                   for k in ("near", "far", "prob", "opening_mask"))):
        raise ValueError("Inconsistent camera or frontend output " + pose["id"])
    if record is not None and stanford.ray_error(record, obs["rays"]) >= .03:
        raise ValueError("Inconsistent Stanford horizontal rays " + pose["id"])


def _key(pose, sha, signature):
    fields = [pose[k] for k in ("id", "center", "rotation", "camera_height_m")]
    return hashlib.sha256(json.dumps([fields, sha, signature], allow_nan=False).encode()).hexdigest()


def _lookup(prior, pid, pose):
    # 1348 has two different pano_5 cameras in one room. The old cache namespaces
    # one of them. Resolve only by public ID and position, never by a region label.
    if not prior:
        return None
    matches = [v for key, v in prior.items() if key.rsplit("/", 1)[-1] == pid]
    if len(matches) > 1:
        matches = [v for v in matches if np.allclose(v["centers"], pose["center"],
                                                      atol=1e-7, rtol=0)]
    return matches[0] if len(matches) == 1 else None


def _observations(case, root, device):
    """Fuse only after splitting independent frontend batches by room and view ID."""
    spec, signature = _contract(device)
    is_stanford = case["dataset"] == "stanford"
    pending, values, ordered = [], {}, {}
    folder = Path(root) / "portal_cache"
    for room, views in case["rooms"].items():
        if not views:
            continue
        uid = case["group"] + "/" + room
        prior = {} if is_stanford else _archive(uid, signature)
        ordered[room] = []
        for view in views:
            pose = _pose(view, is_stanford, spec["height_m"])
            key = _key(pose, view["sha256"], signature)
            path = folder / (key + ".npz")
            if key in values:
                raise ValueError("Repeated input " + pose["id"])
            ordered[room].append(key)
            item = _lookup(prior, view.get("pano"), pose)
            if item is None and path.is_file():
                with np.load(path, allow_pickle=False) as f:
                    if f["key"].item() != key:
                        raise ValueError("Changed observation cache " + str(path))
                    item = {k: f[k] for k in PUBLIC}
            values[key] = item
            if item is not None:
                _validate(item, pose, view if is_stanford else None)
            else:
                pending.append((key, path, pose, view))
    for start in range(0, len(pending), 4):
        part = pending[start:start+4]
        if is_stanford:
            for _, _, pose, view in part:
                pose["image_path"] = stanford.load_image(view)
        # The old RGB frontend requires four entries but evaluates each alone.
        # Padding stays within the frontend and never counts as a second camera.
        batch = [row[2] for row in part]
        batch += [batch[-1]] * (4-len(batch))
        packed = data._inputs(batch, frontend.predict(batch, device))
        for i, (key, path, pose, view) in enumerate(part):
            item = {k: packed[k][i] for k in PUBLIC}
            _validate(item, pose, view if is_stanford else None)
            data._atomic_npz(path, dict(item, key=np.array(key)))
            values[key] = item
    return {room: {k: np.stack([values[key][k] for key in keys]) for k in PUBLIC}
            for room, keys in ordered.items()}


def _prediction(pred, reflected, floor):
    if pred["status"] != "ok":
        return dict(status=pred["status"], reason=pred.get("reason") or "fit failed")
    points = np.asarray(pred["polygon"])
    if reflected:
        points = points * stanford.MIRROR
    return dict(status="ok", xy=points.tolist(), height_m=pred["height_m"], floor_m=floor)


def _single(sample, reflected=False, floor=0.):
    center, rays, far = (sample[k][0] for k in ("centers", "rays", "far"))
    xy = center + rays * far[:, None]
    polygon = Polygon(xy)
    if not polygon.is_valid or polygon.area <= 0:
        return dict(status="invalid", reason="invalid single-view polygon")
    h = float(sample["ceiling"][0])
    height = h if np.isfinite(h) and h > 0 else None
    return _prediction(dict(status="ok", polygon=xy, height_m=height), reflected, floor)


def _floor(views, reflected, height):
    if reflected:
        return float(np.median([v["center_xyz_m"][2] for v in views]) - height)
    return 0.


def singles(case, root, device="cuda"):
    """Identical single-view stars for every arm that uses the full input."""
    one = {r: views for r, views in case["rooms"].items() if len(views) == 1}
    if not one:
        return {}
    samples = _observations(dict(case, rooms=one), root, device)
    reflected = case["dataset"] == "stanford"
    height = _contract(device)[0]["height_m"]
    return {r: _single(s, reflected, _floor(one[r], reflected, height)) for r, s in samples.items()}


def _fit(job):
    seed, room, sample, depth, votes, reflected, floor = job
    try:
        variants, _, _, _ = verify.variants(sample, depth, votes, include_review=False)
        preds = {label: _prediction(variants[mode], reflected, floor)
                 for label, mode in (("B", "base"), ("C", "adaptive"))}
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, ShapelyError) as exc:
        # Preserve the unmodified solver when only the extra verification failed.
        base = verify.geometry.solve(sample, "T2", depth, np.ones_like(depth))
        preds = {"B": _prediction(base, reflected, floor),
                 "C": dict(status="verification_failed", reason=str(exc))}
    return seed, room, preds


def run(case, root, device, workers):
    """Return per-seed base and adaptive predictions. Unobserved rooms stay absent."""
    import torch
    from tools.score_spatial_rooms import infer

    spec, _ = _contract(device)
    reflected = case["dataset"] == "stanford"
    samples = _observations(case, root, device)
    floors = {r: _floor(case["rooms"][r], reflected, spec["height_m"]) for r in samples}
    one = {r: _single(s, reflected, floors[r]) for r, s in samples.items() if len(s["centers"]) == 1}
    multi = {r: s for r, s in samples.items() if len(s["centers"]) > 1}
    result = {str(seed): {"B": dict(one), "C": dict(one)} for seed in SEEDS}
    if not multi:
        return result
    jobs = []
    for seed in SEEDS:
        with torch.no_grad():
            fused = infer(_model(device, seed), multi, device)
        for room, sample in multi.items():
            depth = fused[room]
            if depth.shape != sample["near"].shape or not np.isfinite(depth).all():
                raise ValueError("Invalid fused depths " + room)
            jobs.append((str(seed), room, sample, depth, spec["votes"], reflected, floors[room]))
    rows = _pool(workers).map(_fit, jobs) if workers > 1 else map(_fit, jobs)
    for seed, room, preds in rows:
        for arm, pred in preds.items():
            result[seed][arm][room] = pred
    return result
