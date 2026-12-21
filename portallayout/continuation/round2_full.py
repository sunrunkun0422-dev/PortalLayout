"""Prediction-only adapter for the frozen full-floor and strict resampling benchmark."""
from pathlib import Path

import numpy as np
import torch

from portallayout.continuation import wall_features as wf
from portallayout.evaluation import benchmark_cases as bc, benchmark_portal as bp, benchmark_runner
from portallayout.geometry import wall_refinement as wr
from portallayout.models import wall_posterior as wp


def benchmark_keys():
    """Keep manifest order, including every draw of the strict ZInD subset."""
    manifest = bc.read(bc.DEFAULT_ROOT / "manifest.json")
    strict = {"zind/" + floor for floor in manifest["strict"]}
    return [key for key in manifest["cases"]
            if key.endswith("/all") or key.rsplit("/", 1)[0] in strict]


def load_case(key):
    expected = bc.read(bc.DEFAULT_ROOT / "manifest.json")["cases"][key]
    case = bc.read(bc.DEFAULT_ROOT / "inputs" / (key + ".json"))
    bc.check(bc.case_key(case) == key and bc.signature(case) == expected,
             "Changed benchmark input " + key)
    return case


def _singles(case, contract):
    names = [k for k, views in case["rooms"].items() if len(views) == 1]
    if not names:
        return {}
    path = benchmark_runner.checkpoint(bc.DEFAULT_ROOT, case, "portal")
    saved = benchmark_runner.checked_result(path, case, bc.signature(contract))
    # These are the original star polygons shared by all historical seeds and arms.
    c = saved["predictions"][bc.SEEDS[0]]["C"]
    return {k: c[k] for k in names}


def _observations(uid, views, mirror, height, signature, root):
    """Read only public fields. Never populate or rewrite the benchmark cache."""
    prior = {} if mirror else bp._archive(uid, signature)
    values = []
    for view in views:
        pose = bp._pose(view, mirror, height)
        item = bp._lookup(prior, view.get("pano"), pose)
        if item is None:
            key = bp._key(pose, view["sha256"], signature)
            rel = Path("portal_cache") / (key + ".npz")
            path = bc.DEFAULT_ROOT / rel
            if not path.is_file():
                path = Path(root) / rel
            with np.load(path, allow_pickle=False) as cache:
                bc.check(cache["key"].item() == key, "Changed observation " + str(path))
                item = {k: cache[k] for k in bp.PUBLIC}
        bp._validate(item, pose, view if mirror else None)
        values.append(item)
    return {k: np.stack([item[k] for item in values]) for k in bp.PUBLIC}


def _windows(centers):
    """Identical sets share a forward pass. Each anchor owns exactly one output."""
    n = len(centers)
    if n <= 4:
        return {tuple(range(n)): list(range(n))}
    distance = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
    # Exclude self explicitly even if another camera has exactly the same XY.
    np.fill_diagonal(distance, np.inf)
    windows = {}
    for anchor, others in enumerate(np.argsort(distance, axis=1, kind="stable")[:, :3]):
        ids = tuple(sorted((anchor, *others)))
        windows.setdefault(ids, []).append(anchor)
    return windows


@torch.inference_mode()
def _predict(obs, rgb, records, models, device):
    """Bound accelerator memory by a four-camera window, also in the 45-view room."""
    backbone = wf.frontend._models(str(device))[0].eval()
    n = len(records)
    if n <= 4:
        features = wf.features(backbone, rgb, dict(obs, view_ids=np.arange(n)), records,
                               "wide", device, 64)
        return wp.predict_batch(models, [dict(obs, **features)], n, device)[0]

    # Compute each RGB pyramid once. Retain only the required level on the host.
    pyramids = []
    for start in range(0, n, 4):
        images = torch.from_numpy(np.stack(rgb[start:start+4])).to(device)
        images = images.permute(0, 3, 1, 2).float().contiguous() / 255.
        level = backbone(images, return_feature_pyramid=True)["feature_2d_pyramid"][1]
        pyramids.extend(level.cpu().unbind())
        del level, images

    rotations = None
    if "camera_rt_matrix" in records[0]:
        z = [r["center_xyz_m"][2] for r in records]
        rotations = np.asarray([r["camera_rt_matrix"] for r in records])[:, :3, :3]
    else:
        z = [r["camera_height_m"] for r in records]
    centers = np.column_stack((obs["centers"], z))
    result = {}
    for ids, anchors in _windows(obs["centers"]).items():
        idx = list(ids)
        sample = {k: a[idx] for k, a in obs.items()}
        pyramid = torch.stack([pyramids[i] for i in ids]).to(device)
        rotation = (None if rotations is None else
                    torch.as_tensor(rotations[idx], device=device, dtype=torch.float32))
        visual, corr = wf.correlate(
            pyramid, torch.as_tensor(centers[idx], device=device, dtype=torch.float32),
            torch.as_tensor(sample["rays"], device=device, dtype=torch.float32),
            "wide", rotation, 64)
        sample.update(visual=visual.cpu().numpy(), corr=corr.cpu().numpy())
        pred = wp.predict_batch(models, [sample], len(ids), device)[0]
        local = [ids.index(a) for a in anchors]
        for name, fields in pred.items():
            if name not in result:
                result[name] = {k: np.empty((n, *a.shape[1:]), dtype=a.dtype)
                                for k, a in fields.items()}
            for k, a in fields.items():
                result[name][k][anchors] = a[local]
    return result


def prepare_case(case, root, models, device):
    """Return multi-view evidence and frozen one-view predictions in room order."""
    contract = bc.read(bc.DEFAULT_ROOT / "portal_contract.json")
    # The observation signature describes the historical producer, even on CPU replay.
    spec, signature = bp._contract(contract["device"])
    height = spec["height_m"]
    mirror = case["dataset"] == "stanford"
    singles = _singles(case, contract)
    rooms = {}
    for name, records in case["rooms"].items():
        if len(records) < 2:
            continue
        uid = case["group"] + "/" + name
        obs = _observations(uid, records, mirror, height, signature, root)
        rgb = [wf.decode(r) for r in records]
        rooms[name] = dict(obs=obs, post=_predict(obs, rgb, records, models, device),
                           edges=wr.prepare(obs, rgb, records),
                           floor=bp._floor(records, mirror, height), mirror=mirror)
    return rooms, singles
