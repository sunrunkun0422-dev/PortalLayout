"""Known-pose PolyLayout benchmark. Use the released model without layout GT.

The common variable-view forward follows polylayout_joint (Hanning et al.,
PolyLayout, Apache-2.0, e4220b7). Only dense feature storage changes on
large groups. The pose/segment seed is separate from the model RNG seed.
"""
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.polylayout_four_view import polylayout_backend as backend
from portallayout.evaluation import polylayout_floor as floor
from portallayout.evaluation import polylayout_joint as joint
from portallayout.evaluation import stanford_views
from portallayout.evaluation.benchmark_cases import (
    ARCHIVE, PAIRS, PROJECT, ZIND, check, read, sha, signature,
)


def _prediction(vertices, faces, zind):
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces)
    check(v.ndim == 2 and v.shape[1] == 3 and len(v) >= 6 and len(v) % 2 == 0
          and np.isfinite(v).all(), "Invalid PolyLayout vertices")
    check(f.ndim == 2 and f.shape[1] == 3 and f.size and f.dtype.kind in "iu"
          and f.min() >= 0 and f.max() < len(v), "Invalid PolyLayout faces")
    if zind:
        # Undo the camera adapter's reflection, retaining outward face winding.
        v = v * [-1., 1., 1.]
        f = f[:, ::-1]
    bottom, top = v[::2], v[1::2]
    return dict(status="ok", xy=bottom[:, :2].tolist(), floor_m=float(bottom[:, 2].mean()),
                height_m=float((top[:, 2] - bottom[:, 2]).mean()),
                vertices=v.tolist(), faces=f.tolist())


def _stanford_meta(area, rooms):
    stamp = read(ARCHIVE / "run/poly_stream" / area / "inference.json")
    published, records = stanford_views.pairs(area)
    expected = {r["scene"]: [records[n.split("_")[1]] for n in r["images"]] for r in published}
    check(list(rooms) == list(expected) == stamp["rooms"] and
          all(rooms[r][:2] == pair for r, pair in expected.items()), "Stanford pair or order changed")
    check(stamp == read(ARCHIVE / "summary.json")["poly"][area] and
          stamp["layout_gt_passed_to_forward"] is False and stamp["area"] == area and
          stamp["pairs_sha256"] == sha(PAIRS) and
          stamp["manifest_sha256"] == sha(stanford_views.INDEX / (area + ".json")),
          "Stanford provenance mismatch " + area)
    return stamp


def _archived(stamp):
    path = ARCHIVE / "run/poly_stream" / stamp["area"] / "predictions.json"
    check(sha(path) == stamp["predictions_sha256"], "Archived predictions changed")
    rows = read(path)
    check([r["scene"] for r in rows] == stamp["rooms"], "Inconsistent archived predictions")
    return {r["scene"]: _prediction(r["verts"], r["faces"], False) for r in rows}


@lru_cache(maxsize=1)
def _lines(cache):
    # Each key includes the backend contract and the exact perspective JPEG.
    folder = cache / "lines"
    folder.mkdir(parents=True, exist_ok=True)
    for subdir in ("polylayout_0528_all55/lines", "polylayout_continuation/runs/first/reference_cache/lines",
                   "polylayout_four_view/runs/study/poly_cache/lines"):
        for source in (PROJECT / "experiments" / subdir).glob("*.npy"):
            dest = folder / source.name
            if not dest.exists() and not dest.is_symlink():
                dest.symlink_to(source)
    return folder


def _zind_views(d, conf, missing, cache, device, seed):
    views = []
    for v in missing.values():
        image = ZIND / v["rgb_path"]
        check(backend._digest(image) == v["sha256"], "Changed ZInD RGB " + str(image))
        views.append(dict(v, image_path=image))
    with TemporaryDirectory(dir=cache) as tmp:
        batches = backend._prepare(d, conf, views, range(len(views)), Path(tmp),
                                   _lines(cache), backend._contract(device), seed)
    return {key: batches[i] for i, key in enumerate(missing)}


def _stanford_views(d, conf, missing, cache, stamp):
    src = ARCHIVE / "run/views" / stamp["area"] / "persp"
    hashes = read(src / "inputs.json")["sha256"]
    # Historical inference hashed the relative file names and individual digests.
    named = {f"{stamp['area']}/persp/{'pose' if n.endswith('.json') else 'rgb'}/{n}": h
             for n, h in hashes.items()}
    check(stanford_views.sha(json.dumps(named, sort_keys=True).encode()) == stamp["views_sha256"],
          "Changed Stanford views")
    lines = src / "rgb/line_segments.npz"
    check(sha(lines) == hashes[lines.name], "Changed Stanford line segments")
    loader = object.__new__(d._Dataset)
    loader.conf = conf
    batches = {}
    with TemporaryDirectory(dir=cache) as tmp:
        work = Path(tmp)
        (work / "rgb").mkdir()
        (work / "rgb" / lines.name).symlink_to(lines)
        for key, v in missing.items():
            stem = f"camera_{v['uid']}_{v['room']}_frame_equirectangular_domain_rgb"
            names = [stem.replace("equirectangular", str(yaw)) + ".jpg" for yaw in backend.ORDER]
            if names[0] in hashes:
                for name in names:
                    pose = name.replace("rgb.jpg", "pose.json")
                    check(sha(src / "rgb" / name) == hashes[name] and
                          sha(src / "pose" / pose) == hashes[pose], "Changed view " + name)
                loader.root = src
            else:
                with (PROJECT.parent / "2D-3D-Semantics" / v["archive"]).open("rb") as stream:
                    stream.seek(v["offset"])
                    raw = stream.read(v["length"])
                check(stanford_views.sha(raw) == v["sha256"], "Changed Stanford RGB " + stem)
                image = work / (stem + ".png")
                pose = work / "pose.json"
                image.write_bytes(raw)
                pose.write_text(json.dumps({"camera_rt_matrix": v["camera_rt_matrix"]}))
                d.create_perspective_views(image, pose, work)
                image.unlink()
                loader.root = work
            batches[key] = [loader._read_view("", n, stamp["group_seed"]) for n in names]
    return batches


@lru_cache(maxsize=1)
def _group_cache(cache, dataset, group, device):
    """Reuse CPU tensors across repeated draws, at most one group at a time."""
    cache.mkdir(parents=True, exist_ok=True)
    return {}


def _solve(torch, model, level, layout, padded, poses, rows, pyramids, device):
    # Keep only one room of dense descriptors resident during a large solve.
    size = sum(p[-1]["feature_maps"].nbytes for p in pyramids)
    stream = device.startswith("cuda") and size > 5 * 2**30
    terms = []
    for row, pyramid in zip(rows, pyramids):
        term = joint._measurements(torch, model, level, row["camera"], pyramid.pop(), device)
        if stream:
            term["F"] = term["F"].cpu()
        terms.append(term)
    opt = model.optimizer[level]
    original = opt.cost_fn.interpolator
    previous = resident = None

    def interpolate(tensor, points, *args, **kwargs):
        nonlocal previous, resident
        if tensor.device != points.device:
            # Consecutive blocks of the same room share the GPU copy.
            if previous is not tensor:
                resident = None
                previous, resident = tensor, tensor.to(points.device)
            tensor = resident
        return original(tensor, points, *args, **kwargs)

    if stream:
        opt.cost_fn.interpolator = interpolate
    try:
        return joint._optimize(torch, opt, layout, padded, poses, terms)
    finally:
        if stream:
            opt.cost_fn.interpolator = original


def _pyramid(torch, extractor, images, device):
    """Same blocks as joint._pyramid, without a second host copy during cat."""
    if len(images) <= 8:
        return joint._pyramid(torch, extractor, images, device)
    levels = [{} for _ in extractor.scales]
    offset = 0
    for block in images.split(8):
        features = extractor({"image": block.to(device)})
        for key, maps in features.items():
            for level, values in zip(levels, maps):
                if offset == 0:
                    level[key] = values.new_empty((1, len(images), *values.shape[1:]), device="cpu")
                level[key][0, offset:offset + len(block)].copy_(values)
        offset += len(block)
        del features, maps, values
    return levels


def _joint(d, conf, model, inputs, seed, global_seed, device):
    check(not model.training and model.conf.duplicate_optimizer_per_scale and
          model.conf.optimizer.name == "multi_room_optimizer" and
          model.conf.point_sampling == "guided" and conf.init_layout == "polygon_hull",
          "Unexpected PolyLayout configuration")
    d.set_seed(global_seed)
    rows = list(inputs.values())
    padded, poses = joint._geometry(d, conf, rows, seed, device)
    pyramids = [_pyramid(d.torch, model.extractor, row["image"], device) for row in rows]
    layout = padded["layout_init"]
    if model.conf.pre_optimize_vp:
        layout = model.optimize_vp(layout, padded["T_w2cam"], padded["lines2D"], padded["l2D_mask"])
    for level in reversed(range(len(model.extractor.scales))):
        layout = _solve(d.torch, model, level, layout, padded, poses, rows, pyramids, device)
        if level and model.conf.split_layout_thr:
            layout = layout.split(model.conf.split_layout_thr, model.conf.split_layout_max_walls)
        layout = layout.detach()
    return layout


def run(case, root, device, stock=False):
    """Return only rooms with at least two real panoramas, in manifest order."""
    dataset, group = case["dataset"], case["group"]
    check(dataset in ("zind", "stanford"), "Unknown dataset")
    rooms = {k: v for k, v in case["rooms"].items() if len(v) >= 2}
    if not rooms:
        return {}
    check(not stock or (case["budget"] == "two" and all(len(v) == 2 for v in rooms.values())),
          "Original forward requires the two-view budget")
    stamp = _stanford_meta(group, rooms) if dataset == "stanford" else None
    if stamp and stock:
        return _archived(stamp)
    seed = stamp["group_seed"] if stamp else floor.SEED
    global_seed = stamp["global_seed"] if stamp else seed
    cache = root / "poly_cache"
    prepared = _group_cache(cache, dataset, group, device)
    d = backend._deps()
    conf, model = backend._model(device)
    selection = {k: [signature(v) for v in views] for k, views in rooms.items()}
    missing = {signature(v): v for views in rooms.values() for v in views if signature(v) not in prepared}
    if missing:
        prepared.update(_stanford_views(d, conf, missing, cache, stamp) if stamp else
                        _zind_views(d, conf, missing, cache, device, seed))
    inputs = floor.collated(d, prepared, selection)
    check(all("layout_gt" not in row and len(row["image"]) == 4 * len(rooms[k])
              for k, row in inputs.items()), "Invalid PolyLayout inputs")
    with d.torch.inference_mode():
        if stock:
            check(device.startswith("cuda"), "Original ZInD forward requires CUDA")
            polys = floor.original(d, conf, model, inputs, seed)
        else:
            polys = _joint(d, conf, model, inputs, seed, global_seed, device)
        return {key: _prediction(p.verts.cpu().numpy(), p.faces.cpu().numpy(), dataset == "zind")
                for key, p in zip(inputs, polys, strict=True)}
