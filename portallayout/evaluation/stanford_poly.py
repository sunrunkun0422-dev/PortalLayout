"""Stanford 2D-3D-Semantics joint inference using the released PolyLayout backend.

The local path follows Hanning et al., PolyLayout (Apache-2.0), revision
e4220b7, pixloc/pixlib/models/layout_refiner.py. The sibling checkout supplies
the dataset, network and solver. No per-room fit replaces the area-wide solve.
"""
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import time
import zipfile

from experiments.polylayout_four_view.polylayout_backend import (
    BASE, GAP, POLY, PROJECT, _atomic_json, _deps, _digest,
)
from portallayout.evaluation import polylayout_joint as joint


DEFAULT_ROOT = PROJECT / "experiments/stanford_comparison/run"


def _sources(d, area, views):
    frozen = json.loads((BASE / "run/test/contract.json").read_text())
    revision = subprocess.check_output(["git", "-C", str(POLY), "rev-parse", "HEAD"],
                                       text=True).strip()
    checkpoint = d.get_best_checkpoint(d.EXPERIMENT)
    if (revision != frozen["poly_commit"] or _digest(checkpoint) != frozen["weights"]
            or _digest(d.CONFIG) != frozen["config"]):
        raise ValueError("Unexpected PolyLayout revision, checkpoint or evaluation config")
    pairs = POLY / "pixloc/pixlib/datasets/2d3ds/images_test.json"
    records = [r for r in json.loads(pairs.read_text()) if r["scene"].startswith(area + ":")]
    manifest = PROJECT / "data/PortalLayout-2D3DS-v1/official_two" / (area + ".json")
    order = [(r["room"], r["uid"]) for r in json.loads(manifest.read_text())["observations"]]
    expected = [(r["scene"].split(":")[1], n.split("_")[1]) for r in records for n in r["images"]]
    if not records or expected != order or len(order) != 2 * len(records):
        raise ValueError("Different camera order or room membership")
    rel = area + "/persp/rgb/line_segments.npz"
    with zipfile.ZipFile(GAP / "vendor/line_segments_2d3ds.zip") as z:
        if z.read(rel) != (views / rel).read_bytes():
            raise ValueError("Line segments differ from released Stanford inputs")
    files = [views / rel]
    for row in records:
        if len(row["perspective_images"]) != 8:
            raise ValueError("Expected eight crops per room")
        for name in row["perspective_images"]:
            path = views / area / "persp"
            files += [path / "rgb" / name, path / "pose" / name.replace("rgb.jpg", "pose.json")]
    hashes = {str(p.relative_to(views)): _digest(p) for p in files}
    stamp = dict(poly_commit=revision, checkpoint=_digest(checkpoint), config=_digest(d.CONFIG),
                 manifest_sha256=_digest(manifest), pairs_sha256=_digest(pairs),
                 views_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                 source_sha256={p.name: _digest(p) for p in
                                (Path(__file__), Path(joint.__file__),
                                 PROJECT / "experiments/polylayout_four_view/polylayout_backend.py")})
    return [r["scene"] for r in records], stamp


def _staged_forward(torch, model, data, images, device):
    """Retain the upstream loader's initial polygons and RNG state.

    DINOv2 already runs its 4D forward once per room. Stage its outputs in
    host memory, and keep only the current level's measurements on the GPU.
    The local adapter accumulates room contributions to a single shared normal
    system before every step. Its floating-point arithmetic can differ slightly.
    """
    if (model.training or not model.conf.duplicate_optimizer_per_scale
            or model.conf.optimizer.name != "multi_room_optimizer"
            or model.conf.point_sampling != "guided" or not model.conf.pre_optimize_vp):
        raise ValueError("Expected the released Stanford evaluation configuration")
    pyramids = [joint._pyramid(torch, model.extractor, x, device) for x in images]
    poses = data["T_w2cam"]
    flat_poses = torch.cat([poses[i] for i in range(len(images))])
    layout = model.optimize_vp(data["layout_init"], poses, data["lines2D"], data["l2D_mask"])
    for level in reversed(range(len(model.extractor.scales))):
        print("PolyLayout joint optimization", len(images), "rooms, scale", level, flush=True)
        rooms = [joint._measurements(torch, model, level, data["camera"][i], maps.pop(), device)
                 for i, maps in enumerate(pyramids)]
        layout = joint._optimize(torch, model.optimizer[level], layout, data, flat_poses, rooms)
        del rooms
        if level and model.conf.split_layout_thr:
            layout = layout.split(model.conf.split_layout_thr, model.conf.split_layout_max_walls)
        layout = layout.detach()
    return layout


def infer(area, root=DEFAULT_ROOT, stock=False, device="cuda"):
    d = _deps()
    from pixloc.pixlib.datasets.stanford2d3ds import Stanford2D3DS

    torch = d.torch
    views = root.resolve() / "views"
    output = root / ("poly_stock" if stock else "poly") / area
    expected, stamp = _sources(d, area, views)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for PolyLayout")
    d.set_seed(1)
    config = d.OmegaConf.load(d.CONFIG)
    conf = d.OmegaConf.merge(dict(grayscale=False, crop=None, pad=None), config.data,
                             dict(dataset_dir=str(views)))
    model = d.load_experiment(d.EXPERIMENT, config.model)
    state = torch.load(d.get_best_checkpoint(d.EXPERIMENT), map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    del state
    model = model.eval().to(device)
    if {p.dtype for p in model.parameters() if p.is_floating_point()} != {torch.float32}:
        raise ValueError("Expected FP32 model")
    dataset = Stanford2D3DS(conf).get_dataset("test")
    index = next(i for i, block in enumerate(dataset.image_tuples) if block["scene"] == area)
    loader = torch.utils.data.DataLoader(dataset, batch_size=None, sampler=[index],
                                         num_workers=0, collate_fn=d.collate)
    start = time.perf_counter()
    sample = next(iter(loader))
    del sample["layout_gt"]
    rooms = [f"{area}:{s}" for s in sample["room"]]
    if rooms != expected or tuple(sample["image"].shape[:2]) != (len(rooms), 8):
        raise ValueError("Official group changed")
    if not stock:
        images = sample.pop("image")
    data = d.batch_to_device(sample, device)
    if device == "cuda":
        torch.cuda.synchronize()
    before = time.perf_counter()
    with torch.inference_mode():
        if stock:
            outputs = model(data)["layout_opt"][-1]
        else:
            outputs = _staged_forward(torch, model, data, images, device)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - before
    predictions = []
    for room, layout in zip(rooms, outputs):
        v, f = layout.verts.cpu().numpy(), layout.faces.cpu().numpy()
        if not d.np.isfinite(v).all() or not f.size or f.min() < 0 or f.max() >= len(v):
            raise ValueError("Invalid predicted mesh for " + room)
        predictions.append(dict(scene=room, verts=v.tolist(), faces=f.tolist()))
    if len(predictions) != len(rooms):
        raise ValueError("Incomplete area prediction")
    meta = dict(stamp, area=area, original_group_index=index, group_seed=conf.seed + index,
                global_seed=1, rooms=rooms, views_per_room=8, experiment=d.EXPERIMENT,
                device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
                forward="stock" if stock else "staged_joint", cpu_loader_workers=0,
                load_forward_collect_seconds=time.perf_counter() - start, forward_seconds=seconds,
                dtype="float32", layout_gt_passed_to_forward=False, torch_version=torch.__version__,
                torch_threads=torch.get_num_threads(),
                peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 2**30
                if device == "cuda" else None)
    output.mkdir(parents=True, exist_ok=True)
    _atomic_json(output / "predictions.json", predictions)
    meta["predictions_sha256"] = _digest(output / "predictions.json")
    _atomic_json(output / "inference.json", meta)
    print(json.dumps(meta), flush=True)
