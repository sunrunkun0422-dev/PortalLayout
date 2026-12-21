"""Full-area PolyLayout inference, holding only one scale of large feature maps.

Adapted from Hanning et al., PolyLayout (Apache-2.0), revision e4220b7,
pixloc/pixlib/models/{dinov2,layout_refiner}.py. The upstream extractor
already loops over rooms. Replace its list-then-stack with preallocated
tensors and reuse feature storage for normalization. Keep the original
batch dimensions and operation order throughout the optimization.
"""
import json
from pathlib import Path
import resource
import time

from experiments.polylayout_four_view.polylayout_backend import _atomic_json, _deps, _digest
from portallayout.evaluation.stanford_poly import DEFAULT_ROOT, _sources


def _extract(extractor, images, device):
    levels = [{} for _ in extractor.scales]
    for i, image in enumerate(images):
        result = extractor({"image": image.to(device)})
        for key, maps in result.items():
            for level, value in enumerate(maps):
                if not i:
                    # The fine feature tensor alone reaches 8.57 GiB on Area 6.
                    storage = "cpu" if key == "feature_maps" and level == 0 else device
                    levels[level][key] = value.new_empty((len(images), *value.shape), device=storage)
                levels[level][key][i].copy_(value)
        del value, maps, result
    return levels


def _solve_scale(torch, model, data, layout, level, maps):
    camera = data["camera"].scale(1 / model.extractor.scales[level])
    optimizer = model.optimizer[level]
    features = maps.pop("feature_maps").to(camera.device)
    weights = maps["confidences"]
    pixels, visible = model.sample_points(weights, camera)
    samples, mask, _ = optimizer.interpolator(features, pixels)
    mask &= visible
    sample_weights = optimizer.interpolator(weights, pixels)[0]
    if model.conf.normalize_features:
        normalize = torch.nn.functional.normalize
        samples = normalize(samples, dim=-1)
        # All raw samples were read above. Inference needs no backward graph.
        normalize(features, dim=2, out=features)
    # The medium-scale Jacobian reaches 10.66 GiB for the 39-room area.
    # Release its dense input before that allocation. Bring it back only during
    # full-batch interpolation. The sample points, arithmetic and RNG are intact.
    original = optimizer.cost_fn.interpolator
    if level == 1 and features.is_cuda:
        features = features.cpu()

        def interpolate(tensor, points, *args, **kwargs):
            return original(tensor.to(points.device), points, *args, **kwargs)

        optimizer.cost_fn.interpolator = interpolate
    try:
        layout, _ = optimizer(dict(
            layout_init=layout, T_w2cam=data["T_w2cam"], camera=camera,
            p2D=camera.normalize(pixels), F=features, F_interp=samples, mask=mask,
            Wf=weights, Wf_interp=sample_weights, E=maps["edge_maps"], We=maps["edge_confidences"],
            l2D=data["lines2D"], l2D_mask=data["l2D_mask"]))
    finally:
        optimizer.cost_fn.interpolator = original
    if level and model.conf.split_layout_thr:
        layout = layout.split(model.conf.split_layout_thr, model.conf.split_layout_max_walls)
    return layout.detach()


def _forward(torch, model, data, images, device):
    if (model.training or not model.conf.duplicate_optimizer_per_scale
            or model.conf.optimizer.name != "multi_room_optimizer"
            or model.conf.point_sampling != "guided" or not model.conf.pre_optimize_vp):
        raise ValueError("Expected the released Stanford evaluation configuration")
    levels = _extract(model.extractor, images, device)
    layout = model.optimize_vp(data["layout_init"], data["T_w2cam"], data["lines2D"], data["l2D_mask"])
    for level in reversed(range(len(levels))):
        print("PolyLayout full batch", len(images), "rooms, scale", level, flush=True)
        if device == "cuda":
            torch.cuda.empty_cache()
        layout = _solve_scale(torch, model, data, layout, level, levels.pop())
    return layout


def infer(area, root=DEFAULT_ROOT, device="cuda"):
    d = _deps()
    from pixloc.pixlib.datasets.stanford2d3ds import Stanford2D3DS

    torch = d.torch
    views = root.resolve() / "views"
    output = root / "poly_stream" / area
    expected, stamp = _sources(d, area, views)
    stamp["source_sha256"][Path(__file__).name] = _digest(Path(__file__))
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
    images = sample.pop("image")
    if rooms != expected or tuple(images.shape[:2]) != (len(rooms), 8):
        raise ValueError("Official group changed")
    data = d.batch_to_device(sample, device)
    if device == "cuda":
        torch.cuda.synchronize()
    before = time.perf_counter()
    with torch.inference_mode():
        outputs = _forward(torch, model, data, images, device)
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
                forward="full_batch_streamed", cpu_loader_workers=0,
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
