"""Known-pose ZInD case study using the released PolyLayout and Stanford view loader."""
from datetime import datetime
import gc
import json
from pathlib import Path
import random
import subprocess
import tempfile
import time

from experiments.polylayout_four_view import polylayout_backend as backend

ROOT = Path(__file__).resolve().parents[2]
HOUSE, FLOOR, SEED = "0528", "floor_01", 74
OUT = ROOT / "experiments/polylayout_0528_all55"
OLD = ROOT / "experiments/polylayout_0528_floor01"
ARCHIVE = ROOT / "experiments/polylayout_zind_floor_axes/run/test"
DATA = ROOT / "data/ZInD"
SAMPLER = ROOT.parent / "MultiViewRoomLayout/mvrl/sample_images_2d3ds.py"


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def inventory():
    """Only poses, camera heights, RGB and membership are exported for prediction."""
    src = DATA / HOUSE / "zind_data.json"
    data = read(src)
    scale = data["scale_meters_per_coordinate"][FLOOR]
    assert HOUSE in read(DATA / "zind_partition.json")["test"] and scale > 0
    views, full, sample, past = {}, {}, {}, {}
    rng = random.Random(1)
    archived = read(OLD / "run_record.json")["panorama_pairs"]
    for room, parts in sorted(data["merger"][FLOOR].items()):
        ids = []
        for part in parts.values():
            for name, pano in part.items():
                idx = int(name.split("_")[-1])
                path = pano["image_path"]
                pose = pano["floor_plan_transformation"]
                assert idx not in views and pano["is_inside"] and path.endswith(f"_{name}.jpg")
                views[idx] = dict(room=room, image=path, sha256=backend._digest(DATA / HOUSE / path),
                                  center=[x * scale for x in pose["translation"]], rotation=pose["rotation"],
                                  camera_height_m=pano["camera_height"] * scale * pose["scale"])
                ids.append(idx)
        full[room] = sorted(ids)
        # MultiViewRoomLayout's Stanford random sampling on ZInD annotated room lists.
        sample[room] = rng.sample(full[room], 2)
        past[room] = [int(Path(s["image"]).stem.split("_")[-1]) for s in archived[room]]
        assert set(past[room]) <= set(ids)
    assert len(full) == 9 and len(views) == len({x["sha256"] for x in views.values()}) == 55
    assert len({tuple(x["center"]) for x in views.values()}) == 55
    return dict(house=HOUSE, floor=FLOOR, split="test", meters_per_unit=scale, model_seed=SEED,
                sampler_seed=1, sampler="sorted rooms and numeric panorama IDs, random.sample(ids, 2) per room",
                yaw_degrees=list(backend.ORDER), all55=full, draw18=sample, prior18=past,
                zind_sha256=backend._digest(src), poses_zind_m=views)


def provenance(d):
    frozen = read(ARCHIVE / "contract.json")
    def head(repo):
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    current = dict(config=backend._digest(d.CONFIG), weights=backend._digest(d.get_best_checkpoint(d.EXPERIMENT)),
                   deeplsd_weights=backend._digest(d.LSD), poly_commit=head(backend.POLY),
                   mvrl_commit=head(SAMPLER.parents[1]), deeplsd_commit=head(backend.BASE / "vendor/DeepLSD"),
                   omnicv_commit=head(backend.GAP / "vendor/OmniCV-Lib"), torch=str(d.torch.__version__),
                   yaw_order=list(backend.ORDER))
    if any(frozen[k] != val for k, val in current.items()):
        raise ValueError("Released checkpoint, config or dependency mismatch with archived case")
    return dict(**current, model=d.EXPERIMENT, loader=backend._digest(Path(backend.__file__)),
                sampler_source_sha256=backend._digest(SAMPLER), gpu=d.torch.cuda.get_device_name(),
                dinov2=backend._digest(backend.POLY / "outputs/torch/hub/checkpoints/dinov2_vits14_pretrain.pth"),
                contract=backend._contract("cuda"), dtype="FP32", portal_commit=head(ROOT))


def prepare(d, conf, inv, contract):
    views = {i: dict(v, image_path=DATA / HOUSE / v["image"]) for i,v in inv["poses_zind_m"].items()}
    cache = OUT / "lines"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)
        data = backend._prepare(d, conf, views, sorted(views), folder, cache, contract, SEED)
        info = {}
        with d.np.load(folder / "rgb/line_segments.npz") as lines:
            for i in sorted(data):
                for j, yaw in enumerate(backend.ORDER):
                    name = f"v{i}_{yaw}_rgb.jpg"
                    cal = read(folder / "pose" / name.replace("rgb.jpg", "pose.json"))
                    rt = d.np.array(cal["camera_rt_matrix"])
                    center = -rt[:, :3].T @ rt[:, 3]
                    x,y = views[i]["center"]
                    assert d.np.allclose(center, [-x, y, views[i]["camera_height_m"]], atol=1e-7)
                    assert data[i][j]["l2D_mask"].sum().item() == min(100, len(lines[name]))
                    info[name] = dict(pano=i, yaw=yaw, sha256=backend._digest(folder / "rgb" / name),
                                      lines=len(lines[name]), line_sha256=backend.hashlib.sha256(lines[name].tobytes()).hexdigest(),
                                      calibration=cal)
            assert set(info) == set(lines.files) and len(info) == 220
        save(OUT / "views.json", info)
    return data


def collated(d, prepared, selection):
    return {r: d.collate([v for i in ids for v in prepared[i]]) for r,ids in selection.items()}


def original(d, conf, model, inputs, seed):
    d.set_seed(seed)
    rotation = d.R_from_cams(d.torch.cat([x["T_w2cam"] for x in inputs.values()]), seed)
    batch = [dict(x,layout_init=d.sample_layout(conf,x["T_w2cam"],seed,R=rotation).float())
             for x in inputs.values()]
    sample = d.batch_to_device(d.collate(batch), "cuda")
    assert "layout_gt" not in sample
    return model(sample)["layout_opt"][-1]


def run_call(d, conf, model, prepared, selection, mode):
    torch = d.torch
    inputs = collated(d, prepared, selection)
    counts = {k: len(v["image"]) for k,v in inputs.items()}
    assert counts == {k: 4*len(v) for k,v in selection.items()}
    print(mode, counts, flush=True)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        if mode.startswith("ragged"):
            from portallayout.evaluation.polylayout_joint import joint_forward
            polys = joint_forward(d, conf, model, inputs, SEED)
            engine = "ragged"
        else:
            polys = None
            try:
                polys = original(d, conf, model, inputs, SEED)
                engine = "original"
            except torch.cuda.OutOfMemoryError:
                print("CUDA memory limit. Retrying the same views using smaller computation blocks.", flush=True)
            if polys is None:
                gc.collect()
                torch.cuda.empty_cache()
                from portallayout.evaluation.polylayout_blocks import blocked_forward
                polys = blocked_forward(d, conf, model, inputs, SEED)
                engine = "blocked"
        rows = {}
        for r,p in zip(inputs, polys, strict=True):
            v, f = p.verts.cpu().numpy(), p.faces.cpu().numpy()
            if not f.size or not v.size or not d.np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):
                raise ValueError(f"Invalid prediction {mode} {r}")
            rows[r] = dict(status="ok", mesh=dict(verts=v.tolist(),faces=f.tolist()))
    call = dict(mode=mode, engine=engine, views=counts, seconds=time.monotonic()-start,
                peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9, seed=SEED,
                runner_sha256=backend._digest(Path(__file__)))
    if engine != "original":
        call["adapter_sha256"] = backend._digest(Path(__file__).with_name(
            "polylayout_blocks.py" if engine=="blocked" else "polylayout_joint.py"))
    print(call, flush=True)
    return dict(call=call, predictions=rows)


def run(modes):
    d = backend._deps()
    inv = inventory()
    meta = provenance(d)
    OUT.mkdir(exist_ok=True, parents=True)
    for name,obj in [("inventory",inv),("contract",meta)]:
        path = OUT / (name + ".json")
        if path.exists() and read(path) != json.loads(json.dumps(obj)):
            raise ValueError(f"Changed inputs or model in {path}")
        save(path,obj)
    print("Started",datetime.now().astimezone().isoformat(),meta["gpu"],inv["draw18"],flush=True)
    conf,model = backend._model("cuda")
    prepared = prepare(d,conf,inv,meta["contract"])
    print("Verified 220 calibrated views", flush=True)
    for mode in modes:
        which = "draw18" if mode.startswith("draw") else ("prior18" if mode.endswith("prior") else "all55")
        selection = inv[which]
        jobs = [{r: selection[r]} for r in sorted(selection,key=lambda k:len(selection[k]))] if mode.endswith("single") else [selection]
        for group in jobs:
            key = mode + ("_" + next(iter(group))[-2:] if len(group)==1 else "")
            dest = OUT / "predictions" / (key + ".json")
            if dest.exists():
                print("Already recorded",key,flush=True)
                continue
            result = run_call(d, conf, model, prepared, group, mode)
            result.update(panos=group, contract_sha256=backend._digest(OUT / "contract.json"),
                          views_sha256=backend._digest(OUT / "views.json"), time=datetime.now().astimezone().isoformat())
            save(dest, result)
            gc.collect()
            d.torch.cuda.empty_cache()
