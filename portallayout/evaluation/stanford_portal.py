"""Frozen PortalLayout on the released Stanford pairs, without reading layout labels."""
import io
import multiprocessing
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.polylayout_continuation import data, evaluate, geometry
from experiments.polylayout_four_view import frontend, radial
from portallayout.continuation import verify
from portallayout.continuation.inputs import ROOT as FROZEN, SEEDS, digest, old, read, save
from portallayout.evaluation.stanford_views import INDEX, PAIRS, ROOT, RUN, pairs, sha

OUT = RUN / "portal"
PRIOR = ROOT / "experiments/unified_evaluation_protocol/config/protocol.json"
MIRROR = np.array([-1., 1.])


def posed(rec, height):
    rt = np.asarray(rec["camera_rt_matrix"])
    R = rt[:, :3]
    c = -R.T @ rt[:, 3]
    assert np.allclose(c, rec["center_xyz_m"], atol=1e-5)
    yaw = np.degrees(np.arctan2(R[2, 0], R[2, 1]))
    return dict(id=rec["uid"], camera_height_m=height, center=(c[:2]*MIRROR).tolist(),
                rotation=float(yaw))


def ray_error(rec, rays):
    lon = 2*np.pi*((np.arange(len(rays))+.5)/len(rays)-.5)
    cam = np.stack([np.sin(lon), np.zeros_like(lon), np.cos(lon)], -1)
    xy = (cam @ np.asarray(rec["camera_rt_matrix"])[:, :3])[:, :2]
    xy /= np.linalg.norm(xy, axis=1, keepdims=True)
    return float(np.max(np.degrees(np.arccos(np.clip((rays*MIRROR*xy).sum(1), -1, 1)))))


def load_image(rec):
    with (ROOT.parent/"2D-3D-Semantics"/rec["archive"]).open("rb") as f:
        f.seek(rec["offset"])
        blob = f.read(rec["length"])
    assert sha(blob) == rec["sha256"]
    return io.BytesIO(blob)


def inputs():
    result = {}
    for path in sorted(INDEX.glob("area_*.json")):
        rooms, records = pairs(path.stem)
        for room in rooms:
            result[room["scene"]] = [records[n.split("_")[1]] for n in room["images"]]
    assert len(result) == 160 and len({r["uid"] for rows in result.values() for r in rows}) == 320
    return result


def contract(device):
    import torch
    from tools import score_spatial_rooms
    models = evaluate.frozen_models(old.ROOT, [f"T2_{s}" for s in SEEDS])
    assert frontend.CHECKPOINT_SHA256 == digest(frontend.CHECKPOINT)
    files = [Path(m.__file__) for m in (frontend, data, evaluate, geometry, radial, verify, score_spatial_rooms)]
    files += [Path(__file__), Path(__file__).with_name("stanford_views.py"), PRIOR, FROZEN/"gate.json",
              ROOT/"portallayout/models/cross_scene_matcher.py",
              ROOT/"tools/evaluate_zind_portal_geometry_val.py", *sorted(INDEX.glob("area_*.json"))]
    return dict(head=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip(),
                sources={str(f.relative_to(ROOT)):digest(f) for f in files}, pairs=digest(PAIRS),
                models=models, frontend=frontend.CHECKPOINT_SHA256, height_m=read(PRIOR)["height_m"],
                votes=read(FROZEN/"gate.json")["minimum"], device=device, torch=str(torch.__version__),
                hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu")


def observe(records, height, device):
    # The legacy frontend loops over four independent RGB frames with a batch of one.
    # Group two pairs only for file I/O. No cross-room features enter the fusion step.
    scenes = list(records)
    samples = {}
    errors = []
    for i in range(0, len(scenes), 2):
        subset = scenes[i:i+2]
        recs = [r for key in subset for r in records[key]]
        path = OUT / "observations" / f"{i:03d}.npz"
        if not path.exists():
            views = [dict(posed(r, height), image_path=load_image(r)) for r in recs]
            obs = frontend.predict(views, device)
            data._atomic_npz(path, data._inputs(views, obs))
        with np.load(path, allow_pickle=False) as f:
            pack = dict(f)
        assert pack["view_ids"].tolist() == [r["uid"] for r in recs]
        errors.extend(ray_error(r, rays) for r, rays in zip(recs, pack["rays"]))
        for j, scene in enumerate(subset):
            samples[scene] = {k:pack[k][2*j:2*j+2] for k in old.OBSERVATIONS}
        if (i+2)%10 == 0:
            print("observed", i+2, flush=True)
    assert max(errors) < .03
    save(OUT/"rays.json", dict(max_error_deg=max(errors), cameras=len(errors), columns=256))
    return samples


def fit(job):
    scene, sample, depth, min_votes, floor_m, ids = job
    variants, _, audit, _ = verify.variants(sample, depth, min_votes, include_review=False)
    row = dict(scene=scene, ids=ids, choice=audit["choice"], changed=audit["changed"])
    for mode in ("base","adaptive"):
        pred = variants[mode]
        result = dict(status=pred["status"], reason=pred.get("reason"))
        if pred["status"] == "ok":
            xy = (np.asarray(pred["polygon"]) * MIRROR).tolist()
            result.update(xy=xy, floor_m=floor_m, height_m=pred["height_m"])
        row[mode] = result
    return row


def run(stage, device, workers):
    start = time.monotonic()
    records = inputs()
    spec = contract(device)
    path = OUT/"contract.json"
    if path.exists() and read(path) != spec:
        raise ValueError("Changed model, adapter, inputs or execution environment")
    save(path, spec)
    samples = observe(records, spec["height_m"], device)
    if stage == "predict":
        import torch
        from tools.score_spatial_rooms import infer
        for seed in SEEDS:
            model = evaluate.load_model(old.ROOT, f"T2_{seed}", device)
            with torch.no_grad():
                depth = infer(model, samples, device)
            assert all(d.shape == (2,256) and np.isfinite(d).all() for d in depth.values())
            data._atomic_npz(OUT/f"depth_{seed}.npz", depth)
            print("fused", seed, len(depth), flush=True)
        save(OUT/"forward.json", dict(seconds=time.monotonic()-start,
             peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
             depth={str(s):digest(OUT/f"depth_{s}.npz") for s in SEEDS}))
        return
    forward = read(OUT/"forward.json")
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for seed in SEEDS:
            path = OUT/f"depth_{seed}.npz"
            assert digest(path) == forward["depth"][str(seed)]
            with np.load(path, allow_pickle=False) as f:
                depth = dict(f)
            jobs = []
            for scene, rows in records.items():
                floor = float(np.median([r["center_xyz_m"][2] for r in rows]) - spec["height_m"])
                jobs.append((scene,samples[scene],depth[scene],spec["votes"],floor,[r["uid"] for r in rows]))
            preds = list(pool.map(fit, jobs, chunksize=3))
            save(OUT/f"predictions_{seed}.json", preds)
            print("fit", seed, len(preds), sum(p["adaptive"]["status"]=="ok" for p in preds), flush=True)
    save(OUT/"fitting.json", dict(seconds=time.monotonic()-start, workers=workers))
