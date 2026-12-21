"""Same-room PolyLayout controls using the released model (Hanning et al., Apache-2.0).

The PortalLayout environment resolves camera identities. Only the sibling PolyLayout
interpreter imports the model. Each forward contains exactly one room, including
Stanford, whose released benchmark otherwise shares orientation over an area.
"""
import gc
import json
from itertools import islice
from pathlib import Path
import subprocess
import time

from portallayout.evaluation.benchmark_cases import PROJECT, check, read, save, sha, signature
from portallayout.evaluation.benchmark_runner import POLY

FIRST = PROJECT / "experiments/polylayout_continuation/runs/first"
RELEASE = PROJECT / "experiments/polylayout_0528_all55/contract.json"
SPLITS = ("selection", "calibration", "test", "stanford")
VIEWS = {"selection": (2, 4), "calibration": (2, 4), "test": (2, 4), "stanford": (2,)}


def inventory(split, limit=None):
    """Bind the official camera IDs and their order to actual RGB and pose records."""
    from portallayout.continuation import wall_features as wall
    from portallayout.evaluation import benchmark_poly as poly

    if split == "stanford":
        pairs = wall.stanford.inputs()
        stamps = {}
        for area in sorted({u.split(":")[0] for u in pairs}):
            group = {k: v for k, v in pairs.items() if k.startswith(area + ":")}
            stamps[area] = poly._stanford_meta(area, group)
    rows = {}
    for uid, obs, records in islice(wall.rooms(split), limit):
        ids = obs["view_ids"].tolist()
        check(len(ids) == len(records) == VIEWS[split][-1], "Mismatched camera count " + uid)
        if split == "stanford":
            stamp = stamps[uid.split(":")[0]]
            seeds = (stamp["group_seed"], stamp["global_seed"])
            check(ids == [r["uid"] for r in records], "Changed Stanford identifiers")
            # This subset of the stamp contains no annotations or archived predictions.
            fields = ("area", "group_seed", "global_seed", "views_sha256")
            stamp = {k: stamp[k] for k in fields}
        else:
            seeds, stamp = (74, 74), None
            keys = ("observation_id", "rgb_path", "center", "rotation", "camera_height_m", "sha256")
            records = [{key: r[key] for key in keys} for r in records]
        rows[uid] = dict(ids=ids, views=records, init_seed=seeds[0], seed=seeds[1], stamp=stamp)
    check(rows, "No matched inputs for " + split)
    return rows


def native_zind(prediction):
    """The frozen four-view adapter has already unreflected X, including face winding."""
    check(prediction["status"] == "ok", "Invalid ZInD prediction")
    mesh = prediction["mesh"]
    return dict(status="ok", xy=prediction["polygon"], floor_m=prediction["floor_m"],
                height_m=prediction["height_m"], vertices=mesh["verts"], faces=mesh["faces"])


def frozen_four(uid, room, contract):
    """Read only the stored B0 prediction, never its GT scores or partition branch."""
    path = FIRST / "references" / (uid + ".json")
    saved = read(path)
    pred = saved["B0"]["prediction"]
    check(saved["uid"] == uid and saved["view_ids"] == room["ids"] and
          saved["backend"] == pred["contract"] == contract and pred["device"] == "cuda",
          "Mismatched frozen B0 " + uid)
    return dict(native_zind(pred), source="B0", reference_sha256=sha(path))


def _stanford(d, conf, model, batches, room, device):
    """Use official lines and pose/segment RNG, deriving the axes from this room alone."""
    from portallayout.evaluation import benchmark_poly as poly
    seed = room["init_seed"]
    d.set_seed(room["seed"])
    inputs = d.collate([v for batch in batches for v in batch])
    check("layout_gt" not in inputs and len(inputs["image"]) == 8, "Expected a single pair")
    poses = inputs["T_w2cam"]
    rotation = d.R_from_cams(poses, seed)
    init = d.sample_layout(conf, poses, seed, R=rotation).float()
    data = d.batch_to_device(d.collate([dict(inputs, layout_init=init)]), device)
    with d.torch.inference_mode():
        result, = model(data)["layout_opt"][-1]
        return poly._prediction(result.verts.cpu().numpy(), result.faces.cpu().numpy(), False)


def checkpoint(root, split, uid, n):
    return root / "rooms" / f"{split}_{n}" / (uid + ".json")


def commit(root, split, uid, n, room, spec, prediction):
    save(checkpoint(root, split, uid, n), dict(
        inputs=signature(room), contract=spec, views=room["ids"][:n], prediction=prediction,
        checksum=signature(prediction)))


def restore(root, split, uid, n, room, spec):
    path = checkpoint(root, split, uid, n)
    if not path.exists():
        return None
    row = read(path)
    check(row["contract"] == spec and row["inputs"] == signature(room)
          and row["views"] == room["ids"][:n] and row["checksum"] == signature(row["prediction"]),
          "Changed room, weights, or prediction " + str(path))
    return row["prediction"]


def _worker(root, jobs, spec, device):
    """Run a bounded batch. No test references, training labels or GT arguments."""
    from portallayout.evaluation import benchmark_poly as poly

    backend = poly.backend
    d = backend._deps()
    check(backend._contract(device) == spec["backend"], "PolyLayout source, device or weights changed")
    conf, model = backend._model(device)
    cache = root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for split, uid, room, needed in jobs:
        start = time.monotonic()
        d.torch.cuda.reset_peak_memory_stats()
        records = dict(enumerate(room["views"][:max(needed)]))
        if split == "stanford":
            batches = poly._stanford_views(d, conf, records, cache, room["stamp"])
        else:
            batches = poly._zind_views(d, conf, records, cache, device, room["init_seed"])
        prepared = time.monotonic() - start
        for n in needed:
            start = time.monotonic()
            views = [batches[i] for i in range(n)]
            if split == "stanford":
                pred = _stanford(d, conf, model, views, room, device)
            else:
                flat = [view for block in views for view in block]
                check(len(flat) == 4*n and all("layout_gt" not in x for x in flat),
                      "Invalid per-room PolyLayout inputs")
                pred = native_zind(backend._estimate_one(d, conf, model, flat, device, room["seed"]))
                del flat
            d.torch.cuda.synchronize()
            pred.update(source="single_room_forward", seconds=time.monotonic()-start,
                        shared_prepare_s=prepared, peak_mib=d.torch.cuda.max_memory_allocated()/2**20)
            commit(root, split, uid, n, room, signature(spec), pred)
            print("PolyLayout", split, uid, n, "views", round(pred["seconds"], 3), "s", flush=True)
            del views
        del batches
        gc.collect()


def _contract():
    release = read(RELEASE)
    files = [Path(__file__), Path(__file__).with_name("benchmark_poly.py"),
             PROJECT/"portallayout/continuation/wall_features.py",
             PROJECT/"tools/run_round2_poly.py", FIRST/"manifest.json"]
    return dict(backend=release["contract"], weights=release["weights"], config=release["config"],
                revision=release["poly_commit"], yaw=release["yaw_order"], device="cuda",
                source={f.name: sha(f) for f in files}, context="single_room", layout_gt=False)


def _publish(root, split, rows, spec, total):
    counts = {}
    for n in VIEWS[split]:
        data = {uid: restore(root, split, uid, n, room, spec) for uid, room in rows.items()}
        counts[str(n)] = sum(x is not None for x in data.values())
        if len(rows) == counts[str(n)]:
            dest = root / f"{split}_{n}.json"
            if not dest.exists() or len(read(dest)) <= len(rows):
                save(dest, data)
    status = dict(split=split, full_count=total, requested=len(rows), completed=counts)
    save(root / f"progress_{split}.json", status)
    print(status, flush=True)


def run(root, splits, limit=None, prepare_only=False, batch_size=16):
    """Materialize matched B0 before spending compute on the missing controls."""
    from portallayout.continuation import inputs
    from portallayout.evaluation import stanford_portal
    root = root.resolve() / "poly"
    spec = _contract()
    contract = signature(spec)
    target = root / "contract.json"
    if target.exists():
        check(read(target) == spec, "Round 2 PolyLayout contract changed, choose a new root")
    save(target, spec)
    totals = {s:len(inputs.groups()[s]) for s in splits if s != "stanford"}
    if "stanford" in splits:
        totals["stanford"] = len(stanford_portal.inputs())
    for split in splits:
        rows = inventory(split, limit)
        check(len(rows) == min(limit or totals[split], totals[split]), "Incomplete split " + split)
        meta = root / "inputs" / (split + ".json")
        before = read(meta) if meta.exists() else {}
        small, big = sorted((rows, before), key=len)
        check(list(small.items()) == list(big.items())[:len(small)], "Input order changed " + split)
        save(meta, big)
        pending = []
        for uid, room in rows.items():
            needed = []
            for n in VIEWS[split]:
                if restore(root, split, uid, n, room, contract) is not None:
                    continue
                if split == "test" and n == 4:
                    commit(root, split, uid, n, room, contract, frozen_four(uid, room, spec["backend"]))
                else:
                    needed.append(n)
            if needed:
                pending.append((split, uid, room, needed))
        _publish(root, split, rows, contract, totals[split])
        if prepare_only:
            continue
        for pos in range(0,len(pending),batch_size):
            chunk = pending[pos:pos+batch_size]
            payload = json.dumps(dict(jobs=chunk, spec=spec),allow_nan=False)
            cmd = [str(POLY), "-Bu", "-m", "tools.run_round2_poly",
                   "--root", str(root.parent), "--worker"]
            subprocess.run(cmd, input=payload, text=True, cwd=PROJECT, check=True)
            _publish(root, split, rows, contract, totals[split])
