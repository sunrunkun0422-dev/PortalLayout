"""Frozen partition study. Only labelled source houses fit or calibrate the gate."""
from collections import Counter
from pathlib import Path

import numpy as np
from shapely import wkt
from shapely.geometry import Polygon

from portallayout.continuation import floor, inputs, verify
from portallayout.continuation.inputs import digest, read, save
from portallayout.partition import data, inference, metrics, reconstruction as backend, training

MODES = ("all", "four")
FLOOR_ARMS = ("whole", "direct_gate", "weak_gate")


def _lock(path, value):
    if path.exists():
        if read(path) != value:
            raise RuntimeError("Source or training contract changed: " + str(path))
    else:
        save(path, value)


def contract(root, seed, arms, include_folds):
    folders = [training.path(root, key, seed) for key in arms if key != "shifted"]
    if include_folds:
        folders += [training.path(root, "joint", seed, i) for i in range(5)]
    files = [Path(m.__file__) for m in (inference, data, training, training.network, metrics,
             backend, verify, verify.geometry, verify.radial, inputs, floor,
             inference.reprojection, inference.scoring)]
    files.extend([Path(__file__), root / "manifest.json", root / "cache/contract.json",
                  inputs.ROOT / "floors/index.json", inputs.ROOT / "single.json",
                  inputs.ROOT / "views.json", inputs.ROOT / "gate.json"])
    result = dict(seed=seed, source={str(p): digest(p) for p in files}, weights={})
    for folder in folders:
        config = read(folder / "contract.json")
        if (config["seed"] != seed or config["cache"] != digest(root / "cache/contract.json")
                or config["manifest"] != digest(root / "manifest.json")
                or any(digest(Path(training.__file__).parent / k) != sha
                       for k, sha in config["code"].items())):
            raise ValueError("Incompatible partition checkpoint " + str(folder))
        result["weights"][folder.name] = training.selected(folder)["sha256"]
    return result


def _summary(rows, arms):
    output = {}
    for name in ("whole",) + tuple(arms):
        subset = [r["methods"][name] for r in rows.values()]
        valid = [r["iou"] for r in subset if r["iou"] is not None]
        output[name] = dict(iou=float(np.mean(valid)) if valid else None,
                            n=len(subset), valid=len(valid), applied=sum(r["applied"] for r in subset),
                            reasons=dict(Counter(r["reason"] for r in subset if r["reason"])))
    return output


def transfer_validation(root, m, seed, device, pool):
    """Diagnostics only. Never select models or thresholds using these 19 rooms."""
    arms = ("joint", "direct", "weak")
    folder = root / "validation" / str(seed)
    _lock(folder / "contract.json", contract(root, seed, arms, False))
    for group in ("selection", "target_val"):
        dst = folder / (group + ".json")
        if dst.exists():
            continue
        ids = m[group]
        pred = inference.predict_rooms(root, ids, seed, "all", arms, device, folder / group,
                                       score_ids=set(ids) if group == "selection" else set())
        rows = dict(pool.map(inference.room_job, ((root, uid, "all", seed, pred[uid], None, False, False)
                                                for uid in ids)))
        stats = {a: metrics.summarize([r["partitions"][a] for r in rows.values()
                                        if a in r["partitions"]]) for a in arms}
        summary = _summary(rows, arms)
        save(dst, dict(rows=rows, summary=summary, partition=stats, diagnostic_only=True))
        print("validation", seed, group, summary, stats, flush=True)


def _examples(root, ids, seed, mode, device, pool, fold=None):
    pred = inference.predict_rooms(root, ids, seed, mode, ["joint"], device, fold=fold)
    return dict(pool.map(inference.gain_example,
                         ((root, u, mode, seed, item["predictions"]["joint"])
                          for u, item in pred.items()), chunksize=2))


def calibrate(root, m, seed, mode, device, pool):
    folder = root / "gain" / str(seed) / mode
    _lock(folder / "contract.json", contract(root, seed, ["joint"], True))
    mapping = training.folds(m)
    fold_rows = {}
    for i in range(5):
        ids = [uid for uid in m["source_train"] if mapping[uid.split("/")[0]] == i]
        used = read(training.path(root, "joint", seed, i) / "contract.json")["train"]
        if ({u.split("/")[0] for u in used} & {u.split("/")[0] for u in ids} or
                used != training.lists(m, "joint", i)[0]):
            raise RuntimeError("Fold home leakage")
        dst = folder / ("fold%d.json" % i)
        if not dst.exists():
            save(dst, _examples(root, ids, seed, mode, device, pool, i))
        rows = read(dst)
        if set(rows) != set(ids):
            raise RuntimeError("Incomplete cross-fitting fold")
        fold_rows.update(rows)
    if set(fold_rows) != set(m["source_train"]):
        raise RuntimeError("Incomplete out-of-fold coverage")
    x = [v["x"] for v in fold_rows.values()]
    y = [v["y"] for v in fold_rows.values()]
    model = backend.fit_gain(x, y, [u.split("/")[0] for u in fold_rows])
    calibration = folder / "heldout.json"
    if not calibration.exists():
        save(calibration, _examples(root, m["calibration"], seed, mode, device, pool))
    rows = read(calibration)
    if set(rows) != set(m["calibration"]):
        raise RuntimeError("Incomplete calibration")
    scores = [backend.predict_gain(model, v["x"]) for v in rows.values()]
    rule = backend.calibrate_gain(scores, [v["y"] for v in rows.values()],
                                  [u.split("/")[0] for u in rows])
    gate = dict(model=model, calibration=rule)
    _lock(folder / "gate.json", gate)
    print("gain", seed, mode, model["n"], rule["status"], rule["threshold"], flush=True)
    return gate


def evaluate(root, m, seed, mode, device, pool, gate):
    folder = root / "results" / str(seed)
    target = folder / (mode + ".json")
    if target.exists():
        stored = read(target)
        if stored["gate"] != gate:
            raise ValueError("Room results used a different gate")
        rows = stored["rows"]
    else:
        ids = m["test"]
        pred = inference.predict_rooms(root, ids, seed, mode, inference.ARMS, device,
                                       root / "masks" / str(seed) / mode, score_ids=set(m["source_test"]))
        rows = {}
        for start in range(0, len(ids), 32):
            part = ids[start:start + 32]
            block = folder / "chunks" / mode / ("%04d.json" % start)
            if not block.exists():
                jobs = ((root, u, mode, seed, pred[u], gate, True, True) for u in part)
                save(block, dict(pool.map(inference.room_job, jobs)))
            chunk = read(block)
            if set(chunk) != set(part):
                raise ValueError("Incomplete result block " + str(block))
            rows.update(chunk)
            print("room scores", mode, seed, len(rows), flush=True)
        save(target, dict(rows=rows, gate=gate))
    if set(rows) != set(m["test"]):
        raise ValueError("Incomplete test coverage")
    return rows


def floor_job(job):
    root, uid, seed, item, gate = job
    obs = inference.observation(root, "all", uid, seed)
    results = inference.reconstruct(obs, seed, item["predictions"], gate, full=False)
    return uid, {name: dict(wkt=None if p is None else p.wkt, diagnostics=stats,
                            applied=p is not None and name != "whole")
                 for name, (p, stats) in results.items()}


def floor_scores(root, seed, device, pool, rows, gate):
    dst = root / "results" / str(seed) / "floors.json"
    index = read(inputs.ROOT / "floors/index.json")
    single = read(inputs.ROOT / "single.json")["results"]
    views = read(inputs.ROOT / "views.json")
    ids = [u for f in index["eligible"] for u in index["rooms"][f]]
    count = sum(len(views[u]["views"]) for u in ids)
    if len(index["eligible"]) != 196 or len(ids) != 1655 or count != 4774:
        raise ValueError("Changed floor denominator")
    if dst.exists():
        stored = read(dst)
        if (set(stored["rows"]) != set(index["eligible"]) or stored["panoramas"] != count
                or stored["gate"] != gate):
            raise ValueError("Changed floor results or calibration")
        return
    extra = [u for u in ids if u not in rows and views[u]["status"] == "ok"]
    pred = inference.predict_rooms(root, extra, seed, "all", ["direct", "weak"], device)
    other = dict(pool.map(floor_job, ((root, u, seed, pred[u], gate) for u in extra)))
    output = {}
    for f in index["eligible"]:
        us = index["rooms"][f]
        rooms = data.rooms(us)
        truth = {u: Polygon(room["room_polygon"]) for u, room in rooms.items()}
        results = {}
        for key in FLOOR_ARMS:
            merged = {}
            for u in us:
                shape = None
                if u in rows:
                    shape = rows[u]["methods"][key]["wkt"]
                elif u in other:
                    shape = other[u][key]["wkt"] or other[u]["whole"]["wkt"]
                elif u in single:
                    if [single[u]["view_id"]] != views[u]["views"]:
                        raise ValueError("Single-camera source mismatch " + u)
                    if single[u]["polygon"]:
                        merged[u] = Polygon(single[u]["polygon"])
                if shape:
                    merged[u] = wkt.loads(shape)
            results[key] = floor.measure(truth, merged)
        output[f] = results
    save(dst, dict(rows=output, extra=other, predictions=pred, gate=gate,
                   excluded=index["excluded"], panoramas=sum(len(views[u]["views"]) for u in ids)))
    print("floor scores", seed, len(output), flush=True)


def test(root, m, seed, device, pool):
    protocol = contract(root, seed, inference.ARMS, True)
    gates = {mode: calibrate(root, m, seed, mode, device, pool) for mode in MODES}
    _lock(root / "results" / str(seed) / "freeze.json", dict(protocol=protocol, gates=gates))
    for mode in MODES:
        rows = evaluate(root, m, seed, mode, device, pool, gates[mode])
        if mode == "all":
            floor_scores(root, seed, device, pool, rows, gates[mode])
