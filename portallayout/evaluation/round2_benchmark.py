"""Offline, per-seed scoring of the frozen all-view and strict two-view predictions.

Run in the PolyLayout environment for native mesh IoU. No inference module is
imported here. A Stanford area union is a diagnostic over the published rooms.
"""
from pathlib import Path

from portallayout.evaluation import benchmark_cases as bc, benchmark_geometry as geometry
from portallayout.evaluation import benchmark_report as historical, benchmark_runner
from portallayout.evaluation.round2_metrics import room_stats


def _case(key, manifest):
    expected = manifest["cases"][key]
    case = bc.read(bc.DEFAULT_ROOT / "inputs" / (key + ".json"))
    bc.check(bc.case_key(case) == key and bc.signature(case) == expected,
             "Benchmark input changed " + key)
    return case


def _current(folder, key, case):
    contract = bc.read(folder / "contract.json")
    spec = bc.read(folder / "benchmark_contract.json")
    adapter = Path(__file__).parents[1] / "continuation/round2_full.py"
    bc.check(spec == dict(pipeline=bc.signature(contract), source=bc.sha(adapter),
                          benchmark=bc.sha(bc.DEFAULT_ROOT / "manifest.json")),
             "Changed benchmark contract " + key)
    saved = bc.read(folder / "benchmark" / (key + ".json"))
    predictions = saved["predictions"]
    bc.check(saved["run"] == bc.signature(spec) and saved["checksum"] == bc.signature(predictions),
             "Invalid round-two checkpoint " + key)
    field = "uid" if case["dataset"] == "stanford" else "observation_id"
    ids = {room: [r[field] for r in views] for room, views in case["rooms"].items()}
    bc.check(saved["ids"] == ids, "Changed room or camera IDs " + key)
    expected = {f"{model}_{seed}/{arm}" for seed in contract["seeds"] for model in ("Z3", "Z5")
                for arm in ("one", "A0", "C0", "A4", "A7")}
    bc.check(set(predictions) == expected, "Changed models, seeds or arms " + key)
    for name, preds in predictions.items():
        label, arm = name.split("/")
        model, seed = label.split("_")
        yield model, arm, int(seed), preds, None


def _original(case):
    """Use the benchmark's own shared one-camera fallback and recovery binding."""
    outputs, recovery = {}, {}
    for kind in benchmark_runner.engines(case):
        path = benchmark_runner.checkpoint(bc.DEFAULT_ROOT, case, kind)
        engine = "portal" if kind == "portal" else "poly"
        stamp = bc.signature(bc.read(bc.DEFAULT_ROOT / (engine + "_contract.json")))
        saved = benchmark_runner.checked_result(path, case, stamp)
        bc.check(saved["kind"] == kind, "Changed historical variant " + str(path))
        if "recovery" in saved:
            recovery[kind] = historical.check_recovery(saved, path)["strategy"]
        outputs[kind] = saved["predictions"]
        if kind != "portal":
            multi = {room for room, views in case["rooms"].items() if len(views) >= 2}
            bc.check(set(outputs[kind]) == multi, "PolyLayout room mismatch " + str(path))
    for branch, by_seed in historical.predictions(case, outputs):
        if branch in ("C1", "C2"):
            for seed, preds in by_seed.items():
                yield "C", branch, int(seed), preds, None
        elif branch in ("A1", "A2", "A3"):
            arm = "stock" if branch == "A1" else "joint"
            yield "Poly", arm, 0, by_seed["poly"], recovery.get(arm)


def score_case(root: Path, key: str):
    """Return individual room and union rows. Keep zero-view rooms in the reference."""
    manifest = bc.read(bc.DEFAULT_ROOT / "manifest.json")
    case = _case(key, manifest)
    rooms, group, draw = case["rooms"], case["group"], case["draw"]
    stanford = case["dataset"] == "stanford"
    full = rooms
    if draw:
        bc.check(not stanford and group in manifest["strict"] and 1 <= draw <= 5,
                 "Outside the strict two-view protocol " + key)
        full = _case(f"zind/{group}/all", manifest)["rooms"]
        bc.check(rooms.keys() == full.keys() and all(
            len(views) == 2 and all(v in full[r] for v in views) for r, views in rooms.items()),
            "Two-view input differs from the full benchmark " + key)

    outputs = [*_original(case), *_current(Path(root) / "predictions", key, case)]
    observed = {room for room, views in rooms.items() if views}
    original_c = next(preds for model, _, _, preds, _ in outputs if model == "C")
    shared = {r: original_c[r] for r in observed if len(rooms[r]) == 1}
    for model, arm, seed, preds, _ in outputs:
        bc.check(set(preds) == observed and all(preds[r] == p for r, p in shared.items()),
                 f"Room coverage or single-view mismatch {key}/{model}_{seed}/{arm}")

    gt = geometry.truth(case)
    shared_scores = {r: room_stats(pred, gt[r]) for r, pred in shared.items()}
    split = "expanded" if stanford else "strict" if draw else "floors"
    room_rows, floor_rows = [], []
    for model, arm, seed, preds, recovery in outputs:
        info = dict(split=split, views="2" if draw else "all", group=group, draw=draw,
                    model=model, arm=arm, seed=seed, recovery=recovery)
        valid = []
        for room, views in rooms.items():
            pred = preds.get(room, {})
            stats = shared_scores[room] if room in shared else room_stats(pred, gt[room])
            status = pred.get("status", "missing") if views else "no_view"
            if stats["iou2d"] is not None:
                valid.append(stats["iou2d"])
            elif status == "ok":
                status = "invalid_geometry"
            room_rows.append(dict(**info, uid=room if stanford else group + "/" + room,
                                  available=len(full[room]), inputs=len(views), status=status,
                                  reason=pred.get("reason"), shared_single=room in shared,
                                  has_height=gt[room].get("height_m") is not None,
                                  base_ms=pred.get("base_ms"), refine_ms=pred.get("refine_ms"),
                                  choice=pred.get("choice"), **stats))
        # A missing camera does not remove the reference footprint. Report solver
        # coverage against the observed rooms separately from total room count.
        state = "ok" if len(valid) == len(observed) else "partial"
        floor_rows.append(dict(**info, uid=group, available=sum(map(len, full.values())),
                               inputs=sum(map(len, rooms.values())), room_count=len(rooms),
                               observed=len(observed), predicted=len(valid),
                               room_iou=sum(valid)/len(valid) if valid else None,
                               status=state if observed else "no_view",
                               **geometry.floor_metrics(preds, gt)))
    return room_rows, floor_rows
