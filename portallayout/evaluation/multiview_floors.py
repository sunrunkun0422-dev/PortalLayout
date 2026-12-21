"""Re-score the December 21 full-floor comparison without shared single-view predictions."""
from collections import Counter
from statistics import mean

from portallayout.evaluation import benchmark_cases as bc, benchmark_geometry as geo
from portallayout.evaluation import benchmark_recovery, benchmark_runner, round2_benchmark


def floor_scores(rooms, predictions, truth):
    """Keep the complete target even if only a subset of rooms has a prediction."""
    multi = sorted(k for k, views in rooms.items() if len(views) >= 2)
    bc.check(set(truth) == set(rooms), "Reference rooms differ from the input manifest")
    bc.check(all(geo._footprint(v) is not None for v in truth.values()), "Invalid reference")
    scores = {}
    for name, by_seed in predictions.items():
        values = []
        for pred in by_seed.values():
            bc.check(set(multi) <= set(pred) <= set(rooms), "Inconsistent predicted room IDs")
            native = {k: pred[k] for k in multi}
            bc.check(all(geo._footprint(v) is not None for v in native.values()), "Invalid prediction")
            score = geo.floor_metrics(native, truth)["iou2d"]
            bc.check((score is not None) == bool(multi), "Unexpected floor coverage")
            if score is not None:
                values.append(score)
        scores[name] = mean(values) if values else None
    return scores


def evaluate(folder):
    manifest = bc.read(bc.DEFAULT_ROOT / "manifest.json")
    poly_contract = bc.signature(bc.read(bc.DEFAULT_ROOT / "poly_contract.json"))
    keys = sorted(k for k in manifest["cases"] if k.startswith("zind/") and k.endswith("/all"))
    bc.check(keys, "No ZInD all-view cases")
    counts = Counter()
    valid = []
    for key in keys:
        case = round2_benchmark._case(key, manifest)
        rooms = case["rooms"]
        counts.update(min(2, len(v)) for v in rooms.values())
        path = benchmark_runner.checkpoint(bc.DEFAULT_ROOT, case, "joint")
        saved = benchmark_runner.checked_result(path, case, poly_contract)
        bc.check(saved["kind"] == "joint", "Expected joint PolyLayout predictions")
        if "recovery" in saved:
            benchmark_recovery.check_recovery(saved, path)
        preds = {"Poly/joint": {0: saved["predictions"]}, "Z5/A0": {}, "Z5/A7": {}}
        for model, arm, seed, pred, _ in round2_benchmark._current(folder, key, case):
            if model == "Z5" and arm in ("A0", "A7"):
                preds[model + "/" + arm][seed] = pred
        for method in ("Z5/A0", "Z5/A7"):
            bc.check(set(preds[method]) == set(map(int, bc.SEEDS)), "Missing Z5 seeds")
        scores = floor_scores(rooms, preds, geo.truth(case))
        if all(v is not None for v in scores.values()):
            valid.append(scores)
    return dict(floors=len(keys), common_valid=len(valid), rooms_without_views=counts[0],
                single_view_rooms=counts[1], multiview_rooms=counts[2],
                iou2d={k: mean(v[k] for v in valid) if valid else None for k in scores})
