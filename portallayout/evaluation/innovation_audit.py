"""Independent reference and matched checks for the three layout studies."""
import hashlib
import json
from pathlib import Path

import numpy as np
from shapely import wkt
from shapely.geometry import Polygon

from portallayout.partition import data, inference, reconstruction

EXPERIMENTS = Path(__file__).resolve().parents[2] / "experiments"
SOURCE = EXPERIMENTS / "partition_transfer/runs/main"
RUN = EXPERIMENTS / "innovation_20261216"
STRATA = {"selection": (16, 16, 98), "calibration": (18, 14, 102), "target_val": (19, 18, 93)}
HISTORICAL = {"hidden_test": (250, 138, 2512), "target_test": (18, 17, 83),
              "simple_test": (94, 51, 518)}
SEEDS = (123, 3407, 2026)


def read(path):
    return path.read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, why):
    if not condition:
        raise ValueError(why)


def inventory(historical=False):
    """Validate every source panorama, split, frozen cache and model fingerprint."""
    m = load(SOURCE / "manifest.json")
    excluded = {u.split("/")[0] for part in ("source_train", "aux_train", "target_train", "test")
                for u in m[part]}
    sources = {k: load(SOURCE / f"cache/{k}.json") for k in ("source", "weak")}
    if historical:
        sources["evaluation"] = load(SOURCE / "cache/evaluation.json")
        excluded = {u.split("/")[0] for k in (*STRATA, "source_train", "aux_train", "target_train")
                    for u in m[k]}
        combined = m["hidden_test"] + m["target_test"]
        require(set(combined) == set(m["complex_test"]) and
                sorted(combined + m["simple_test"]) == sorted(m["test"]), "test manifest")
    inputs = {}
    for group, expected in (HISTORICAL if historical else STRATA).items():
        uids = m[group]
        homes = {u.split("/")[0] for u in uids}
        require(not homes & excluded, "overlapping homes: " + group)
        if not historical:
            excluded.update(homes)
        n = 0
        for uid in uids:
            stage = "evaluation" if historical else ("weak" if group == "target_val" else "source")
            item = sources[stage][uid]
            require(uid not in inputs, "room in multiple groups: " + uid)
            path = SOURCE / "cache/all" / (uid + ".npz")
            digest = sha(path)
            require(digest == item["files"]["all/" + uid], "cache drift: " + uid)
            with np.load(path, allow_pickle=False) as z:
                ids = z["view_ids"].tolist()
                require(ids == item["views"] and len(ids) == len(set(ids)), "views: " + uid)
                for seed in SEEDS:
                    depth = z[f"depth_{seed}"]
                    require(depth.shape == (len(ids), 256) and np.isfinite(depth).all(), uid)
                inputs[uid] = dict(group=group, view_ids=ids, centers=z["centers"].tolist(),
                                   cache_sha256=digest)
            n += len(ids)
        require((len(set(uids)), len(homes), n) == expected and len(uids) == expected[0], group)
    contract = load(SOURCE / "cache/contract.json")
    models = {}
    for seed in SEEDS:
        name = f"T2_{seed}"
        model = EXPERIMENTS / "polylayout_continuation/runs/first/models" / name / "best.pt"
        models[name] = sha(model)
        require(models[name] == contract["weights"][name]["sha256"], name)
        frozen = load(SOURCE / f"validation/{seed}/contract.json")
        for key in ("joint", "weak"):
            folder = SOURCE / f"models/{seed}/{key}"
            checksum = sha(folder / "best.pt")
            require(checksum == frozen["weights"][key] == load(folder / "complete.json")["sha256"], key)
            models[f"{key}_{seed}"] = checksum
    return dict(inputs=inputs, models=models, manifest=sha(SOURCE / "manifest.json"),
                code={str(p.relative_to(EXPERIMENTS.parent)): sha(p) for p in
                      map(Path, (reconstruction.__file__, reconstruction.verify.__file__,
                                 reconstruction.verify.geometry.__file__, inference.__file__))})


def reference_job(uid):
    rows = []
    for seed in SEEDS:
        obs = inference.observation(SOURCE, "all", uid, seed)
        base, matched = reconstruction.whole_pair(obs, seed)
        rows.append(dict(seed=seed, uid=uid, whole=base.wkt if base is not None else None,
                         matched=matched.wkt if matched is not None else None))
    return rows


def reference(workers, historical=False):
    """Regenerate the standard and matched whole-room controls before reading labels."""
    from concurrent.futures import ProcessPoolExecutor

    result = inventory(historical)
    print(f"verified {len(result['inputs'])} rooms and {len(result['models'])} weights", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(reference_job, sorted(result["inputs"])), 1):
            rows.extend(batch)
            if i % 5 == 0:
                print(f"reference rooms {i}", flush=True)
    result["rows"] = rows
    return result


def scores(poly, truth):
    require(not poly.is_empty and poly.is_valid and poly.geom_type in ("Polygon", "MultiPolygon"),
            "invalid output shape")
    inter = truth.intersection(poly).area
    return dict(iou=inter / (truth.area + poly.area - inter), missed_m2=truth.area - inter,
                excess_m2=poly.area - inter, components=len(getattr(poly, "geoms", [poly])))


def compare(a, b, uids):
    """Require all seeds on both sides. Resample homes, retaining equal room weights."""
    pairs = []
    for uid in uids:
        values = [[arm.get((uid, s)) for s in SEEDS] for arm in (a, b)]
        if all(x is not None and np.isfinite(x) for row in values for x in row):
            pairs.append((uid.split("/")[0], *np.mean(values, axis=1)))
    result = dict(total=len(uids), paired=len(pairs), missing=len(uids) - len(pairs))
    if not pairs:
        return dict(result, homes=0, delta_pp=None, ci95_pp=None)
    homes, idx = np.unique([p[0] for p in pairs], return_inverse=True)
    left, right = np.asarray([p[1:] for p in pairs]).T
    delta = right - left
    result.update(homes=len(homes), baseline_pct=100*left.mean(), experiment_pct=100*right.mean(),
                  delta_pp=100*delta.mean(), improved=int((delta > 1e-8).sum()),
                  tied=int((np.abs(delta) <= 1e-8).sum()), worsened=int((delta < -1e-8).sum()),
                  ci95_pp=None)
    if len(homes) > 1:
        draws = np.random.default_rng(1).integers(len(homes), size=(5000, len(homes)))
        changes = np.bincount(idx, weights=delta)[draws].sum(axis=1)
        count = np.bincount(idx)[draws].sum(axis=1)
        result["ci95_pp"] = np.percentile(changes / count * 100, [2.5, 97.5]).tolist()
    return result


# For every comparison the second arm is the intervention. Oracle rows are
# restricted by the source manifest, not by prediction validity.
PAIRS = {
    "termination": [("matched", "matched_open"), ("matched_nogate", "matched_open"),
                    ("matched_shift", "matched_open"), ("fusion", "open")],
    "ownership": [("oracle_old", "oracle_owned"), ("matched", "oracle_owned"),
                  ("oracle_hard", "oracle_owned"), ("pred_old", "pred_owned"),
                  ("matched", "pred_owned"), ("pred_hard", "pred_owned"),
                  ("joint_budget", "pred_owned")],
    "unified": [("matched", "unified"), ("gate", "unified_no_fill"),
                ("unified_no_fill", "unified"), ("gate", "unified"),
                ("matched4", "unified4"), ("whole", "matched")],
}


def study_rows(root, name):
    path = root / name / ("rows.jsonl" if name == "termination" else "rows.json")
    rows = list(map(json.loads, read(path).splitlines())) if path.suffix == ".jsonl" else load(path)
    return rows, sha(path)


def keyed(rows, expected):
    result = {(r["uid"], r["seed"]): r for r in rows}
    require(len(result) == len(rows) and set(result) == set(expected), "duplicate or missing pairs")
    return result


def budget_control(arms):
    """Retrospective diagnostic only. Match actual local attempts before scoring."""
    counts = {arms[a]["total_solves"] - arms["whole"]["total_solves"]
              for a in ("pred_old", "pred_owned", "pred_hard")}
    require(counts in ({0}, {2}), "no common exact-call control")
    return "matched" if counts == {2} else "whole"


def check_calls(study, arms):
    field = {"termination": "solves", "ownership": "total_solves", "unified": "calls"}[study]
    base = arms["adaptive" if study == "termination" else "whole"][field]
    require(base in (1, 8), "unexpected base budget")
    if study == "unified":
        require(arms["gate"][field] == arms["unified_no_fill"][field],
                "different budgets for the same candidate pool")
    for key, x in arms.items():
        n = x[field]
        if (study == "termination" and key not in ("adaptive", "matched")
                and not key.startswith("matched_")):
            valid = n == 1
        elif key in ("gate", "unified_no_fill") or (
                study == "ownership" and key not in ("whole", "matched")):
            valid = base <= n <= base + 2
        elif key in ("whole", "adaptive"):
            valid = n == base
        elif key in ("matched4", "unified4"):
            valid = n == base + 4
        else:
            valid = n == base + 2
        require(valid, f"bad {study} budget {key}: {n} vs {base}")
    return base


def verify(path, historical=False):
    """Re-score every saved WKT and enforce view-, budget- and geometry-level parity."""
    root = path.parent
    ref = load(path)
    current = inventory(historical)
    require(all(ref[k] == val for k, val in current.items()), "frozen reference drift")
    roster = ref["inputs"]
    expected = {(u, s) for u in roster for s in SEEDS}
    controls = keyed(ref["rows"], expected)
    manifest = load(SOURCE / "manifest.json")
    groups = {k: manifest[k] for k in (HISTORICAL if historical else STRATA)}
    groups["all"] = sorted(roster)
    if historical:
        groups["complex"] = manifest["complex_test"]
    oracle = manifest["source_test"] if historical else groups["selection"] + groups["calibration"]
    groups["source"] = oracle
    rooms = data.rooms(groups["all"])
    truth = {u: Polygon(r["room_polygon"]) for u, r in rooms.items()}
    by_seed = {}
    audits = {}
    impressions = []
    for name, pairs in PAIRS.items():
        rows, digest = study_rows(root, name)
        indexed = keyed(rows, expected)
        values = {}
        max_err = 0.
        max_area = 0.
        missing = 0
        checks = 0
        for k, row in indexed.items():
            uid, seed = k
            meta = roster[uid]
            require(row["view_ids"] == meta["view_ids"] and row["group"] == meta["group"],
                    f"{name}: view/group mismatch {k}")
            arms = row["arms"]
            has_oracle = name == "ownership" and uid in oracle
            require(any(a.startswith("oracle") for a in arms) == has_oracle,
                    f"{name}: Oracle boundary {k}")
            requested = {a for pair in pairs for a in pair
                         if a != "joint_budget" and (has_oracle or not a.startswith("oracle"))}
            requested.add("adaptive" if name == "termination" else "whole")
            if name == "termination":
                requested.update(("nogate", "shift"))
            require(requested <= arms.keys(), f"{name}: missing arm {k}")
            base_calls = check_calls(name, arms)
            require(by_seed.setdefault(k, base_calls) == base_calls, f"base calls {k}")
            for arm, out in arms.items():
                value = values.setdefault(arm, {})
                if out["wkt"] is None:
                    require(out["iou"] is None, "score without geometry")
                    missing += 1
                    continue
                p = wkt.loads(out["wkt"])
                v = scores(p, truth[uid])
                diff = abs(v["iou"] - out["iou"])
                require(diff < 1e-7, f"score mismatch {k} {arm}: {diff}")
                max_err = max(max_err, diff)
                checks += 1
                value[k] = v["iou"]
                if arm in ("whole", "adaptive", "matched"):
                    key = "matched" if arm == "matched" else "whole"
                    control = wkt.loads(controls[k][key])
                    area = p.symmetric_difference(control).area
                    require(area < 1e-6, f"changed control {k} {name} {key}: {area}")
                    max_area = max(max_area, area)
            if name == "ownership":
                control = budget_control(arms)
                values.setdefault("joint_budget", {})[k] = values[control].get(k)
        audits[name] = dict(rows=len(rows), rows_sha256=digest, geometries=checks,
                            missing=missing, max_abs_iou_error=max_err,
                            max_control_symdiff_m2=max_area)
        for left, right in pairs:
            for group, uids in groups.items():
                if right.startswith("oracle") and group not in (
                        ("source",) if historical else ("source", "selection", "calibration")):
                    continue
                if group == "source" and name != "ownership":
                    continue
                effect = compare(values[left], values[right], uids)
                impressions.append(dict(study=name, group=group, left=left, right=right, **effect))
    summary = dict(development=not historical, rooms=len(roster), room_seeds=len(controls),
                   reference_sha256=sha(path), checks=audits, comparisons=impressions)
    (root / "audit.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
    print(json.dumps(audits, indent=2))
    return summary
