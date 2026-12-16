"""Verify all seed/mode populations, gates, fallback outputs and historical parity."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from portallayout.continuation import inputs
from portallayout.continuation.inputs import SEEDS, digest, read, save
from portallayout.partition import ROOT, data, training, study


def check(condition, description):
    if not condition:
        raise ValueError(description)


def audit(root):
    m = read(root / "manifest.json")
    check(m == data.build_manifest(), "Changed manifest")
    summary = read(root / "report/summary.json")
    for filename, sha in summary["files"].items():
        check(digest(root / filename) == sha, "Changed results " + filename)
    paths = list((root / "report").glob("*.png"))
    check(len(paths) == 9, "Incomplete figures")
    for p in paths:
        with Image.open(p) as image:
            check(image.width >= 2000, "Low resolution")
            image.verify()
    counts = Counter()
    for p in (root / "models").glob("*/*/complete.json"):
        entry = training.selected(p.parent)
        if entry["overfit_only"]:
            continue
        counts["models"] += 1
        counts["epochs"] += entry["epochs"]
        counts["steps"] += entry["updates"]
    check(counts["models"] == 36, "Incomplete training")
    exceptions, decisions, rates = [], {}, {}
    for seed in SEEDS:
        main = training.path(root, "joint", seed)
        for arm in ("direct", "weak"):
            folder = training.path(root, arm, seed)
            row = read(folder / "contract.json")
            check(row["initial"] == training.selected(main)["sha256"], "Initial weights differ")
            check(training.selected(folder)["updates"] == 690, "Unmatched updates")
            check(row["weak"] == (m["target_train"] if arm == "weak" else []), "Unexpected weak labels")
            if arm == "weak":
                check(all(r["train"]["weak"] > 0 for r in read(folder / "history.json")),
                      "Missing weak loss")
        result = root / "results" / str(seed)
        frozen = read(result / "freeze.json")
        for mode in study.MODES:
            entries = read(result / (mode + ".json"))
            gate = entries["gate"]
            source = root / "gain" / str(seed) / mode
            check(gate == read(source / "gate.json") == frozen["gates"][mode], "Calibration mismatch")
            heldout = []
            for i in range(5):
                train = read(training.path(root, "joint", seed, i) / "contract.json")["train"]
                fold = read(source / ("fold%d.json" % i))
                check(not {u.split("/")[0] for u in train} & {u.split("/")[0] for u in fold},
                      "Household leakage")
                heldout.extend(fold)
            check(sorted(heldout) == sorted(m["source_train"]), "Missing held-out training room")
            rows = entries["rows"]
            check(set(rows) == set(m["test"]), "Missing test room")
            check({u for u, v in rows.items() if v["partitions"]} == set(m["source_test"]),
                  "Unlabelled partition scores")
            historical = read(inputs.ROOT / "frozen" / mode / ("frozen_%d.json" % seed))["rows"]
            for uid, row in rows.items():
                methods = row["methods"]
                check(("oracle_cut" in methods) == (uid in m["source_test"]), "Unexpected Oracle")
                baseline = methods["whole"]["iou"]
                diff = abs(baseline - historical[uid]["adaptive"]["iou2d"])
                counts["baseline_checks"] += 1
                if diff >= 1e-6:
                    previous = inputs.load(uid, mode)
                    with np.load(root / "cache" / mode / (uid + ".npz")) as obs:
                        equal = (all(np.array_equal(obs[k], previous[k], equal_nan=True)
                                     for k in inputs.old.OBSERVATIONS)
                                 and obs["view_ids"].tolist() == previous["view_ids"].tolist())
                    exceptions.append(dict(uid=uid, seed=seed, mode=mode, difference=diff,
                                           identical_observations=equal))
                for name in ("joint", "direct", "weak"):
                    item = methods[name + "_gate"]
                    check(item["iou"] == (methods[name]["iou"] if item["applied"] else baseline),
                          "Inconsistent gate output")
                    check(item["applied"] or item["reason"], "Missing fallback reason")
                    if gate["calibration"]["threshold"] is None:
                        check(not item["applied"], "Bypassed failed calibration")
                if mode == "all":
                    for group in ("source_test", "target_test", "complex_test"):
                        if uid not in m[group]:
                            continue
                        status = decisions.setdefault(group, Counter())
                        status[methods["weak_gate"]["reason"] or "applied"] += 1
                        if methods["weak"]["applied"]:
                            info = methods["weak"]["diagnostics"]
                            ratio = info["overlap"] / min(Polygon(p).area for p in info["polygons"])
                            rates.setdefault(group, []).append(ratio)
        floors = read(result / "floors.json")
        check(len(floors["rows"]) == 196 and floors["panoramas"] == 4774, "Changed floor coverage")
        for key in study.FLOOR_ARMS:
            check(sum(row[key]["rooms"] for row in floors["rows"].values()) == 1655,
                  "Floor denominator mismatch")
            counts["floor_present_" + str(seed) + "_" + key] = sum(
                row[key]["present"] for row in floors["rows"].values())
    result = dict(counts=counts, figures=len(paths), historical_deltas_ge_1e_6=exceptions,
                  weak_gate_all=decisions, pre_gate_overlap={
                      k: dict(n=len(v), median=float(np.median(v))) for k, v in rates.items()})
    save(root / "report/audit.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print(audit(parser.parse_args().root))
