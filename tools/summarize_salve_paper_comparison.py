"""Left-join SALVe paper comparison outputs to the frozen ZInD floor inventory."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np


FLOOR_METRICS = {
    "localization_pct": (60.70, 57.10, "%"),
    "rotation_deg": (3.73, .17, "deg"),
    "translation_m": (.80, .25, "m"),
    "gt_layout_iou": (.56, .53, "IoU"),
    "predicted_layout_iou": (.49, .45, "IoU"),
    "oracle_iou": (.94, .95, "IoU"),
    "oracle_repair_iou": (.94, .95, "IoU"),
}


def load(path):
    return json.loads(path.read_text())


def to_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def floor_results(root):
    test = root / "candidate_test"
    manifest = load(test / "manifest.json")
    hypotheses = {(r["house"], r["floor"]): r for r in load(test / "candidate_counts.json")}
    labels = {(r["house"], r["floor"]): r for r in load(test / "posthoc/floors.json")}
    single = defaultdict(list)
    with (root / "single_pano/per_pano.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            single[(r["house"], r["floor"])].append(r)
    floor_keys = {(r["house"], r["floor"]) for r in manifest}
    if len(floor_keys) != len(manifest) or any(set(d) != floor_keys for d in (single, hypotheses, labels)):
        raise ValueError("A stage has a missing, unexpected, or duplicate floor")
    weights = load(root / "assets/weight_sources.json")
    run_status = load(root / "original/run_status.json")
    attempts = {(r["house"], r["floor"]): r["status"] for r in run_status["floors"]}
    floors = []
    for item in manifest:
        house, floor = item["house"], item["floor"]
        key = (house, floor)
        filename = f"{house}_{floor}.json"
        candidate = hypotheses[key]
        metrics = labels[key]
        panos = single[key]
        if sorted(item["images"]) != sorted(s["image"] for s in panos):
            raise ValueError(f"Unexpected single-view denominator for {key}")
        oracle = load(root / "oracle/test/floors" / filename)
        recovery = load(root / "oracle/sensitivity/floors" / filename)
        path = root / "original/floors" / filename
        backend = load(path) if path.exists() else {}
        measured = any(backend.get(k) is not None for k in FLOOR_METRICS)
        if measured:
            if backend.get("depth_source") != "official_hohonet" or backend.get("verifier_md5") != weights["salve_verifier"]["published_md5"]:
                raise ValueError(f"Incorrect original-run provenance in {path}")
            with np.load(test / "candidates" / filename.replace(".json", ".npz")) as store:
                if str(store["signature"]) != backend.get("candidate_signature"):
                    raise ValueError(f"Outdated candidate archive for {path}")
            if backend.get("panorama_count") != len(panos) or backend.get("candidate_count") != candidate["candidates"]:
                raise ValueError(f"Original-run denominator mismatch in {path}")
        row = dict(house=house, floor=floor, expected_panoramas=len(panos),
                   meters_per_coordinate=item["meters_per_coordinate"], scale_source=item["scale_source"],
                   missing_rgb=len(item["missing_rgb"]), missing_mhnet=len(item["missing_mhnet"]),
                   missing_vp=len(item["missing_vp"]), candidate_status=candidate["status"],
                   candidate_problem=candidate.get("error"), candidates=candidate["candidates"],
                   gt_pose_agreement_candidates=metrics.get("pose_agreement"),
                   pairs_with_candidates=metrics.get("pairs_with_candidates"),
                   pairs_with_gt_pose_agreement=metrics.get("pairs_with_agreement"),
                   oracle_status=oracle["status"], oracle_fused_panoramas=oracle.get("predicted_panorama_count"),
                   oracle_iou=oracle.get("iou"), oracle_repair_iou=recovery.get("iou"),
                   original_status=backend.get("status", attempts.get(key, "not_run")),
                   original_scored=backend.get("scored_count"))
        for name in FLOOR_METRICS:
            if name not in row:
                row[name] = backend.get(name)
        layout = [s["layout"]["iou"] for s in panos if s["layout"]["status"] == "ok"]
        row.update(single_layout_valid=len(layout), single_layout_mean=mean(layout) if layout else None)
        for category in ("door", "window", "opening"):
            groups = [s["wdo"][category] for s in panos]
            valid = [v for v in groups if v["status"] in ("ok", "no_candidates")]
            row[category + "_valid_panos"] = len(valid)
            for field in ("tp", "gt", "pred"):
                row[category + "_" + field] = sum(s[field] for s in valid)
        floors.append(row)
    return floors


def comparison(root, floors):
    rows = []
    def append(metric, stat, ref, val, unit, n, total, protocol):
        rows.append(dict(metric=metric, statistic=stat, paper=ref, local=val, unit=unit,
                         local_minus_paper=val-ref if val is not None else None,
                         valid=n, expected=total, protocol=protocol))
    for metric, (paper_mean, paper_median, unit) in FLOOR_METRICS.items():
        values = [r[metric] for r in floors if r[metric] is not None]
        if metric == "oracle_iou":
            protocol = "observed native stitching with GT poses"
        elif metric == "oracle_repair_iou":
            protocol = "sensitivity only: invalid corner polygon repair with GT poses"
        else:
            protocol = "587 tours; original HoHoNet; threshold .93; largest CC; PGO + AA"
        for stat, calc, ref in [("mean", mean, paper_mean), ("median", median, paper_median)]:
            append(metric, stat, ref, calc(values) if values else None, unit, len(values), len(floors), protocol)
    single = load(root / "single_pano/summary.json")
    append("single_room_iou", "mean", .85, single["layout"]["mean_iou"], "IoU",
           single["layout"]["pano_scored"], single["pano_planned"], "published prediction + layout_raw")
    for cat, reference in single["paper"]["wdo_precision_recall_f1"].items():
        result = single["wdo"][cat]
        for k, ref in zip(("precision", "recall", "f1"), reference):
            append(cat, k, ref, result[k], "fraction", result["pano_scored"], single["pano_planned"],
                   "strict circular 1D IoU .70, pooled instances; valid/expected in panoramas")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", type=Path, default=Path("experiments/salve_paper_comparison_20261209"))
    args = p.parse_args()
    root = args.experiment
    floors = floor_results(root)
    rows = comparison(root, floors)
    to_csv(root / "floors.csv", floors)
    to_csv(root / "comparison.csv", rows)
    summary = dict(expected=dict(houses=len({r["house"] for r in floors}), floors=len(floors),
                                 panoramas=sum(r["expected_panoramas"] for r in floors)),
                   original_status=dict(Counter(r["original_status"] for r in floors)),
                   candidate_status=dict(Counter(r["candidate_status"] for r in floors)),
                   oracle_status=dict(Counter(r["oracle_status"] for r in floors)),
                   candidate_stage=load(root / "candidate_test/posthoc/summary.json"),
                   metrics=rows, manifest_sha256=hashlib.sha256((root / "candidate_test/manifest.json").read_bytes()).hexdigest())
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
