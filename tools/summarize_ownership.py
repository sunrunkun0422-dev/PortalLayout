"""Audit archived controls and report room-paired wall-point ownership effects."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from shapely import wkt
from shapely.geometry import Polygon

from portallayout.continuation.inputs import SEEDS, digest, read
from portallayout.partition import data

ROOT = Path("experiments/partition_transfer/runs/main")
DEV = Path("experiments/innovation_20261216/ownership")
RETRO = DEV.parent / "retrospective" / "ownership"


def verify(directory, rows):
    lock = read(directory / "contract.json")
    if any(digest(Path(p)) != h for p, h in lock["sha256"].items()):
        raise ValueError("Inputs changed after run")
    archive = {}
    for seed in SEEDS:
        if directory == RETRO:
            archive[seed] = read(ROOT / f"results/{seed}/all.json")["rows"]
        else:
            archive[seed] = {uid: rec for group in ("selection", "target_val")
                             for uid, rec in read(ROOT / f"validation/{seed}/{group}.json")["rows"].items()}
            archive[seed].update(read(ROOT / f"gain/{seed}/all/heldout.json"))
    identities = {(r["uid"], r["seed"]) for r in rows}
    manifest = read(ROOT / "manifest.json")
    expect = {u: g for g in lock["groups"] for u in manifest[g]}
    if identities != {(u, s) for u in expect for s in SEEDS} or len(rows) != len(identities):
        raise ValueError("Incomplete or duplicate room-seed rows")
    rooms = data.rooms(expect)
    view_ids = {}
    errors, replay = [], []
    for r in rows:
        uid = r["uid"]
        record = archive[r["seed"]][uid]
        if expect[uid] != r["group"] or r["view_ids"] != view_ids.setdefault(uid, r["view_ids"]):
            raise ValueError("Misaligned inputs")
        is_oracle = uid in lock["oracle"] if directory == RETRO else r["group"] != "target_val"
        if ("oracle_old" in r["arms"]) != is_oracle:
            raise ValueError("Incorrect Oracle scope")
        base = wkt.loads(r["arms"]["whole"]["wkt"])
        gt = rooms[uid]["room_polygon"]
        gt = Polygon(gt)
        for arm, item in r["arms"].items():
            g = wkt.loads(item["wkt"])
            errors.append(abs(item["iou"] - g.intersection(gt).area / g.union(gt).area))
            if not item["applied"] and (not item["reason"] or not g.equals(base)):
                raise ValueError("Unexplained or incorrect fallback")
            if r["group"] == "calibration":
                if arm == "whole":
                    replay.append(abs(item["iou"]-record["whole"]))
                if arm == "pred_old":
                    expected = record["split"] if record["split"] is not None else record["whole"]
                    replay.append(abs(item["iou"]-expected))
            else:
                key = {"whole": "whole", "matched": "matched", "pred_old": "joint", "oracle_old": "oracle_cut"}.get(arm)
                if key in record["methods"]:
                    replay.append(abs(item["iou"]-record["methods"][key]["iou"]))
    if max(errors) > 1e-8:
        raise ValueError("Geometry/score mismatch")
    return {"rooms": len(expect), "rows": len(rows), "geometry_checks": len(errors),
            "max_iou_error": max(errors), "historical_checks": len(replay),
            "max_reference_error": max(replay), "count_reference_error_gt_1e-6": sum(e > 1e-6 for e in replay),
            "rows_sha256": digest(directory / "rows.json")}


def paired(reference, proposed, uids):
    """Choose houses with replacement, and keep rooms equally weighted."""
    diff = np.asarray(proposed) - np.asarray(reference)
    if len(diff) != len(uids):
        raise ValueError("Coverage mismatch")
    houses, inverse = np.unique([u.split("/")[0] for u in uids], return_inverse=True)
    indices = np.random.default_rng(1).integers(len(houses), size=(5000, len(houses)))
    size = np.bincount(inverse)
    total = np.bincount(inverse, weights=diff)
    bounds = np.percentile(total[indices].sum(1) / size[indices].sum(1), [2.5, 97.5])
    return dict(delta_pp=100*diff.mean(), ci95_pp=(100*bounds).tolist(),
                improved=int((diff>1e-8).sum()), worse=int((diff < -1e-8).sum()),
                same=int((abs(diff)<=1e-8).sum()), most_improved=uids[np.argmax(diff)],
                largest_loss=uids[np.argmin(diff)])


def summarize(rows, uids, prefix):
    names = ["whole", "matched"] + [f"{prefix}_{k}" for k in ("old", "hard", "owned")]
    items = {(r["uid"], r["seed"]):r for r in rows}
    ordered = [items[(u, s)] for u in uids for s in SEEDS]
    sub = {k: [r["arms"][k] for r in ordered] for k in names}
    common = [idx for idx in range(len(ordered)) if all(sub[k][idx]["applied"] for k in names[2:])]
    means = {}
    values = {}
    for arm, rec in sub.items():
        means[arm] = np.array([x["iou"] for x in rec]).reshape(len(uids), len(SEEDS)).mean(axis=1)
        overlap = {}
        if arm in names[2:] and common:
            for field in ("overlap_m2", "overlap_fraction"):
                a = [rec[i][field] for i in common]
                overlap[field] = {"mean": float(np.mean(a)), "median": float(np.median(a))}
        values[arm] = dict(iou=means[arm].mean(), applied=sum(x["applied"] for x in rec),
                           reasons=dict(Counter(x["reason"] for x in rec if not x["applied"])),
                           solves=sum(x["extra_solves"] for x in rec),
                           overlap=overlap, mean_missed_m2=np.mean([x["missed_m2"] for x in rec]),
                           mean_extra_m2=np.mean([x["extra_m2"] for x in rec]),
                           disconnected=sum((x["diagnostics"].get("components") or 1)>1 for x in rec),
                           rays={k:sum(x["diagnostics"].get(k, 0) for x in rec)
                                 for k in ("unresolved","supported","downweighted","stopped")})
    return dict(rooms=len(uids), houses=len({u.split("/")[0] for u in uids}),
                exposures=sum(len(items[(u, 123)]["view_ids"]) for u in uids),
                events=len(ordered), common_fits=len(common), values=values,
                owned_vs={a: paired(means[a], means[names[-1]], uids) for a in names[:-1]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrospective", action="store_true")
    directory = RETRO if parser.parse_args().retrospective else DEV
    rows = read(directory / "rows.json")
    summary = {"audit": verify(directory, rows)}
    print("audit", summary["audit"])
    manifest = read(ROOT / "manifest.json")
    groups = (["complex_test", "simple_test", "target_test", "hidden_test", "source_test"]
              if directory == RETRO else ["selection", "calibration", "target_val"])
    for group in groups:
        for prefix in ["pred", "oracle"]:
            if prefix == "oracle" and group not in ("selection", "calibration", "source_test"):
                continue
            result = summarize(rows, manifest[group], prefix)
            summary[group+"_"+prefix] = result
            print(group, prefix, [round(100*x["iou"], 3) for x in result["values"].values()],
                  result["common_fits"], result["owned_vs"][prefix+"_old"])
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    with (directory / "observations.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        keys = ["iou","missed_m2","extra_m2","applied","reason","overlap_m2",
                "overlap_fraction","extra_solves","total_solves"]
        writer.writerow(["uid","group","seed","views","arm", *keys])
        for r in rows:
            for k, item in r["arms"].items():
                writer.writerow([r["uid"],r["group"],r["seed"]," ".join(r["view_ids"]),k,*[item[a] for a in keys]])


if __name__ == "__main__":
    main()
