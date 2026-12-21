"""Make a local-only comparison of the locked candidate pools and scores."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from shapely import wkt
from shapely.geometry import Polygon

from portallayout.continuation.inputs import SEEDS, digest, read
from portallayout.evaluation.innovation_audit import require, scores
from portallayout.evaluation.innovation_review import rings
from portallayout.partition import ROOT, data
from portallayout.partition.budget_selection import ARMS
from tools.run_budget_selection import GROUPS, DEST, PRIOR, PROJECT

OUT = PROJECT / "deliverables/unified_selection_20261216"
VIEWABLE = ("matched", "matched_passage", "unified", "connected", "passage", "rescored",
            "reserve", "reserve_connected", "reserve_rescored", "route", "route_connected", "hybrid")


def export_one(row, scored, pred, truth, ranked):
    geometries, pool = [], {}
    for key, value in row["pool"].items():
        if value["cost"] is None:
            continue
        poly = wkt.loads(value["wkt"])
        metric = scores(poly, truth)
        require(abs(metric["iou"]-scored["candidate_ious"][key]) < 1e-10, "stale IoU")
        path = rings(poly)
        if path not in geometries:
            geometries.append(path)
        pool[key] = [geometries.index(path), round(metric["iou"]*100, 7),
                     round(metric["missed_m2"], 3), round(metric["excess_m2"], 3),
                     metric["components"], round(value["cost"], 7), round(value["passage"], 7)]
    arms = {}
    for k in VIEWABLE:
        arm = row["arms"][k]
        require(arm["choice"] == scored["arms"][k]["choice"] and arm["choice"] in pool,
                "Missing or inconsistent review geometry")
        eligible = [t for t in arm["eligible"] if t in pool]
        best = max(eligible, key=scored["candidate_ious"].get)
        arms[k] = [arm["choice"], arm["local_calls"], eligible, best]
    learned = {}
    for parent in ("matched", "hybrid"):
        k = parent + "_ranked"
        result = ranked[k]
        require(result["eligible"] == row["arms"][parent]["eligible"]
                and result["calls"] == row["budget"], "Ranker candidate drift")
        require(result["choice"] in pool and
                abs(pool[result["choice"]][1]/100-result["iou"]) < 1e-9, "Ranker IoU drift")
        arms[k] = [result["choice"], *arms[parent][1:]]
        learned[k] = {t: round(v, 8) for t, v in result["scores"].items()}
    return dict(shapes=geometries, candidates=pool, arms=arms, n=row["direct_calls"], learned=learned,
                counts=row["crossing"], edge=np.round(pred["endpoints"], 4).tolist(),
                labels=pred["membership"], reason=row["split_reason"])


def phase_report(phase, writer):
    src = DEST / phase
    spec = read(src / "contract.json")
    summary = read(src / "summary.json")
    require(summary["scores"] == digest(src / "scored.json"), "stale paired file")
    scores_by_key = {(r["uid"], r["seed"]): r for r in read(src / "scored.json")}
    learned = DEST / "ranker" / phase
    rank_summary = read(learned / "summary.json")
    require(rank_summary["rows"] == digest(learned / "rows.json"), "Ranked predictions changed")
    ranks = {(r["uid"], r["seed"]): r["arms"] for r in read(learned / "rows.json")}
    if phase == "additional":
        prior, cache = DEST / "extension", DEST / "extension/cache/all"
    else:
        prior = (PRIOR if phase == "dev" else PRIOR / "retrospective") / "unified"
        cache = ROOT / "cache/all"
    result = {}
    labels = data.rooms(sorted(spec["views"]))
    truth = {uid: Polygon(r["room_polygon"]) for uid, r in labels.items()}
    for uid, ids in spec["views"].items():
        with np.load(cache / (uid + ".npz"), allow_pickle=False) as z:
            require(ids == z["view_ids"].tolist(), "Camera order")
            centers = z["centers"].tolist()
        result[uid] = dict(centers=centers, ids=ids, truth=rings(truth[uid]), seeds=[])
    for seed in SEEDS:
        name = f"predicted_{seed}.json"
        require(summary["outputs"][name] == digest(src / name), "stale geometry")
        require(spec["files"][str((prior / name).relative_to(PROJECT))] == digest(prior / name),
                "stale partition")
        predictions = read(prior / name)["predictions"]
        for row in read(src / name)["rows"]:
            uid = row["uid"]
            room = result[uid]
            room["g"] = row["group"]
            record = scores_by_key[uid, seed]
            item = export_one(row, record, predictions[uid], truth[uid], ranks[uid, seed])
            room["seeds"].append(item)
            for method in list(ARMS) + ["matched_ranked", "hybrid_ranked"]:
                base = record["arms"][method.split("_ranked")[0]]
                a = ranks[uid, seed][method] if method.endswith("_ranked") else base
                writer.writerow([phase, row["group"], uid, seed, record["views"], method,
                                 a["choice"], a["calls"], a["local_calls"], *row["crossing"],
                                 a["components"], a["missed_m2"], a["excess_m2"], a["iou"]*100,
                                 base["upper"]*100, base["pool_loss"]*100, (base["upper"]-a["iou"])*100])
    for group, record in summary["groups"].items():
        subset = [r for r in result.values() if group == "all" or r["g"] == group or
                  (group == "complex" and r["g"] in ("hidden_test", "target_test"))]
        require(len(subset) == record["rooms"], "Wrong visualized group")
        for k in VIEWABLE + ("matched_ranked", "hybrid_ranked"):
            ref = rank_summary["groups"][group] if k.endswith("_ranked") else record
            v = np.mean([s["candidates"][s["arms"][k][0]][1] for r in subset for s in r["seeds"]])
            require(abs(v/100-ref["arms"][k]["iou"]) < 1e-9, "Mean mismatch")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="write development-only preview to /tmp")
    args = parser.parse_args()
    dst = Path("/tmp/portal_selection_preview") if args.preview else OUT
    dst.mkdir(exist_ok=True, parents=True)
    rooms = {}
    with (dst / "逐房候选.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["阶段", "原分组", "房间", "种子", "机位", "实验", "入选", "求解数",
                         "局部求解数", "第一区穿越列", "第二区穿越列", "部件", "漏估平方米",
                         "多估平方米", "IoU百分数", "本池真值上界百分数", "候选遗漏百分点", "选择损失百分点"])
        for phase in (["dev"] if args.preview else GROUPS):
            result = phase_report(phase, writer)
            require(rooms.keys().isdisjoint(result), "Repeated room")
            rooms.update(result)
    blob = json.dumps(rooms, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    page = (DEST / "viewer.html.in").read_text()
    (dst / "index.html").write_text(page.replace("__ROOM_DATA__", blob.replace("<", r"\u003c")))
    print("Exported", len(rooms), "rooms")


if __name__ == "__main__":
    main()
