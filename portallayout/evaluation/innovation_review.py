"""Export the audited room comparisons to portable CSV and a self-contained viewer."""
import csv
import json
from pathlib import Path

from shapely import wkt
from shapely.geometry import Polygon

from portallayout.evaluation import innovation_audit as audit
from portallayout.partition import data

OUT = Path(__file__).resolve().parents[2] / "deliverables/innovation_20261216"
CALLS = {"termination": "solves", "ownership": "total_solves", "unified": "calls"}


def rings(poly):
    """XY in metres, positive Y pointing up. Keep all holes and disconnected parts."""
    parts = poly.geoms if poly.geom_type == "MultiPolygon" else [poly]
    return [[[round(x, 4), round(y, 4)] for x, y in ring.coords[:-1]]
            for part in parts for ring in [part.exterior, *part.interiors]]


def describe(name, row, arm, key):
    if name == "termination":
        selected = arm.get("selected", "single")
        label = {"adaptive": "基础整房", "single": "单次拟合", "phase1": "偏移 1",
                 "phase3": "偏移 3"}.get(selected, selected)
        if key in ("matched", "fusion", "adaptive"):
            return label
        return label + " · 改动 " + str(arm.get("changed_rays", 0)) + " 列"
    if name == "ownership":
        if key == "whole":
            return "基础整房"
        return "局部并集" if arm["applied"] else "回退 · " + str(arm["reason"])
    label = arm["choice"]
    if label == "whole":
        label = "整房 · " + row["base_choice"]
    if label == "split":
        label = "分区并集"
    return label


def export_phase(root, writer):
    review = audit.load(root / "audit.json")
    ref = root / "reference.json"
    audit.require(audit.sha(ref) == review["reference_sha256"], "reference drift")
    roster = audit.load(ref)["inputs"]
    rooms = data.rooms(sorted(roster))
    result = {}
    for uid, meta in roster.items():
        poly = Polygon(rooms[uid]["room_polygon"])
        result[uid] = dict(g=meta["group"], ids=meta["view_ids"], c=meta["centers"],
                           truth=rings(poly), a={}, paths=[])
    for name, pairs in audit.PAIRS.items():
        rows, digest = audit.study_rows(root, name)
        audit.require(digest == review["checks"][name]["rows_sha256"], "raw output drift")
        indexed = {(r["uid"], r["seed"]): r for r in rows}
        for uid, room in result.items():
            truth = Polygon(rooms[uid]["room_polygon"])
            records = [indexed[uid, s] for s in audit.SEEDS]
            for k in records[0]["arms"]:
                if k in room["a"]:  # controls already verified identical across studies
                    continue
                room["a"][k] = []
                for r in records:
                    arm = r["arms"][k]
                    audit.require(arm["wkt"] is not None, "review requires complete predictions")
                    p = wkt.loads(arm["wkt"])
                    scores = audit.scores(p, truth)
                    path = rings(p)
                    if path not in room["paths"]:
                        room["paths"].append(path)
                    room["a"][k].append(dict(p=room["paths"].index(path), i=100*scores["iou"],
                                             m=round(scores["missed_m2"], 3),
                                             x=round(scores["excess_m2"], 3),
                                             n=arm[CALLS[name]], d=describe(name, r, arm, k)))
            if name == "ownership":
                room["a"]["joint_budget"] = [
                    room["a"][audit.budget_control(r["arms"])][i] for i, r in enumerate(records)]
            for left, right in pairs:
                if right not in room["a"]:
                    continue
                a, b = room["a"][left], room["a"][right]
                x, y = [sum(item["i"] for item in side)/len(side) for side in (a, b)]
                writer.writerow([room["g"], uid, len(room["ids"]), name, left, right,
                                 f"{x:.6f}", f"{y:.6f}", f"{y-x:.6f}",
                                 *[sum(v["n"] for v in side) for side in (a, b)],
                                 *[f"{j['i']-i['i']:.6f}" for i, j in zip(a, b)]])
    return result


def export():
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "逐房配对.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["原分组", "房间", "机位数", "方向", "对照", "干预", "对照IoU百分数",
                         "干预IoU百分数", "变化百分点", "对照三种子求解数", "干预三种子求解数",
                         *[f"种子{s}变化百分点" for s in audit.SEEDS]])
        rooms = export_phase(audit.RUN, writer)
        history = export_phase(audit.RUN / "retrospective", writer)
        audit.require(rooms.keys().isdisjoint(history), "repeated rooms")
        rooms.update(history)
    raw = json.dumps(rooms, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = audit.read(audit.RUN / "viewer.html.in")
    (OUT / "index.html").write_text(template.replace("__ROOM_DATA__", raw.replace("<", r"\u003c")),
                                    encoding="utf-8")
    print("Exported", len(rooms), "rooms to", OUT)
