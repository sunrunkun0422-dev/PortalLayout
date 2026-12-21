"""Paired source development and retrospective benchmark diagnostics."""
from collections import defaultdict
import csv
from statistics import mean, median

from portallayout.evaluation.benchmark_statistics import interval, TIE


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def contrast(name, pairs, total):
    if not pairs:
        return dict(name=name, total=total, valid=0, homes=0, left=None, right=None, delta=None,
                    median=None, low=None, high=None, wins=0, ties=0, losses=0)
    delta = [(u, a-b) for u, a, b in pairs]
    low, high = interval(delta)
    return dict(name=name, total=total, valid=len(delta),
                homes=len({u.split("/")[0] for u, _ in delta}),
                left=mean(a for _, a, _ in pairs), right=mean(b for _, _, b in pairs),
                delta=mean(x for _, x in delta), median=median(x for _, x in delta),
                low=low, high=high, wins=sum(x > TIE for _, x in delta),
                ties=sum(abs(x) <= TIE for _, x in delta), losses=sum(x < -TIE for _, x in delta))


def fit_effects(rows):
    contrasts = ["B:T1", "C:B", "corrected:B", "raw_plain:B", "raw_plain:C",
                 "raw_masked:raw_plain", "revised_plain:raw_plain", "revised_masked:revised_plain",
                 "revised_masked:raw_masked", "revised_masked:raw_plain", "revised_masked:B",
                 "revised_masked:C"]
    for n in ("2", "4"):
        rooms = defaultdict(dict)
        for r in rows:
            if r["views"] == n:
                rooms[r["uid"]][r["seed"]] = r
        for c in contrasts:
            left, right = c.split(":")
            pairs = []
            for uid, by_seed in rooms.items():
                block = list(by_seed.values())
                if set(by_seed) == {"123", "3407", "2026"} and all(r[left] and r[right] for r in block):
                    pairs.append((uid, mean(float(r[left]) for r in block), mean(float(r[right]) for r in block)))
            yield contrast(n+"/"+c, pairs, len(rooms))


def sweep_effects(rows, arms):
    for n, group in sorted({(r["views"], r["group"]) for r in rows}):
        block = [r for r in rows if r["views"] == n and r["group"] == group]
        for a, b in arms:
            pairs = [(r["uid"], int(r[a])/int(r["n"]), int(r[b])/int(r["n"]))
                     for r in block if int(r["n"])]
            yield dict(contrast(n+"/"+group+"/"+a+":"+b, pairs, len(block)),
                       rays=sum(int(r["n"]) for r in block), hits_left=sum(int(r[a]) for r in block),
                       hits_right=sum(int(r[b]) for r in block))


def interaction(rows):
    """Full-minus-two difference in the within-room effect of the frozen backend."""
    rooms = defaultdict(dict)
    for r in rows:
        if (r["dataset"] == "zind" and int(r["available"]) >= 2 and int(r["draw"]) <= 1
                and r["arm"] in ("B1", "B2", "C1", "C2")):
            rooms[r["group"]+"/"+r["room"]][r["arm"]] = r
    groups = defaultdict(list)
    for uid, block in rooms.items():
        row = next(iter(block.values()))
        count = int(row["available"])
        for g in ("multi", str(count) if count < 4 else "4+", row["shape"]):
            groups[g].append((uid, block))
    for g, subset in sorted(groups.items()):
        pairs = defaultdict(list)
        for uid, block in subset:
            if len(block) != 4 or any(not r["iou2d"] for r in block.values()):
                continue
            b1, c1, b2, c2 = (float(block[k]["iou2d"]) for k in ("B1", "C1", "B2", "C2"))
            pairs["full"].append((uid, c2, b2))
            pairs["two"].append((uid, c1, b1))
            pairs["interaction"].append((uid, c2-b2, c1-b1))
        for key, values in pairs.items():
            yield contrast(g+"/"+key, values, len(subset))


def stanford_errors(rows):
    rooms = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["dataset"] != "stanford" or not r["room"] or not r["iou2d"]:
            continue
        extra = float(r["excess_m2"])
        union = float(r["area_m2"]) + extra
        rooms[r["room"]][r["arm"]].append((float(r["iou2d"]), float(r["missing_m2"])/union, extra/union))
    for a, b in (("C1", "A1"), ("C2", "A3")):
        for label, keys in (("all", list(rooms)), ("office", [u for u in rooms if ":office_" in u])):
            valid = [u for u in keys if len(rooms[u][a]) == 3 and len(rooms[u][b]) == 1]
            for k in (a, b):
                iou, miss, excess = [mean(mean(x[j] for x in rooms[u][k]) for u in valid)
                                     for j in range(3)]
                yield dict(group=label, arm=k, total=len(keys), valid=len(valid), iou=iou,
                           missing=miss, excess=excess)
