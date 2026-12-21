"""Post-hoc scoring with paired room measures and per-household confidence intervals."""
import argparse
from collections import Counter
from pathlib import Path

from shapely import wkt
from shapely.geometry import Polygon

from portallayout.continuation.inputs import SEEDS, digest, read, save
from portallayout.continuation.reporting import paired, seed_means, summarize
from portallayout.partition import ROOT, data
from portallayout.partition.unified import ARMS


METRICS = ("iou", "missed", "extra")
CONTRASTS = [("matched", "unified"), ("whole", "matched"), ("whole", "unified"),
             ("whole", "gate"), ("gate", "unified_no_fill"), ("unified_no_fill", "unified"),
             ("gate", "unified"), ("matched4", "unified4"), ("matched", "unified4")]


def audit(row):
    methods = row["arms"]
    if set(methods) != set(ARMS):
        raise ValueError("Incomplete arm")
    if row["failure"]:
        if any(m["wkt"] is not None for m in methods.values()):
            raise ValueError("Undeclared fallback")
        return
    base = methods["whole"]["calls"]
    local = row["local_calls"]
    if (base not in (1, 8) or not 0 <= local <= 2 or row["calls"] != base + 4 + local or
            methods["gate"]["eligible"] != methods["unified_no_fill"]["eligible"]):
        raise ValueError("Base, local, or shared-pool budget mismatch")
    counts = {"matched": 2, "unified": 2, "matched4": 4, "unified4": 4,
              "gate": local, "unified_no_fill": local, "whole": 0}
    for method, arm in methods.items():
        if arm["calls"] != base + counts[method] or arm["choice"] not in arm["eligible"]:
            raise ValueError("Per-arm budget mismatch")
        if arm["choice"] == "split" and local != 2:
            raise ValueError("Unbudgeted union")


def score(row, gt):
    audit(row)
    for arm in row["arms"].values():
        if arm["wkt"] is None:
            arm.update(iou=None, missed=None, extra=None, components=None)
            continue
        poly = wkt.loads(arm["wkt"])
        if not poly.is_valid or poly.is_empty:
            raise ValueError("Bad polygon")
        intersection = poly.intersection(gt).area
        arm.update(iou=intersection / poly.union(gt).area, missed=gt.area - intersection,
                   extra=poly.area - intersection, components=len(getattr(poly, "geoms", [poly])))


def aggregate(rows, ids):
    uidset = set(ids)
    members = [r for r in rows if r["uid"] in uidset]
    seeds = [{r["uid"]: r for r in members if r["seed"] == seed} for seed in SEEDS]
    if (len(members) != len(ids) * len(SEEDS) or any(set(s) != uidset for s in seeds)
            or any(len({tuple(s[uid]["view_ids"]) for s in seeds}) != 1 for uid in ids)):
        raise ValueError("Unexpected coverage or inconsistent cameras")
    means = {key: seed_means([{u: rec["arms"][key] for u, rec in seed.items()}
                               for seed in seeds], METRICS) for key in ARMS}
    result = summarize(means, ids, METRICS)
    for key in ARMS:
        arms = [r["arms"][key] for r in members]
        result[key].update(calls=sum(a["calls"] for a in arms),
                           missing=sum(a["wkt"] is None for a in arms),
                           disconnected=sum((a["components"] or 0) > 1 for a in arms),
                           choices=dict(Counter(a["choice"] or "failed" for a in arms)))
    effects = {left + "_to_" + right: paired(means[left], means[right], ids, "iou")
               for left, right in CONTRASTS}
    return dict(rooms=len(ids), homes=len({i.split("/")[0] for i in ids}),
                views=sum(len(s["view_ids"]) for s in seeds[0].values()),
                measurements=len(members), summary=result, paired=effects,
                physical_calls=sum(r["calls"] for r in members),
                local_reasons=dict(Counter(r.get("local_reason") or r.get("failure") or "ok"
                                           for r in members)),
                local_unscored=sum(bool(r.get("local_unscored")) for r in members))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    contract = read(folder / "contract.json")
    for block in ("files", "development"):
        for path, sha in contract.get(block, {}).items():
            if digest(ROOT.parents[3] / path) != sha:
                raise ValueError("Contract changed " + path)
    groups = contract["groups"]
    ids = [u for g in groups.values() for u in g]
    rows = []
    hashes = {}
    for seed in SEEDS:
        p = folder / f"predicted_{seed}.json"
        hashes[p.name] = digest(p)
        batch = read(p)["rows"]
        if any(r["seed"] != seed or r["uid"] not in groups[r["group"]] for r in batch):
            raise ValueError("Misidentified rows")
        rows.extend(batch)
    rooms = data.rooms(ids)
    for row in rows:
        score(row, Polygon(rooms[row["uid"]]["room_polygon"]))
    extra = {}
    if "hidden_test" in groups:
        groups["complex_test"] = groups["hidden_test"] + groups["target_test"]
        parity = {}
        for seed in SEEDS:
            prior = read(ROOT / f"results/{seed}/all.json")["rows"]
            for key, ref in (("whole", "whole"), ("matched", "matched"), ("gate", "weak_gate")):
                errors = [abs(r["arms"][key]["iou"] - prior[r["uid"]]["methods"][ref]["iou"])
                          for r in rows if r["seed"] == seed and r["arms"][key]["iou"] is not None]
                parity[f"{seed}_{key}"] = dict(n=len(errors), max_error=max(errors, default=None))
        extra["parity"] = parity
    groups["all"] = ids
    summaries = {key: aggregate(rows, uids) for key, uids in groups.items()}
    save(folder / "rows.json", rows)
    save(folder / "summary.json", dict(groups=summaries, predictions=hashes,
                                      score_sha256=digest(Path(__file__)), **extra))
    for key, group in summaries.items():
        print(key, group["paired"]["matched_to_unified"])
    print(extra)


if __name__ == "__main__":
    main()
