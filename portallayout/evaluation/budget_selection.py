"""Scoring only, after all candidate choices in a phase have been saved."""
from collections import Counter

import numpy as np
from shapely import wkt
from shapely.geometry import Polygon

from portallayout.evaluation.innovation_audit import compare, keyed, require, scores
from portallayout.partition.budget_selection import ARMS

PAIRS = (
    ("matched", "hybrid"), ("unified", "hybrid"), ("matched_passage", "hybrid"),
    ("matched", "unified"), ("matched", "matched_passage"),
    ("unified", "connected"), ("unified", "passage"), ("unified", "rescored"),
    ("unified", "reserve"), ("reserve", "route"), ("route", "route_connected"),
    ("route_connected", "hybrid"), ("reserve_rescored", "hybrid"),
    ("reserve", "reserve_connected"), ("reserve_connected", "reserve_rescored"),
    ("matched", "reserve_connected"), ("matched", "reserve_rescored"),
    ("unified", "reserve_connected"),
)


def score_row(row, truth, prior=None):
    """Score every feasible polygon for retrospective oracle decomposition."""
    values = {}
    for name, p in row["pool"].items():
        if p["wkt"] is not None and p["cost"] is not None:
            values[name] = scores(wkt.loads(p["wkt"]), truth)
    best = max((p["iou"] for p in values.values()), default=None)
    output = {}
    for name, arm in row["arms"].items():
        winner = arm["choice"]
        require(arm["calls"] == row["budget"] == row["direct_calls"], "Unequal calls")
        require(len(set(arm["eligible"])) == len(arm["eligible"]), "Duplicate candidates")
        require(arm["calls"] == arm["local_calls"] + len(set(arm["eligible"])-{"split"}),
                "Incorrect per-method accounting")
        if winner is None:
            output[name] = dict(choice=None, iou=None, calls=arm["calls"])
            continue
        require(winner in arm["eligible"] and winner in values, "Bad candidate")
        if prior is not None and name in ("unified", "matched"):
            original = prior["arms"][name]
            require(original["wkt"] == row["pool"][winner]["wkt"]
                    and original["calls"] == arm["calls"], "Frozen outcome changed")
        # The pool bound includes disconnected proposals even if the arm vetoed
        # them, so that the price of such a veto counts toward selection loss.
        local_best = max(values[k]["iou"] for k in arm["eligible"] if k in values)
        output[name] = dict(values[winner], choice=winner, calls=arm["calls"],
                            local_calls=arm["local_calls"], upper=local_best,
                            pool_loss=best - local_best, rank_loss=local_best - values[winner]["iou"])
    return dict(uid=row["uid"], seed=row["seed"], group=row["group"], views=len(row["view_ids"]),
                costs=row["budget"], crossing=row["crossing"], split_reason=row["split_reason"],
                arms=output, common_upper=best, candidate_ious={k: a["iou"] for k,a in values.items()},
                physical_calls=row["physical_calls"], direct_seconds=row["direct_seconds"])


def group_stats(index, ids, seeds):
    sub = {(u, s): index[u, s] for u in ids for s in seeds}
    complete = {k for k, v in sub.items() if all(m["iou"] is not None for m in v["arms"].values())}
    arms, effects = {}, {}
    by_arm = {k: {p: r["arms"][k]["iou"] for p, r in sub.items()} for k in ARMS}
    for k in ARMS:
        rows = [v["arms"][k] for v in sub.values()]
        valid = [r for r in rows if r["iou"] is not None]
        # Means are on rooms complete for this arm across all seeds.
        full = [sub[u, s]["arms"][k] for u in ids
                if all(by_arm[k][u, t] is not None for t in seeds) for s in seeds]
        metrics = {m: float(np.mean([r[m] for r in full])) if full else None
                   for m in ("iou", "missed_m2", "excess_m2", "upper", "pool_loss", "rank_loss")}
        arms[k] = dict(metrics, valid_rooms=len(full)//len(seeds), missing=len(rows)-len(valid),
                       calls=sum(v["calls"] for v in rows),
                       local_calls=sum(v["local_calls"] for v in valid),
                       split=sum(v["choice"] == "split" for v in valid),
                       disconnected=sum(v["components"] > 1 for v in valid),
                       choices=dict(Counter(v["choice"] for v in valid)))
    for left, right in PAIRS:
        metric = compare(by_arm[left], by_arm[right], ids)
        metric["per_seed_pp"] = {str(s): 100*float(np.mean([by_arm[right][u,s]-by_arm[left][u,s]
                                  for u in ids if (u,s) in complete])) for s in seeds
                                 if any((u,s) in complete for u in ids)}
        effects[left + ":" + right] = metric
    return dict(rooms=len(ids), homes=len({u.split("/")[0] for u in ids}),
                views=sum(sub[u, seeds[0]]["views"] for u in ids), n=len(sub),
                paired_decisions=len(complete), arms=arms, effects=effects,
                supported=sum(min(r["crossing"]) > 0 for r in sub.values()),
                base8=sum(r["costs"] == 10 for r in sub.values()),
                common_upper=float(np.mean([sub[p]["common_upper"] for p in complete])) if complete else None,
                shared_calls=sum(r["physical_calls"] for r in sub.values()),
                primary_seconds=sum(r["direct_seconds"] for r in sub.values()))


def summarize(rows, groups, seeds, labels, previous):
    ids = [u for subset in groups.values() for u in subset]
    expected = {(u, s) for u in ids for s in seeds}
    indexed = keyed(rows, expected)
    truth = {uid: Polygon(labels[uid]["room_polygon"]) for uid in ids}
    old = keyed(previous, expected) if previous else {}
    output = {}
    for g, uids in groups.items():
        for u in uids:
            for s in seeds:
                row = indexed[u,s]
                require(row["group"] == g and set(row["arms"]) == set(ARMS), "Wrong group or arms")
                output[u,s] = score_row(row, truth[u], old.get((u,s)))
    sets = dict(groups, all=ids)
    if "hidden_test" in groups:
        sets["complex"] = groups["hidden_test"] + groups["target_test"]
    stats = {name: group_stats(output, uids, seeds) for name, uids in sets.items()}
    return list(output.values()), dict(groups=stats, prior_comparisons=2*len(old))
