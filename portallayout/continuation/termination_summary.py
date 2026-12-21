"""Household-paired evaluation of the frozen third endpoint experiment."""
from collections import Counter
import json

from portallayout.continuation import termination_study as study
from portallayout.continuation.reporting import paired, seed_means, summarize

RAYS = ("over", "short", "stop_over", "cross_short", "far_keep", "both_recovered")
METRICS = ("iou", "missed", "extra") + RAYS
MATCHED = ("matched", "matched_open", "matched_nogate", "matched_shift")
PAIRS = (("matched", "matched_open"), ("matched_nogate", "matched_open"),
         ("matched_shift", "matched_open"), ("fusion", "open"),
         ("nogate", "open"), ("shift", "open"))


def _group(rows):
    ids = sorted({r["uid"] for r in rows})
    replicas = {s: {r["uid"]: r for r in rows if r["seed"] == s} for s in study.SEEDS}
    if (len(rows) != 3 * len(ids) or
            any(sorted(v) != ids for v in replicas.values())):
        raise ValueError("Inconsistent seed coverage")
    for uid in ids:
        if len({tuple(v[uid]["view_ids"]) for v in replicas.values()}) != 1:
            raise ValueError("Inconsistent views")
    for row in rows:
        if len({row["arms"][name]["solves"] for name in MATCHED}) != 1:
            raise ValueError("Unmatched solve budget")
    result = dict(rooms=len(ids), houses=len({u.split("/")[0] for u in ids}),
                  cameras=sum(len(v["view_ids"]) for v in replicas[study.SEEDS[0]].values()),
                  rays=sum(len(v["view_ids"]) * 256 for v in rows),
                  proposed=sum(r["proposed_rays"] for r in rows))
    for stage, metrics in (("arms", METRICS), ("prefit", RAYS)):
        means, record = {}, {}
        for key in rows[0][stage]:
            runs = [{uid: item[stage][key] for uid, item in rs.items()} for rs in replicas.values()]
            means[key] = seed_means(runs, metrics)
            if stage == "arms":
                vals = [r[stage][key] for r in rows]
                record[key] = dict(
                    unchanged_inputs=sum(v.get("changed_rays", 0) == 0 for v in vals),
                    replaced=sum(v.get("changed_rays", 0) for v in vals),
                    logical_solves=sum(v["solves"] for v in vals),
                    failed=sum(v["iou"] is None for v in vals),
                    candidate_failures=sum(len(v.get("failures", [])) for v in vals),
                    choices=dict(Counter(v.get("selected", "direct") for v in vals)))
        effects = {}
        for a, b in PAIRS:
            if a not in means:
                continue
            effects[a + "_to_" + b] = {}
            for k in metrics:
                c = paired(means[a], means[b], ids, k,
                           repeats=5000 if k == "iou" or (a, b) in (PAIRS[0], PAIRS[3]) else 0)
                if k not in ("iou", "far_keep", "both_recovered") and c["n"]:
                    c["improved"], c["worsened"] = c["worsened"], c["improved"]
                effects[a + "_to_" + b][k] = c
        result[stage] = dict(mean=summarize(means, ids, metrics), paired=effects, audit=record)
    return result


def summary(root):
    rows = [json.loads(s) for s in (root / "rows.jsonl").read_text().splitlines()]
    groups = {g: [r for r in rows if r["group"] == g] for g in sorted({v["group"] for v in rows})}
    result = dict(sha256=study.digest(root / "rows.jsonl"), units="fractions")
    if "hidden_test" in groups:
        groups["complex_test"] = groups["hidden_test"] + groups["target_test"]
        groups["test"] = rows
        diffs = []
        for seed in study.SEEDS:
            old = study.read(study.ROOT / "results" / str(seed) / "all.json")["rows"]
            for row in rows:
                if row["seed"] != seed:
                    continue
                ref = old[row["uid"]]
                if row["view_ids"] != ref["predictions"]["weak"]["view_ids"]:
                    raise ValueError("Historical view mismatch")
                for arm, control in (("matched", "matched"), ("adaptive", "whole")):
                    a, b = row["arms"][arm]["iou"], ref["methods"][control]["iou"]
                    if a is not None and b is not None:
                        diffs.append(abs(a - b))
        result["historical_checks"] = dict(common=len(diffs), total=2 * len(rows),
                                            max_abs_iou_diff=max(diffs) if diffs else None)
    result["groups"] = {name: _group(group) for name, group in groups.items()}
    study.save(root / "summary.json", result)
    return result
