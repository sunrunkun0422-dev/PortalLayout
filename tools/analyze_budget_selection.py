"""Post-hoc selection diagnostics. Read only scored archives; no model fitting."""
import argparse
from collections import Counter
from statistics import mean

from portallayout.continuation.inputs import SEEDS, digest, read, save
from portallayout.evaluation.innovation_audit import compare, require
from tools.run_budget_selection import DEST, GROUPS


def summarize(sub, target):
    n = len(sub)
    by_room = sorted({r["uid"] for r in sub})
    require(len(by_room)*len(SEEDS) == n, "Incomplete paired groups")
    value = lambda r, method: r["arms"][method]["iou"]

    def effect(left, right, predicate):
        keep = [r for r in sub if predicate(r)]
        diff = [value(r, right)-value(r, left) for r in keep]
        return dict(n=len(diff), improved=sum(d > 1e-8 for d in diff),
                    worsened=sum(d < -1e-8 for d in diff),
                    mean_pp=100*mean(diff) if diff else None, contribution_pp=100*sum(diff)/n)

    steps = {}
    for a, b in (("unified", "reserve"), ("reserve", "route"), ("route", "route_connected"),
                 ("route_connected", "hybrid"), ("unified", "hybrid"), ("matched", "hybrid"),
                 ("hybrid", "hybrid_ranked")):
        def changed(r):
            return r["arms"][a]["choice"] != r["arms"][b]["choice"]
        steps[a+":"+b] = dict(
            changes=effect(a, b, changed),
            low_budget=effect(a, b, lambda r: r["costs"] == 3),
            high_budget=effect(a, b, lambda r: r["costs"] == 10),
            split=effect(a, b, lambda r: r["arms"][b]["choice"] == "split"),
            no_split=effect(a, b, lambda r: r["arms"][b]["choice"] != "split"),
            top_switches=Counter(r["arms"][a]["choice"]+" to "+r["arms"][b]["choice"]
                                 for r in sub if changed(r)).most_common(10))
    gap = {}
    for key in ("matched", "unified", "reserve", "route", "hybrid"):
        rows = [r["arms"][key] for r in sub]
        large = [r for r in rows if r["rank_loss"] >= .05]
        gap[key] = dict(large_mistakes=len(large), large_loss_pp=100*sum(r["rank_loss"] for r in large)/n,
                        above_one=sum(r["rank_loss"] >= .01 for r in rows),
                        oracle_pool_pp=100*mean(x["pool_loss"] for x in rows),
                        oracle_ranking_pp=100*mean(x["rank_loss"] for x in rows))
        for r in sub:
            arm = r["arms"][key]
            require(abs(arm["iou"]+arm["pool_loss"]+arm["rank_loss"] - r["common_upper"]) < 1e-9,
                    "Inconsistent oracle gap")
            require(arm["calls"] == r["costs"], "Budget")
    effects = {}
    for a, b in (("unified","hybrid"), ("matched", "hybrid"), ("hybrid","hybrid_ranked"),
                 ("matched_ranked","hybrid_ranked")):
        effects[a+":"+b] = compare(*[{(r["uid"],r["seed"]):value(r, k) for r in sub}
                                     for k in (a,b)], by_room)
    loo = {}
    for a in ("unified", "matched"):
        changes = {u: 100*mean(value(r, "hybrid")-value(r, a) for r in sub if r["uid"] == u)
                   for u in by_room}
        homes = {u.split("/")[0] for u in by_room}
        remaining = {h: mean(d for u,d in changes.items() if not u.startswith(h+"/")) for h in homes}
        loo[a] = dict(low=min(remaining.values()), high=max(remaining.values()),
                      min_without=min(remaining, key=remaining.get), max_without=max(remaining,key=remaining.get),
                      best=max(changes,key=changes.get), worst=min(changes,key=changes.get))
    return dict(steps=steps, lost=gap, effects=effects, leave_one_home_out=loo, subset=target,
                records=n, rejected=Counter(r["split_reason"] for r in sub if r["split_reason"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=GROUPS)
    phase = parser.parse_args().phase
    path, extra = DEST / phase, DEST / "ranker" / phase
    require(digest(path / "scored.json") == read(path / "summary.json")["scores"], "Stale WKT scores")
    require(digest(extra / "rows.json") == read(extra / "summary.json")["rows"], "Stale ranker")
    indexed = {(r["uid"], r["seed"]):r for r in read(extra / "rows.json")}
    rows = read(path / "scored.json")
    for r in rows:
        rank = indexed[r["uid"], r["seed"]]["arms"]
        for arm in ("matched", "hybrid"):
            pair = arm+"_ranked"
            require(rank[pair]["eligible"] == rank[arm]["eligible"] and
                    rank[pair]["calls"] == r["arms"][arm]["calls"] and
                    abs(rank[arm]["iou"]-r["arms"][arm]["iou"]) < 1e-9, "Ranker control drift")
            r["arms"][pair] = rank[pair]
    out = {"all":summarize(rows, "all")}
    if phase == "history":
        out["complex"] = summarize([r for r in rows if r["group"] != "simple_test"], "complex")
    save(path / "diagnostics.json", out)
    print("Verified", phase, len(rows), "cases")


if __name__ == "__main__":
    main()
