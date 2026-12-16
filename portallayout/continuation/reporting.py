"""Seed-complete paired comparisons for known-pose layout experiments."""

from collections import Counter
from statistics import mean

import numpy as np

from experiments.polylayout_four_view.evaluation import _paired
from portallayout.continuation.reprojection import score_outlines
from portallayout.continuation.inputs import ROOT, SEEDS, groups, old, read, digest

BACKBONE = "跨视图深度融合"
LEARNED = BACKBONE + "＋候选可靠性监督＋分界语义监督"
NAMES = dict(
    backbone=BACKBONE,
    interface=BACKBONE + "＋分界语义监督",
    reliable=BACKBONE + "＋候选可靠性监督",
    combined=LEARNED,
    shifted=BACKBONE + "＋候选可靠性监督＋错位分界监督",
)
SUFFIX = dict(
    base="",
    rectangle="＋矩形复核",
    discount="＋跨视图核验降权",
    fixed="＋跨视图核验修正＋固定拓扑",
    rebuilt="＋跨视图核验修正＋重新初始化",
    adaptive="＋跨视图核验＋自适应拓扑",
)
CONTROLS = dict(original="原版 PolyLayout", extended="延伸深度拟合", rule="远端规则拟合")
MODES = dict(
    separate="逐房独立",
    overlap="逐房独立＋重叠抑制",
    walls="逐房独立＋共墙约束",
    joint="逐房独立＋重叠抑制＋共墙约束",
)
STRATA = dict(
    test="全部",
    target_test="无开口记录复杂房",
    hidden_test="隐藏开口记录复杂房",
    simple_test="普通房",
    complex="全部复杂房",
)
ROOM = (
    "iou2d",
    "external",
    "weak_wall_recall",
    "missing_area_ratio",
    "boundary_f1",
    "worst_region_coverage",
    "false_extension",
    "retention",
    "extreme",
)
FLOOR = ("floor_iou", "room_iou", "overlap", "missed", "excess")
LOW = {
    "external",
    "missing_area_ratio",
    "false_extension",
    "extreme",
    "overlap",
    "missed",
    "excess",
    "fitted_false_extension",
    "fitted_extreme",
}
RAYS = ("false_extension", "retention", "extreme")


ROOM += tuple("fitted_" + k for k in RAYS)


def seed_means(runs, keys):
    """Missing measurements stay absent, including when any seed is missing."""
    uids = set(runs[0])
    if any(set(r) != uids for r in runs):
        raise ValueError("Unequal evaluation populations")
    merged = {}
    for u in sorted(uids):
        scores = {}
        for key in keys:
            values = [r[u].get(key) for r in runs]
            scores[key] = (
                mean(values) if all(v is not None and np.isfinite(v) for v in values) else None
            )
        merged[u] = scores
    return merged


def paired(ref, candidate, ids, key, repeats=5000):
    common = [u for u in ids if ref[u][key] is not None and candidate[u][key] is not None]
    delta = [(u.split("/")[0], candidate[u][key] - ref[u][key]) for u in common]
    stats = _paired(delta, seed=1, repeats=repeats)
    if key in LOW and common:
        stats["improved"], stats["worsened"] = stats["worsened"], stats["improved"]
    base = mean(ref[u][key] for u in common) if common else None
    result = mean(candidate[u][key] for u in common) if common else None
    return dict(
        stats,
        total=len(ids),
        reference=base,
        estimate=result,
        relative=(result - base) / base if base else None,
    )


def summarize(vals, ids, keys):
    stats = {}
    for method, rows in vals.items():
        stats[method] = {}
        for k in keys:
            valid = [rows[u][k] for u in ids if rows[u][k] is not None]
            stats[method][k] = dict(n=len(valid), mean=mean(valid) if valid else None)
    return stats


def read_rooms(stage, protocol):
    g = groups()
    folder = ROOT / stage / protocol
    ids = read(ROOT / "frozen" / protocol / "controls.json")["contract"]["ids"]
    if set(ids) != set(g["test"]) or any(len(x) != len(set(x)) for x in ids.values()):
        raise ValueError("Duplicate cameras or unexpected population")
    sources = {}

    def checked(path, sha=None):
        obj = read(path)
        if obj["contract"]["ids"] != ids or set(obj["rows"]) != set(ids):
            raise ValueError("Changed camera IDs or rooms")
        if sha and obj["contract"]["model"] != sha:
            raise ValueError("Wrong weights")
        sources[path.name] = digest(path)
        return obj["rows"]

    vals, names, audits, counts = {}, {}, {}, {}
    if stage == "frozen":
        if protocol == "four":
            file = old.ROOT / "scores/B0.json"
            original = {r["uid"]: r for r in read(file)["rows"] if r["uid"] in ids}
            if {u: r["view_ids"] for u, r in original.items()} != ids:
                raise ValueError("Original PolyLayout used different views")
            sources["original"] = digest(file)
            vals["original"] = seed_means([original], ROOM)
            names["original"] = CONTROLS["original"]
        controls = checked(folder / "controls.json")
        for method in ("extended", "rule"):
            vals[method] = seed_means([{u: r[method] for u, r in controls.items()}], ROOM)
            names[method] = CONTROLS[method]
        arms = ["frozen"] + (["nearest"] if protocol == "all" else [])
    else:
        arms = list(NAMES)
        freeze = read(ROOT / "freeze.json")
    for arm in arms:
        runs = []
        for s in SEEDS:
            sha = (
                freeze[f"{arm}_{s}"]["sha256"]
                if stage == "learned"
                else digest(old.ROOT / f"models/T2_{s}/best.pt")
            )
            runs.append(checked(folder / f"{arm}_{s}.json", sha))
        first = next(iter(runs[0].values()))
        if "audit" in first:
            logs = [row["audit"] for run in runs for row in run.values()]
            audits[arm] = dict(
                room_seeds=len(logs),
                triggered=sum(r["changed"] > 0 for r in logs),
                choices=dict(Counter(r["choice"] for r in logs)),
                columns=sum(r["changed"] for r in logs),
            )
            for run in runs:
                for row in run.values():
                    for k in RAYS:
                        if row["fixed"][k + "_counts"] != row["rebuilt"][k + "_counts"]:
                            raise ValueError("Different corrected ray metrics")
        outlines = score_outlines(protocol, runs)
        for variant in SUFFIX:
            if variant not in first or (arm == "nearest" and variant != "adaptive"):
                continue
            name = arm if variant == "base" else arm + "_" + variant
            names[name] = (
                NAMES.get(arm, BACKBONE) + SUFFIX[variant]
                if arm != "nearest"
                else BACKBONE + "＋近邻核验＋自适应拓扑"
            )
            observations = [{u: r[variant] for u, r in run.items()} for run in runs]
            vals[name] = seed_means(observations, ROOM)
            fitted = seed_means(
                [{u: run[u].get(variant, {}) for u in ids} for run in outlines], RAYS
            )
            for u in ids:
                vals[name][u].update({"fitted_" + k: v for k, v in fitted[u].items()})
            counts[name] = {
                k: [sum(r[k + "_counts"][j] for r in observations[0].values()) for j in range(2)]
                for k in RAYS
            }
            for k in RAYS:
                for run in observations[1:]:
                    if any(
                        run[u][k + "_counts"][1] != observations[0][u][k + "_counts"][1]
                        for u in ids
                    ):
                        raise ValueError("Ray denominator changed by seed")
    return vals, dict(
        names=names,
        sources=sources,
        audits=audits,
        rooms=len(ids),
        views=sum(map(len, ids.values())),
        valid_rays={k: v[1] for k, v in next(iter(counts.values())).items()},
    )


def room_study(stage, protocol):
    g = groups()
    g["complex"] = g["target_test"] + g["hidden_test"]
    data, report = read_rooms(stage, protocol)
    base = "frozen" if stage == "frozen" else "backbone"
    full = "frozen_adaptive" if stage == "frozen" else "combined_adaptive"
    contrasts = [(base, b) for b in data if b != base]
    if stage == "frozen":
        contrasts += [("frozen_fixed", "frozen_rebuilt"), ("frozen_rebuilt", full)]
        if "nearest_adaptive" in data:
            contrasts += [("nearest_adaptive", full)]
    else:
        contrasts += [
            ("reliable", "combined"),
            ("shifted", "combined"),
            ("interface", "combined"),
            ("combined", "combined_fixed"),
            ("combined", "combined_adaptive"),
            ("combined_fixed", "combined_rebuilt"),
            ("combined_rebuilt", full),
        ]
    report["strata"] = {}
    for k in STRATA:
        ids = g[k]
        comparisons = {
            a + ">" + b: {m: paired(data[a], data[b], ids, m) for m in ROOM} for a, b in contrasts
        }
        report["strata"][k] = dict(
            total=len(ids), stats=summarize(data, ids, ROOM), effects=comparisons
        )
    report["gates"] = {}
    for field, measure, limit in [
        ("false_extension", "relative", -0.30),
        ("extreme", "relative", -0.40),
        ("external", "relative", -0.20),
        ("retention", "delta", -0.01),
        ("weak_wall_recall", "delta", -0.01),
        ("weak_wall_recall", "delta", 0.03),
        ("iou2d", "delta", 0.01),
        ("iou2d", "delta", -0.005),
    ]:
        scopes = (
            ["test", "complex", "target_test", "hidden_test"]
            if field != "iou2d"
            else (["complex", "target_test", "hidden_test"] if limit > 0 else ["simple_test"])
        )
        for k in scopes:
            result = report["strata"][k]["effects"][base + ">" + full][field]
            value = result[measure]
            passed = None if value is None else (value <= limit if field in LOW else value >= limit)
            tag = "goal" if field == "weak_wall_recall" and limit > 0 else "threshold"
            report["gates"][k + "/" + field + "/" + tag] = dict(
                value=value, limit=limit, measure=measure, passed=passed
            )
    return report, data


def floor_study():
    index = read(ROOT / "floors/index.json")
    views = read(ROOT / "views.json")
    single = read(ROOT / "single.json")["results"]
    files = [ROOT / f"floors/{s}.json" for s in SEEDS]
    seeds = [read(f)["rows"] for f in files]
    ids = index["eligible"]
    if any(set(rows) != set(ids) for rows in seeds):
        raise ValueError("Incomplete floor result")
    rooms = [u for f in ids for u in index["rooms"][f]]
    count = Counter(len(views[u]["views"]) for u in rooms)
    metadata = dict(
        source_means=index["source_means"],
        selected=index["selected"],
        sources={f.name: digest(f) for f in files},
        eligible=len(ids),
        excluded=index["excluded"],
        rooms=len(rooms),
        single=count[1],
        failed_single=sum(not single[u]["polygon"] for u in rooms if u in single),
        unavailable=count[0],
        multi=len(rooms) - count[0] - count[1],
        views=sum(n * c for n, c in count.items()),
        houses=len(set(f.split("/")[0] for f in ids)),
    )
    outputs = {}
    for scope in ("full", "multi_only"):
        vals = {}
        coverage = {}
        for k in MODES:
            runs = []
            for records in seeds:
                rows = {f: records[f]["methods"][k] for f in ids}
                if scope == "multi_only":
                    rows = {f: r["multi_only"] for f, r in rows.items()}
                runs.append(rows)
            vals[k] = seed_means(runs, FLOOR)
            coverage[k] = [sum(row["present"] for row in run.values()) for run in runs]
        comparisons = {
            a + ">" + b: {k: paired(vals[a], vals[b], ids, k) for k in FLOOR}
            for a, b in [
                ("separate", "overlap"),
                ("separate", "walls"),
                ("separate", "joint"),
                ("overlap", "joint"),
                ("walls", "joint"),
            ]
        }
        joint = comparisons["separate>joint"]
        metadata[scope] = dict(
            stats=summarize(vals, ids, FLOOR),
            effects=comparisons,
            coverage=coverage,
            overlap_pass=joint["overlap"]["relative"] is not None
            and joint["overlap"]["relative"] <= -0.20,
            preservation_pass=joint["room_iou"]["delta"] is not None
            and joint["room_iou"]["delta"] >= 0,
        )
        outputs[scope] = vals
    return metadata, outputs


def sensitivity(values, ids, a, b):
    valid = [u for u in ids if all(values[k][u]["iou2d"] is not None for k in (a, b))]
    if len(valid) < 2:
        return None
    delta = {u: values[b][u]["iou2d"] - values[a][u]["iou2d"] for u in valid}
    u = max(delta, key=delta.get)
    return dict(
        max_gain_room=u,
        gain=delta[u],
        without_max_gain=paired(values[a], values[b], [v for v in valid if v != u], "iou2d"),
    )


def case_scores():
    """Replay only saved predictions. Record door-side interference and garage coverage."""
    from shapely.geometry import Polygon
    from portallayout.continuation.inputs import load

    f = "0528/floor_01"

    def uid(k):
        return f + "/complete_room_" + k

    raw = [read(ROOT / f"floors/{s}.json")["rows"][f] for s in SEEDS]
    garage = load(uid("07"), "all")
    gt = Polygon(garage["polygon"])
    cases = {}
    for k in MODES:
        results = []
        for row in raw:
            m = row["methods"][k]
            pred = {u: Polygon(p) for u, p in m["polygons"].items()}
            rec = {x: m[x] for x in FLOOR}
            rec.update({i: m["per_room"][uid(i)] for i in ["01", "03", "07", "08"]})
            rec["garage_recall"] = pred[uid("07")].intersection(gt).area / gt.area
            rec["pair_overlap"] = pred[uid("03")].intersection(pred[uid("08")]).area
            results.append(rec)
        cases[k] = {metric: mean(r[metric] for r in results) for metric in results[0]}
    return cases


def label_audit():
    """Cross-tabulate candidate correctness and interface labels on training rays."""
    from portallayout.continuation.verify import targets

    counts = np.zeros((5, 3), dtype=np.int64)
    for u in groups()["train"]:
        s = old.read_room(old.ROOT, u, ("near", "far", "gt", "valid", "continuation"))
        n, f, gt = (s[k].astype(np.float32) for k in ("near", "far", "gt"))
        valid = s["valid"] & np.isfinite(gt) & (gt > 0)
        near, far, neither = targets(n, f, gt, valid)
        active = valid & (f - n >= .5)
        masks = [near, far, neither, active & ~(near | far | neither), valid & ~active]
        for i, mask in enumerate(masks):
            counts[i] += np.bincount(s["continuation"][mask].astype(int) + 1, minlength=3)
    return {
        k: dict(zip(["unknown", "stop", "cross"], row.tolist()))
        for k, row in zip(["near", "far", "neither", "ambiguous", "inactive"], counts)
    }
