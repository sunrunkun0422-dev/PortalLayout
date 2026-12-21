"""Paired differences on the same units, with household-level resampling."""
from collections import defaultdict
from functools import lru_cache
import numpy as np

TIE = 1e-6
ARMS = ("A1", "A2", "A3", "B1", "B2", "C1", "C2")
TWO = ("A1", "A2", "B1", "C1")
CONTRASTS = (("C1", "A1"), ("C1", "A2"), ("C2", "A3"), ("C2", "C1"),
             ("A3", "A2"), ("C2", "B2"), ("C1", "B1"), ("A2", "A1"),
             ("C2", "C1", "A3", "A2"))
METRICS = ("iou2d", "missing_m2", "excess_m2", "iou3d", "height_error_m", "overlap_m2",
           "room_iou", "predicted")


def mean(data, complete=False):
    data = list(data)
    valid = [x for x in data if x is not None]
    if not valid or (complete and len(valid) != len(data)):
        return None
    return float(sum(valid) / len(valid))


@lru_cache(maxsize=4)
def _weights(n):
    rng = np.random.default_rng(1)
    return rng.multinomial(n, np.ones(n) / n, size=5000).astype(np.float64)


def interval(pairs):
    # Reweight cluster sums AND valid denominators. Large houses retain their
    # original number of units each time they are drawn.
    clusters = defaultdict(list)
    for group, delta in pairs:
        clusters[group.split("/")[0]].append(delta)
    if len(clusters) < 2:
        return None, None
    sums = np.array([[sum(v), len(v)] for _, v in sorted(clusters.items())])
    samples = _weights(len(sums)) @ sums
    return tuple(map(float, np.percentile(samples[:, 0] / samples[:, 1], [2.5, 97.5])))


def paired(units, arms, metric, dataset, bootstrap):
    pairs, controls = [], []
    for (g, _), by_arm in units.items():
        values = [by_arm.get(arm, {}).get(metric) for arm in arms]
        if any(x is None for x in values):
            continue
        if len(arms) == 4:
            values = [values[0] - values[1], values[2] - values[3]]
        pairs.append((g, values[0] - values[1]))
        controls.append(values)
    ds = [x for _, x in pairs]
    gain = -1 if metric in ("missing_m2", "excess_m2", "overlap_m2", "height_error_m") else 1
    low, high = interval(pairs) if bootstrap and dataset == "zind" else (None, None)
    omitted = []
    if dataset == "stanford" and len({g for g, _ in pairs}) >= 2:
        omitted = [mean(v for g, v in pairs if g != area) for area in sorted({g for g, _ in pairs})]
    return dict(contrast="-".join(arms) if len(arms) == 2 else "(C2-C1)-(A3-A2)", metric=metric,
                n=len(units), valid=len(ds), left=mean(v[0] for v in controls),
                right=mean(v[1] for v in controls), delta=mean(ds), low=low, high=high,
                omit_min=min(omitted, default=None), omit_max=max(omitted, default=None),
                wins=sum(gain * v > TIE for v in ds), losses=sum(gain * v < -TIE for v in ds),
                ties=sum(abs(v) <= TIE for v in ds))


def buckets(row):
    if row["dataset"] == "stanford":
        yield "all"
        yield "additional" if row["available"] > 2 else "unchanged"
        yield row["group"]
        yield "office" if ":office_" in row["room"] else "other"
    else:
        yield "all"
        if row["strict"]:
            yield "strict"
        if row["covered"]:
            yield "covered"
        yield "legacy196" if row["legacy"] else "additional52"
        n = row["room_count"]
        yield "rooms_2_5" if n <= 5 else "rooms_6_10" if n <= 10 else "rooms_11plus"
        if not row["room"]:
            if row["multi_count"] >= 2:
                yield "joint216"
            yield "additional" if row["expandable"] else "unchanged"
            if not row["covered"]:
                yield "with_unobserved"
        else:
            if row["multi_count"] >= 2 and row["available"] >= 2:
                yield "paired987"
            if row["available"] >= 2:
                yield "multi"
            if row["available"] > 2:
                yield "additional"
            v = row["vertices_count"]
            if v == 4:
                yield "rectangle" if row["shape"] == "rectangle" else "nonrect_4"
            elif v is not None:
                yield "vertices_9plus" if v >= 9 else "vertices_5_8" if v >= 5 else "vertices_lt4"
    if row["room"]:
        n = row["available"]
        yield "views_" + (str(n) if n <= 4 else "5_8" if n <= 8 else "9plus")


def aggregate(rows, planned=()):
    """Initialize denominators before looking at which predictions have arrived."""
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in planned:
        for subset in buckets(row):
            name = (row["dataset"], "room" if row["room"] else "floor", subset)
            grouped[name][row["group"], row["room"]] = {}
    for row in rows:
        if row["draw"] > 1:
            continue
        for subset in buckets(row):
            name = (row["dataset"], "room" if row["room"] else "floor", subset)
            grouped[name][row["group"], row["room"]][row["arm"]] = row
    summary, diffs = [], []
    for (dataset, unit, subset), units in sorted(grouped.items()):
        key = dict(dataset=dataset, unit=unit, subset=subset)
        for arm in ARMS:
            group = [a[arm] for a in units.values() if arm in a]
            entry = dict(**key, arm=arm, n=len(units), evaluated=len(group),
                         unobserved=sum(a[arm]["available"] == 0 for a in units.values() if arm in a))
            for metric in METRICS:
                vals = [r.get(metric) for r in group if r.get(metric) is not None]
                entry[metric] = mean(vals) if len(group) == len(units) else None
                entry["n_" + metric] = len(vals)
            summary.append(entry)
        metrics = ["iou2d"]
        if subset in ("all", "strict", "paired987", "additional", "covered", "multi"):
            metrics += ["missing_m2", "excess_m2"]
            metrics += ["overlap_m2"] if unit == "floor" else ["iou3d", "height_error_m"]
        for arms in CONTRASTS:
            for metric in metrics:
                counts = sum(all(a in by_arm for a in arms) for by_arm in units.values())
                paired_row = paired(units, arms, metric, dataset, metric == "iou2d" and counts == len(units))
                if counts != len(units):
                    for col in ("delta", "left", "right", "wins", "losses", "ties", "omit_min", "omit_max"):
                        paired_row[col] = None
                diffs.append(dict(**key, evaluated=counts, **paired_row))
    return summary, diffs


def stability(floors):
    """Equal weight for the same 14 floors in all five draws, never treat draws as new homes."""
    data = defaultdict(dict)
    for row in floors:
        if row["strict"] and row["draw"]:
            data[row["group"], row["draw"]][row["arm"]] = row
    output = []
    for arm in TWO + ("C1-A1", "C1-A2"):
        series = []
        for draw in range(1, 6):
            vals = []
            for (group, d), by_arm in data.items():
                if draw != d:
                    continue
                x = [by_arm.get(k, {}).get("iou2d") for k in arm.split("-")]
                if None not in x:
                    vals.append(x[0] if len(x) == 1 else x[0] - x[1])
            series.append(mean(vals) if len(vals) == 14 else None)
        ok = None not in series
        output.append(dict(arm=arm, **{"draw_%d" % (i+1): v for i, v in enumerate(series)},
                           mean=mean(series, True), std=float(np.std(series)) if ok else None,
                           minimum=min(series) if ok else None, maximum=max(series) if ok else None,
                           wins=sum(x > TIE for x in series) if ok and "-" in arm else None,
                           losses=sum(x < -TIE for x in series) if ok and "-" in arm else None))
    return output
