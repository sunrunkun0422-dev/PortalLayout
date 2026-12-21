"""Offline-only contrasts and classification diagnostics for fixed candidate sets.

All IoU columns are fractions, all distance columns use metres. A contrast
is always enabled minus disabled. A negative error contrast is beneficial.
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from portallayout.evaluation import floor_relation_report as report


_DESIGN = ("", "W", "P", "O", "WP", "WO", "PO", "WPO")
_ARMS = tuple(f"C{i}" for i in range(8))
_METRICS = ("inner_m", "iou2d", "room_iou", "overlap_m2", "missing_m2")
_RELATIONS = (
    ("wall", "wall_pairs", "wall_prob"),
    ("portal", "portal_pairs", "portal_prob"),
    ("overlap", "room_pairs", "conflict"),
)
_COUNTS = (
    "candidates",
    "positive",
    "negative",
    "unknown",
    "accepted",
    "rejected",
    "accepted_unknown",
    "tp",
    "fp",
    "fn",
    "tn",
)
_RATES = ("precision", "recall")
_DETAIL = ("dataset", "group", "seed", "draw", "arm")
_FIELDS = tuple(f"{kind}_{key}" for kind, _, _ in _RELATIONS for key in _COUNTS + _RATES)


def _write(out, name, columns, rows):
    path = Path(out) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _scope(row):
    return row["dataset"], "all" if row["draw"] == 0 else "two"


def _contrast(effect):
    """Marginal mean differences and differences of differences."""
    return np.asarray(
        [(-1.0) ** len(set(effect) - set(arm)) / (2 ** (3 - len(effect))) for arm in _DESIGN]
    )


def _effects(dataset, budget, cells):
    # The union of the observed seed and draw IDs defines the balanced panel.
    # One absent method, seed or draw excludes that unit from **all** effects.
    seeds = sorted({s for entries in cells.values() for d, s in entries})
    draws = sorted({d for entries in cells.values() for d, s in entries})
    values, houses, gates = [], [], []
    missing = 0
    for group, entries in sorted(cells.items()):
        grid = [entries.get((draw, seed), {}) for draw in draws for seed in seeds]
        gates.extend(
            row["C7"].get("portal_gate") and row["C7"].get("eligible", True)
            for row in grid
            if "C7" in row
        )
        if any(len(row) != 8 for row in grid):
            missing += 1
            continue
        measurements = np.array(
            [[[row[arm]["metrics"].get(m) for m in _METRICS] for arm in _ARMS] for row in grid],
            dtype=float,
        )
        measurements[~np.isfinite(measurements)] = np.nan
        balanced = measurements.reshape(len(draws), len(seeds), 8, len(_METRICS))
        values.append(balanced.mean(1).mean(0))
        houses.append(group.split("/")[0])
    panel = np.asarray(values).reshape(-1, 8, len(_METRICS))
    gate = (
        "failed"
        if any(v is False for v in gates)
        else "passed" if gates and all(v is True for v in gates) else "unknown"
    )
    for term in _DESIGN[1:]:
        coeff = _contrast(term)
        for j, name in enumerate(_METRICS):
            metric = panel[:, :, j]
            valid = np.isfinite(metric).all(1)
            delta = metric[valid] @ coeff
            clusters = defaultdict(list)
            for h, x in zip(np.asarray(houses)[valid], delta):
                clusters[h].append(float(x))
            estimate = float(delta.mean()) if len(delta) else None
            low, high, p = report._interval(clusters, estimate)
            yield dict(
                dataset=dataset,
                budget=budget,
                unit="floor" if dataset == "zind" else "area",
                effect="*".join(term),
                metric=name,
                n=len(cells),
                valid=len(delta),
                incomplete=missing,
                unavailable=len(values) - len(delta),
                clusters=len(clusters),
                seeds=len(seeds),
                draws=len(draws),
                delta=estimate,
                low=low,
                high=high,
                p_unadjusted=p,
                bootstrap=report._REPEATS,
                portal_gate=gate,
                exploratory=gate != "passed" or dataset != "zind",
            )


def factorial(records, out):
    """Export a balanced 2×2×2 comparison. C7 may carry a bool portal_gate.

    All seven contrasts contain the C7 cell. Unknown or failed calibration
    therefore makes every contrast exploratory, even a marginal wall effect.
    Stanford area aggregates remain diagnostics and never enter ZInD estimates.
    """
    table = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for row in records:
        arm = row["arm"]
        if arm not in _ARMS:
            continue
        key = row["draw"], row["seed"]
        cell = table[_scope(row)][row["group"]][key]
        if arm in cell:
            raise ValueError("Repeated floor, draw, seed and arm")
        # Do not retain the per-room geometry of a streamed floor.
        cell[arm] = dict(
            metrics={k: row["metrics"].get(k) for k in _METRICS}, portal_gate=row.get("portal_gate")
        )
    rows = [row for scope, cells in sorted(table.items()) for row in _effects(*scope, cells)]
    columns = (
        "dataset",
        "budget",
        "unit",
        "effect",
        "metric",
        "n",
        "valid",
        "incomplete",
        "unavailable",
        "clusters",
        "seeds",
        "draws",
        "delta",
        "low",
        "high",
        "p_unadjusted",
        "bootstrap",
        "portal_gate",
        "exploratory",
    )
    _write(out, "factorial.csv", columns, rows)
    return rows


def _rates(stats):
    tp = stats["tp"]
    stats["precision"] = tp / (tp + stats["fp"]) if tp + stats["fp"] else None
    stats["recall"] = tp / stats["positive"] if stats["positive"] else None
    return stats


def _array(v):
    return np.asarray(v.detach().cpu() if hasattr(v, "detach") else v)


def diagnostics(graph, pred, targets):
    """Known-label confusion counts for pairs that entered the candidate set.

    For wall and overlap scores, 0.5 is a diagnostic classification cut only.
    Portal probabilities have already passed mutual selection and any gate.
    Unknown labels contribute to coverage but never to precision or recall.
    """
    out = {}
    for kind, pairs, key in _RELATIONS:
        n = len(graph[pairs])
        score, label = _array(pred[key]), _array(targets[key])
        if score.shape != (n,) or label.shape != (n,) or not np.isfinite(score).all():
            raise ValueError("Invalid candidate alignment or score for " + kind)
        positive, negative = label == 1, label == 0
        unknown = ~(positive | negative)
        accept = score > 0 if kind == "portal" else score >= 0.5
        stats = dict(
            candidates=n,
            positive=int(positive.sum()),
            negative=int(negative.sum()),
            unknown=int(unknown.sum()),
            accepted=int(accept.sum()),
            rejected=int((~accept).sum()),
            accepted_unknown=int((accept & unknown).sum()),
            tp=int((accept & positive).sum()),
            fp=int((accept & negative).sum()),
            fn=int((~accept & positive).sum()),
            tn=int((~accept & negative).sum()),
        )
        out.update({kind + "_" + k: v for k, v in _rates(stats).items()})
    return out


def export_diagnostics(rows, out):
    """Write trial counts and pooled candidate-event counts, never unique doors."""
    detail, groups, seen = [], defaultdict(list), set()
    for row in rows:
        token = tuple(row[k] for k in _DETAIL)
        if token in seen:
            raise ValueError("Duplicate relation diagnostic trial")
        seen.add(token)
        detail.append({k: row[k] for k in _DETAIL + _FIELDS})
        groups[(*_scope(row), row["arm"])].append(row)
    totals = []
    for (dataset, budget, arm), trials in sorted(groups.items()):
        aggregate = dict(
            dataset=dataset,
            budget=budget,
            arm=arm,
            groups=len({r["group"] for r in trials}),
            trials=len(trials),
            unit="candidate_event",
        )
        for kind, _, _ in _RELATIONS:
            prefix = kind + "_"
            stats = {key: sum(row[prefix + key] for row in trials) for key in _COUNTS}
            aggregate.update({prefix + k: v for k, v in _rates(stats).items()})
        totals.append(aggregate)
    _write(out, "diagnostics.csv", _DETAIL + _FIELDS, detail)
    _write(
        out,
        "diagnostics_summary.csv",
        ("dataset", "budget", "arm", "groups", "trials", "unit") + _FIELDS,
        totals,
    )
    return totals
