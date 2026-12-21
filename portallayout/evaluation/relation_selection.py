"""Lock one fixed-rule wall thickness on the source selection floors only."""

from pathlib import Path

import numpy as np
import torch

from portallayout.continuation import relation_inputs as data
from portallayout.engine import relation_data as io
from portallayout.evaluation import benchmark_geometry, floor_relations
from portallayout.geometry.floor_relations import refine
from portallayout.models.floor_relations import constraints


_GRID = (0.08, 0.12, 0.18)
_DEFAULT = 0.12


def _contract(root, seeds, limit, device):
    paths = [
        "engine/relation_data",
        "continuation/relation_inputs",
        "evaluation/relation_selection",
        "evaluation/benchmark_geometry",
        "evaluation/floor_relations",
        "geometry/floor_relations",
        "models/floor_relations",
        "datasets/floor_relations",
        "datasets/relation_visual",
    ]
    files = {p: data.inputs.digest(data.PROJECT / "portallayout" / (p + ".py")) for p in paths}
    cases = {}
    for case in data.cases("selection", limit):
        group = case["group"]
        if data.inventory()[group]["role"] != "selection" or group in cases:
            raise ValueError("Unexpected or repeated selection floor " + group)
        truth = benchmark_geometry.truth(case)
        cases[group] = dict(
            packet=data.inputs.digest(data.path_for(root, "selection", case)),
            truth=data.signature({k: v.get("xy") for k, v in truth.items()}),
        )
    return dict(
        role="selection",
        model="Z3/hard",
        active="WO",
        steps=5,
        seeds=seeds,
        grid=list(_GRID),
        limit=limit,
        device=str(device),
        torch=str(torch.__version__),
        source=files,
        cases=cases,
        observations=data.inputs.digest(root / "observations/selection/contract.json"),
    )


def _fixed(g, thickness):
    # Only tensor shapes are required by constraints(fixed). No checkpoint is loaded.
    template = dict(
        reliability=g["xy"][:, 0],
        thickness=g["wall_pair_features"][:, 0],
        wall_sigma=g["wall_pair_features"][:, 0],
        share=g["room_pair_features"][:, 0],
    )
    return constraints(g, template, mode="fixed", thickness=thickness)


def _row(initial, refined):
    def diff(key):
        return refined[key] - initial[key] if None not in (refined[key], initial[key]) else None

    return dict(
        inner_m=refined["inner_m"],
        delta_iou=diff("iou2d"),
        delta_missing_m2=diff("missing_m2"),
        coverage_ok=refined["valid"] >= initial["valid"]
        and refined["failed"] <= initial["failed"]
        and refined["inner_valid"] >= initial["inner_valid"],
    )


def _summarize(thickness, floors):
    # All seeds are present by construction. Floors with no annotated inner wall
    # count towards coverage, IoU and area checks, never as zero distance.
    def avg(name, require_all):
        means = [
            float(np.mean([r[name] for r in rows]))
            for rows in floors.values()
            if all(r[name] is not None for r in rows)
        ]
        if not means or (require_all and len(means) != len(floors)):
            return None, len(means)
        return float(np.mean(means)), len(means)

    inner, n = avg("inner_m", False)
    iou, _ = avg("delta_iou", True)
    missing, _ = avg("delta_missing_m2", True)
    coverage = all(row["coverage_ok"] for group in floors.values() for row in group)
    ok = (
        coverage
        and inner is not None
        and iou is not None
        and iou > -0.001
        and missing is not None
        and missing <= 0.05
    )
    return dict(
        thickness=thickness,
        n=len(floors),
        inner_n=n,
        inner_m=inner,
        delta_iou=iou,
        delta_missing_m2=missing,
        coverage_ok=coverage,
        eligible=ok,
    )


@torch.no_grad()
def _grid(root, seeds, limit, device, expected):
    trials = {t: {} for t in _GRID}
    for packet in io.observations(root, "selection", limit):
        case = packet["case"]
        group = case["group"]
        if group not in expected or group in trials[_DEFAULT]:
            raise ValueError("Unplanned or repeated selection packet " + group)
        truth = benchmark_geometry.truth(case)
        for seed in seeds:
            base = io.base(packet, seed)
            multi = {k for k, p in base.items() if not p["single"]}
            initial = floor_relations.score(base, truth, multi)
            graph = io.move(io.graph(packet, base), device)
            for t, results in trials.items():
                refined = refine(graph, _fixed(graph, t), active="WO", steps=5)
                predictions = io.reconstruct(base, graph, refined["xy"])
                metrics = floor_relations.score(predictions, truth, multi)
                results.setdefault(group, []).append(_row(initial, metrics))
    if set(trials[_DEFAULT]) != set(expected):
        raise ValueError("Incomplete selection floors")
    return [_summarize(t, rows) for t, rows in trials.items()]


def select(root: Path, seeds, out: Path, limit=None, device="cpu"):
    """Return a locked result. An infeasible run retains 0.12 m for diagnostics only."""
    root, out = Path(root), Path(out)
    seeds = list(map(int, seeds))
    if not seeds or len(set(seeds)) != len(seeds) or (limit is not None and limit < 1):
        raise ValueError("Expected distinct seeds and a positive floor limit")
    contract = _contract(root, seeds, limit, device)
    if out.exists():
        saved = data.inputs.read(out)
        checksum = saved.pop("checksum", None)
        if saved["contract"] != contract or checksum != data.signature(saved):
            raise ValueError("Changed fixed-rule selection contract or result " + str(out))
        return dict(saved, checksum=checksum)
    grid = _grid(root, seeds, limit, device, contract["cases"])
    valid = [row for row in grid if row["eligible"]]
    best = min(
        valid,
        key=lambda r: (r["inner_m"], abs(r["thickness"] - _DEFAULT), r["thickness"]),
        default=None,
    )
    result = dict(
        thickness=best["thickness"] if best else _DEFAULT,
        feasible=bool(best),
        status="selected" if best else "infeasible",
        smoke=limit is not None,
        grid=grid,
        contract=contract,
    )
    result["checksum"] = data.signature(result)
    data.inputs.save(out, result)
    return result
