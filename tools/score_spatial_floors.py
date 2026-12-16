"""Paired all-camera floor diagnostics with and without single-view fallbacks."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
import torch

if __name__ == "__main__":
    torch.cuda.init()

import numpy as np
from shapely.geometry import Polygon
from portallayout.continuation import floor, verify, learning
from portallayout.continuation.inputs import (
    ROOT,
    read,
    save,
    groups,
    inventory,
    load,
    digest,
    public,
    SEEDS,
)
from tools.score_spatial_rooms import infer


def solve_floor(job):
    floor_id, station_data, gt, single, minimum = job
    observations, polys, details = {}, {}, {}
    for uid, (obs, depth) in station_data.items():
        variants, correction, info, _ = verify.variants(obs, depth, minimum, include_review=False)
        pred = variants["adaptive"]
        details[uid] = dict(info, status=pred["status"])
        if pred["status"] != "ok":
            continue
        polys[uid] = Polygon(pred["polygon"])
        observations[uid] = dict(
            centers=obs["centers"],
            points=(obs["centers"][:, None] + obs["rays"] * correction[..., None]).reshape(-1, 2),
        )
    fixed = {u: Polygon(p["polygon"]) for u, p in single.items() if p["polygon"]}
    result = dict(multi=len(station_data), single=sorted(fixed), diagnostics=details, methods={})
    for mode in floor.MODES:
        pred, report = floor.refine({**fixed, **polys}, observations, mode)
        result["methods"][mode] = dict(
            report,
            **floor.measure(gt, pred),
            multi_only=floor.measure(gt, {u: p for u, p in pred.items() if u not in fixed}),
            polygons={u: list(p.exterior.coords)[:-1] for u, p in pred.items()},
        )
    return floor_id, result


def choose(records):
    # All network-only models have the same source validation solver.
    means = {
        k: float(np.mean([records[f"{k}_{s}"]["best_iou"] for s in SEEDS]))
        for k in learning.ARMS
        if k != "shifted"
    }
    return max(means, key=means.get), means


def main():
    key, means = choose(read(ROOT / "freeze.json"))
    minimum = read(ROOT / "gate.json")["minimum"]
    views = read(ROOT / "views.json")
    single = read(ROOT / "single.json")["results"]
    val = set(groups()["val"])
    expected = {u: v["views"][0] for u, v in views.items() if u not in val and len(v["views"]) == 1}
    if {u: p["view_id"] for u, p in single.items()} != expected:
        raise ValueError("Single-view inference came from a different camera inventory")
    allrooms = inventory()
    if set(allrooms) != set(views):
        raise ValueError("Changed floor inventory")
    floors = defaultdict(list)
    for u in sorted(views):
        if u not in val:
            floors[u.rsplit("/", 1)[0]].append(u)
    eligible = [f for f, us in floors.items() if sum(views[u]["status"] == "ok" for u in us) >= 2]
    save(
        ROOT / "floors/index.json",
        dict(
            selected=key,
            source_means=means,
            eligible=eligible,
            excluded=sorted(set(floors) - set(eligible)),
            rooms=floors,
        ),
    )
    print(key, means, len(eligible), flush=True)
    selected = {}
    for f in eligible:
        for u in floors[f]:
            if views[u]["status"] == "ok":
                sample = load(u, "all")
                if sample["view_ids"].tolist() != views[u]["views"]:
                    raise ValueError("Changed room observations " + u)
                selected[u] = public(sample)
    for seed in SEEDS:
        model, sha = learning.load_frozen(key, seed, "cuda")
        cfg = dict(
            checkpoint=sha,
            minimum=minimum,
            source={
                p.name: digest(p)
                for p in [
                    Path(__file__),
                    Path(floor.__file__),
                    Path(verify.__file__),
                    ROOT / "views.json",
                    ROOT / "single.json",
                ]
            },
        )
        out = ROOT / f"floors/{seed}.json"
        if out.exists():
            previous = read(out)
            if previous["contract"] != cfg or set(previous["rows"]) != set(eligible):
                raise ValueError("Floor evaluation contract changed " + str(out))
            continue
        depths = infer(model, selected, "cuda")

        def jobs():
            for f in eligible:
                records = floors[f]
                truth = {u: Polygon(allrooms[u]["room_polygon"]) for u in records}
                yield (
                    f,
                    {u: (selected[u], depths[u]) for u in records if u in selected},
                    truth,
                    {u: single[u] for u in records if u in single},
                    minimum,
                )

        with ProcessPoolExecutor(max_workers=5, mp_context=mp.get_context("spawn")) as pool:
            rows = dict(pool.map(solve_floor, jobs()))
        assert set(rows) == set(eligible)
        save(out, dict(contract=cfg, rows=rows))
        print(seed, len(rows), flush=True)


if __name__ == "__main__":
    main()
