"""Run the fixed-budget selector, without using any reference polygons or errors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from portallayout.continuation.inputs import SEEDS, digest, read, save
from portallayout.partition import ROOT, budget_selection as model, reconstruction
from tools.fit_selection_schedule import DEST

PROJECT = ROOT.parents[3]
PRIOR = ROOT.parents[2] / "innovation_20261216"
GROUPS = {"dev": ("selection", "calibration", "target_val"),
          "history": ("hidden_test", "target_test", "simple_test"),
          "additional": ("extension",)}


def inputs(phase):
    m = read(ROOT / "manifest.json")
    fit = DEST / "training"
    rule = read(fit / "schedule.json")
    if rule["contract"] != digest(fit / "contract.json"):
        raise ValueError("Replacement schedule mismatch")
    files = [fit / "schedule.json", Path(__file__), Path(model.__file__)]
    locked = read(fit / "contract.json")["files"]
    locked.update(read(PRIOR / "unified/contract.json")["files"])
    for p, h in locked.items():
        if digest(PROJECT / p) != h:
            raise ValueError("Source drift " + p)
    if phase == "additional":
        src = DEST / "extension"
        path = src / "manifest.json"
        files.append(path)
        added = read(path)
        groups = {"extension": added["uids"]}
        roster = added["inputs"]
        cache = src / "cache/all"
        used = {u.split("/")[0] for k in ("source_train", "target_train", "aux_train",
                "selection", "calibration", "target_val", "test") for u in m[k]}
        if len(roster) != 133 or used.intersection(u.split("/")[0] for u in roster):
            raise ValueError("Unexpected extension")
    else:
        folder = PRIOR if phase == "dev" else PRIOR / "retrospective"
        src = folder / "unified"
        files += [folder / "reference.json", src / "summary.json"]
        if digest(folder / "reference.json") != read(folder / "audit.json")["reference_sha256"]:
            raise ValueError("Prior reference mismatch")
        roster = read(folder / "reference.json")["inputs"]
        groups = {k: m[k] for k in GROUPS[phase]}
        cache = ROOT / "cache/all"
    if sorted(roster) != sorted(u for ids in groups.values() for u in ids):
        raise ValueError("Room set mismatch")
    for seed in SEEDS:
        path = src / f"predicted_{seed}.json"
        if phase != "additional" and digest(path) != read(src / "summary.json")["predictions"][path.name]:
            raise ValueError("Frozen partition output changed")
        files.append(path)
    for uid, item in roster.items():
        if digest(cache / (uid + ".npz")) != item["cache_sha256"]:
            raise ValueError("Input cache drift " + uid)
    spec = dict(phase=phase, groups=groups, seeds=list(SEEDS), drop=rule["drop"],
                files={**locked, **{str(p.relative_to(PROJECT)): digest(p) for p in files}},
                views={u: row["view_ids"] for u, row in roster.items()},
                caches={u: row["cache_sha256"] for u, row in roster.items()})
    return spec, src, cache


def run_one(task):
    uid, group, seed, pred, views, cache, schedule = task
    with np.load(cache / (uid + ".npz"), allow_pickle=False) as z:
        if z["view_ids"].tolist() != views or pred["view_ids"] != views:
            raise ValueError("Camera order mismatch")
        obs = reconstruction.observation(z, seed)
    # No precomputed candidate pool is accessible to the isolated execution.
    direct = model.predict(obs, seed, pred, schedule, single=True)
    shared = model.predict(obs, seed, pred, schedule)
    choice = direct["arms"]["hybrid"]
    if choice != shared["arms"]["hybrid"] or direct["physical_calls"] != choice["calls"]:
        raise ValueError("Selection mismatch in stand-alone run")
    if any(shared["pool"][k] != direct["pool"][k] for k in direct["pool"]):
        raise ValueError("Different geometry or cost in stand-alone run")
    return dict(shared, uid=uid, group=group, seed=seed, view_ids=views,
                direct_calls=direct["physical_calls"], direct_seconds=direct["seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=GROUPS)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    start = monotonic()
    spec, src, cache = inputs(args.phase)
    dst = DEST / args.phase
    contract = dst / "contract.json"
    if contract.exists() and read(contract) != spec:
        raise RuntimeError("Changed contract")
    save(contract, spec)
    print("Verified", args.phase, len(spec["views"]), flush=True)
    outputs = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for seed in SEEDS:
            path = dst / f"predicted_{seed}.json"
            if not path.exists():
                pred = read(src / path.name)["predictions"]
                if set(pred) != set(spec["views"]):
                    raise ValueError("Missing predicted groups")
                jobs = [(u, g, seed, pred[u], spec["views"][u], cache, spec["drop"])
                        for g, ids in spec["groups"].items() for u in ids]
                rows = []
                for row in pool.map(run_one, jobs):
                    rows.append(row)
                    if len(rows) % 50 == 0:
                        print(seed, len(rows), round(monotonic()-start, 2), flush=True)
                save(path, dict(contract=digest(contract), rows=rows))
            if read(path)["contract"] != digest(contract):
                raise ValueError("Output drift")
            outputs[path.name] = digest(path)
    save(dst / "complete.json", outputs)
    print("Finished", round(monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    main()
