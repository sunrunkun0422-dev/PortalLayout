"""Replay the frozen development geometry once on the previously viewed ZInD test."""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from portallayout.continuation import verify
from portallayout.continuation.inputs import SEEDS, digest, read
from portallayout.partition import data, ownership, reconstruction as backend

ROOT = Path("experiments/partition_transfer/runs/main")
DEV = Path("experiments/innovation_20261216/ownership")
OUTPUT = DEV.parent / "retrospective" / "ownership"
GROUPS = ("hidden_test", "target_test", "simple_test")


def dump(path, content):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(content, ensure_ascii=False, allow_nan=False, indent=1))
    os.replace(temp, path)


def get_jobs():
    lock = read(DEV / "contract.json")
    for p in (Path(ownership.__file__), Path(__file__).with_name("run_ownership.py"), DEV / "PROTOCOL.md",
              ROOT / "manifest.json", ROOT / "cache/contract.json"):
        if digest(p) != lock["sha256"].get(str(p), lock["sha256"].get(str(p.resolve()))):
            raise ValueError("Frozen development contract changed: " + str(p))
    manifest = read(ROOT / "manifest.json")
    ids = {u: group for group in GROUPS for u in manifest[group]}
    oracle = set(manifest["source_test"])
    if (list(len(manifest[k]) for k in GROUPS) != [250, 18, 94] or set(ids) != set(manifest["test"])
            or len(ids) != 362 or len(oracle) != 40 or not oracle <= set(ids)):
        raise ValueError("Unexpected historical set")
    dev_houses = {r["uid"].split("/")[0] for r in read(DEV / "rows.json")}
    if any(u.split("/")[0] in dev_houses for u in ids):
        raise ValueError("Development house in retrospective evaluation")
    index = read(ROOT / "cache/evaluation.json")
    files = [Path(__file__), DEV / "contract.json", DEV / "rows.json", ROOT / "cache/evaluation.json"]
    jobs = []
    for seed in SEEDS:
        folder = ROOT / "results" / str(seed)
        files.extend([folder / "freeze.json", folder / "all.json"])
        protocol = read(folder / "freeze.json")["protocol"]
        if protocol["seed"] != seed or protocol["weights"]["joint"] != lock["weights"][str(seed)]["joint"]:
            raise ValueError("Different joint weights")
        for p in (Path(backend.__file__), Path(verify.__file__), Path(verify.geometry.__file__),
                  Path(verify.radial.__file__), Path(data.__file__), ROOT / "manifest.json",
                  ROOT / "cache/contract.json"):
            if digest(p) != protocol["source"].get(str(p.resolve()), protocol["source"].get(str(p))):
                raise ValueError("Different frozen reference " + str(p))
        saved = read(folder / "all.json")["rows"]
        if set(saved) != set(ids):
            raise ValueError("Missing historical inputs")
        for uid, group in ids.items():
            filename = ROOT / "cache" / "all" / (uid + ".npz")
            if seed == SEEDS[0]:
                if digest(filename) != index[uid]["files"]["all/" + uid]:
                    raise ValueError("Changed all-camera observations")
                files.append(filename)
            jobs.append((group, uid, seed, filename, saved[uid]["predictions"]["joint"], uid in oracle))
    return jobs, dict(stage="retrospective_previously_viewed", weights=lock["weights"],
                      groups=GROUPS, seeds=SEEDS, oracle=sorted(oracle), sha256={str(f): digest(f) for f in files})


def row(job):
    group, uid, seed, filename, pred, oracle = job
    with np.load(filename, allow_pickle=False) as loaded:
        ids = loaded["view_ids"].tolist()
        obs = backend.observation(loaded, seed)
    if pred["view_ids"] != ids:
        raise ValueError("Camera ordering changed")
    started = time.monotonic()
    whole, matched = backend.whole_pair(obs, seed)
    if whole is None or matched is None:
        raise RuntimeError("Missing required controls " + uid)
    # The valid frozen whole always executes one solve, then seven more if
    # verification triggers. This includes fixed_fit as one optimization.
    nbase = 8 if verify.verify(obs, obs["depth"], backend.MINIMUM)[1].any() else 1
    geometry = {"whole": (whole, dict(extra_solves=0)), "matched": (matched, dict(extra_solves=2))}

    def compare(prefix, labels, edge, empty=False):
        for policy in ("old", "owned", "hard"):
            geometry[prefix + "_" + policy] = ((None, dict(extra_solves=0, reason="empty_region"))
                                                 if empty else ownership.fit(obs, seed, labels, edge, policy))

    compare("pred", pred["membership"], pred["endpoints"], min(pred["pixels"]) == 0)
    # All automatic solutions are complete before loading any labels.
    room = data.rooms([uid])[uid]
    if room["split"] != "test":
        raise ValueError("Not a historical test room")
    if oracle:
        compare("oracle", *ownership.oracle_pair(room, ids))
    truth = Polygon(room["room_polygon"])
    arms = {}
    for name, (g, logs) in geometry.items():
        applied = g is not None
        if not applied:
            g = whole
        overlap = logs.get("overlap")
        ratio = (overlap / min(Polygon(p).area for p in logs["polygons"])
                 if overlap is not None else None)
        solves = logs["extra_solves"]
        if solves not in (0, 1, 2):
            raise RuntimeError("Invalid solve count")
        arms[name] = dict(iou=g.intersection(truth).area / g.union(truth).area, wkt=g.wkt,
                          missed_m2=truth.difference(g).area, extra_m2=g.difference(truth).area,
                          applied=applied, reason=logs.get("reason"), extra_solves=solves,
                          total_solves=nbase + solves, overlap_m2=overlap, overlap_fraction=ratio,
                          diagnostics=logs)
    return dict(uid=uid, group=group, seed=seed, view_ids=ids, arms=arms, gt_m2=truth.area,
                seconds=time.monotonic()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=3)
    opt = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "rows.json").exists():
        raise RuntimeError("Completed retrospective results are immutable")
    jobs, contract = get_jobs()
    if (OUTPUT / "contract.json").exists() and read(OUTPUT / "contract.json") != read_json(contract):
        raise RuntimeError("Contract changed; use a separate run directory")
    dump(OUTPUT / "contract.json", contract)
    print("Verified inputs", len(jobs), flush=True)
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        result = []
        for record in pool.map(row, jobs):
            result.append(record)
            if len(result) % 15 == 0:
                print(len(result), "/", len(jobs), flush=True)
    dump(OUTPUT / "rows.json", result)
    print("Saved", len(result), OUTPUT / "rows.json", flush=True)


def read_json(obj):
    """Normalize tuple and key types to JSON for contract equality."""
    return json.loads(json.dumps(obj))


if __name__ == "__main__":
    main()
