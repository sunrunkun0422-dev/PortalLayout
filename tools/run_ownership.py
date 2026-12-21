"""Run the fixed, all-station partition ownership development comparison."""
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
OUTPUT = Path("experiments/innovation_20261216/ownership")
GROUPS = ("selection", "calibration", "target_val")


def dump(path, content):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(content, ensure_ascii=False, allow_nan=False, indent=1))
    os.replace(temp, path)


def get_jobs():
    manifest = read(ROOT / "manifest.json")
    names = [uid for group in GROUPS for uid in manifest[group]]
    if len(set(names)) != 53 or [len(manifest[g]) for g in GROUPS] != [16, 18, 19]:
        raise ValueError("Unexpected development split")
    cache = ROOT / "cache"
    index = {**read(cache / "source.json"), **read(cache / "weak.json")}
    source = [OUTPUT / "PROTOCOL.md", Path(__file__), Path(ownership.__file__),
              ROOT / "manifest.json", cache / "contract.json", cache / "source.json", cache / "weak.json"]
    jobs = []
    contracts = {}
    for seed in SEEDS:
        vf = ROOT / "validation" / str(seed)
        gf = ROOT / "gain" / str(seed) / "all"
        orig, held = [read(f / "contract.json") for f in (vf, gf)]
        sha = orig["weights"]["joint"]
        if (held["weights"]["joint"] != sha or orig["source"] != held["source"]
                or digest(ROOT / "models" / str(seed) / "joint" / "best.pt") != sha):
            raise ValueError("Wrong joint model")
        for f in (Path(backend.__file__), Path(verify.__file__), Path(verify.geometry.__file__),
                  Path(data.__file__), ROOT / "manifest.json", cache / "contract.json"):
            if digest(f) != orig["source"].get(str(f.resolve()), orig["source"].get(str(f))):
                raise ValueError("Frozen input changed " + str(f))
        contracts[seed] = {"joint": sha, "fusion": read(cache / "contract.json")["weights"][f"T2_{seed}"]}
        source.extend([vf / "contract.json", gf / "contract.json"])
        for group in GROUPS:
            calibration = group == "calibration"
            path = gf / "heldout.json" if calibration else vf / (group + ".json")
            source.append(path)
            bundle = read(path)
            predictions = bundle if calibration else bundle["rows"]
            if set(predictions) != set(manifest[group]):
                raise ValueError("Incorrect rows")
            for uid in manifest[group]:
                saved = predictions[uid]
                pred = saved["prediction"] if calibration else saved["predictions"]["joint"]
                file = cache / "all" / (uid + ".npz")
                if seed == SEEDS[0]:
                    if digest(file) != index[uid]["files"]["all/" + uid]:
                        raise ValueError("Corrupt frozen cache")
                    source.append(file)
                jobs.append((group, uid, seed, file, pred))
    return jobs, dict(weights=contracts, groups=GROUPS, seeds=SEEDS,
                      sha256={str(f): digest(f) for f in source})


def row(job):
    group, uid, seed, filename, pred = job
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
    if room["split"] != "val":
        raise ValueError("Not validation")
    if group != "target_val":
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
