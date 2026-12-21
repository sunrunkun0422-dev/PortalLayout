"""Paired development-only wall-height sweep, using four frozen ZInD camera IDs."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from portallayout.continuation import inputs, wall_sweep
from portallayout.evaluation.benchmark_portal import ZIND, frontend
from tools.measure_layout_modules import save_table


def jobs():
    with (ZIND/"index/observations.csv").open(encoding="utf-8-sig") as f:
        rows = {(r["house"], r["floor"], r["room"], r["pano"]): r
                for r in csv.DictReader(f) if r["split"] == "val" and r["posed"] == "1"}
    for uid in inputs.groups()["selection"]:
        h, floor, room = uid.split("/")
        src = inputs.read(ZIND/"known_pose/all/val"/h/(floor+".json"))
        posed = {r["observation_id"]: r for r in src["observations"]}
        ids = inputs.old.read_room(inputs.old.ROOT, uid, ("view_ids",))["view_ids"]
        records = [rows[h, floor, room, key] for key in ids]
        yield uid, [(posed[r["observation_id"]], r["sha256"]) for r in records]


def run_room(job):
    cv2.setNumThreads(1)
    uid, records = job
    data = inputs.old.read_room(inputs.old.ROOT, uid)
    images, heights = [], []
    for i, (v, sha) in enumerate(records):
        path = ZIND/v["rgb_path"]
        if (inputs.digest(path) != sha or not np.allclose(v["center"], data["centers"][i])
                or not np.allclose(frontend.world_rays(256, v["rotation"]), data["rays"][i])):
            raise ValueError("Camera or image mismatch " + uid)
        image = cv2.resize(cv2.imread(str(path)), (1024, 512), interpolation=cv2.INTER_AREA)
        images.append(image.astype(np.float32))
        heights.append(v["camera_height_m"])
    rows = []
    for n in (2, 4):
        d = wall_sweep.hypotheses(images[:n], data["centers"][:n], data["rays"][:n], heights[:n])
        rows.extend(wall_sweep.score(uid, d, data))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    items = list(jobs())
    args.out.mkdir(parents=True, exist_ok=False)
    inputs.save(args.out/"run.json", dict(
        inputs={u: [(v["observation_id"], sha) for v, sha in records] for u, records in items},
        heights={k: v.tolist() for k, v in wall_sweep.HEIGHTS.items()},
        grid=wall_sweep.GRID.tolist(), cv2=cv2.__version__,
        code={p.name: inputs.digest(p) for p in (Path(__file__), Path(wall_sweep.__file__))}))
    with ProcessPoolExecutor(args.workers) as pool:
        result = [row for rows in pool.map(run_room, items) for row in rows]
    save_table(args.out/"sweep.csv", result)
    print(len(items), "rooms", len(result), "strata")
