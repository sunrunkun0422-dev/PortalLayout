"""Cache frozen multiview wall similarities. Repeat the command to resume."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portallayout.continuation import inputs, wall_features as wall


def prefetch(groups, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = deque()
        for uid, obs, rows in groups:
            queue.append((uid, obs, rows, [pool.submit(wall.decode, r) for r in rows]))
            if len(queue) >= workers + 1:
                yield queue.popleft()
        yield from queue


def prepare(args, split):
    dest = args.out / args.mode
    path = dest / f"contract_{split}.json"
    progress = dest / f"progress_{split}.json"
    if split == "stanford":
        uids = list(wall.stanford.inputs())
        source = [wall.stanford.PAIRS, *sorted(wall.stanford.INDEX.glob("area_*.json"))]
    else:
        uids = inputs.groups()[split]
        source = [inputs.old.ROOT / "manifest.json", wall.ZIND / "index/observations.csv"]
    source.extend(Path(m.__file__) for m in (wall, wall.frontend, inputs, wall.stanford))
    spec = dict(split=split, rooms=uids, mode=args.mode, grid=wall.GRID.tolist(),
                offsets=wall.OFFSETS[args.mode].tolist(), channels=args.channels,
                seed=wall.PROJECTION_SEED, frontend=wall.frontend.CHECKPOINT_SHA256,
                device=args.device, torch=str(torch.__version__),
                sources={p.name: inputs.digest(p) for p in source})
    if path.exists() and inputs.read(path) != spec:
        raise ValueError(f"Changed wall feature inputs, use a new output directory for {split}")
    inputs.save(path, spec)
    uids = uids[:args.limit]
    index = dest / f"index_{split}.json"
    hashes = inputs.read(index) if index.exists() else {}
    todo = set()
    for uid in uids:
        file = dest / (uid + ".npz")
        if uid not in hashes or not file.exists() or inputs.digest(file) != hashes[uid]:
            todo.add(uid)
    done = len(uids) - len(todo)
    start = time.monotonic()

    def report(count):
        elapsed = round(time.monotonic() - start, 2)
        status = dict(mode=args.mode, split=split, total=len(uids), completed=done + count,
                      skipped=done, elapsed_s=elapsed)
        inputs.save(index, hashes)
        inputs.save(progress, status)
        print(status, flush=True)

    report(0)
    if not todo:
        return
    model = wall.frontend._models(args.device)[0].eval()
    for i, (uid, obs, rows, futures) in enumerate(prefetch(wall.rooms(split, todo), args.workers), 1):
        rgb = [f.result() for f in futures]
        result = wall.features(model, rgb, obs, rows, args.mode, args.device, args.channels)
        file = dest / (uid + ".npz")
        file.parent.mkdir(exist_ok=True, parents=True)
        tmp = file.with_suffix(".tmp.npz")
        np.savez(tmp, **result)
        tmp.replace(file)
        hashes[uid] = inputs.digest(file)
        if i == 1 or i % 10 == 0 or i == len(todo):
            report(i)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", nargs="+", required=True,
                        choices=["train", "selection", "calibration", "stanford", "test"])
    parser.add_argument("--mode", choices=list(wall.OFFSETS), default="wide")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--channels", type=int, default=64, help="Signed sketch dimensions, 0 for full")
    args = parser.parse_args()
    for split in args.split:
        prepare(args, split)


if __name__ == "__main__":
    main()
