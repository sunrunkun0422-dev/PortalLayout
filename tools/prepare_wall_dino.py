"""Cache frozen DINOv2 S2 observations under a dedicated output root."""
import argparse
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portallayout.continuation import inputs, wall_dino, wall_features as wall
from tools.prepare_wall_features import prefetch


def prepare(args, split):
    """Use the same room order, progress and integrity index as the Bi-Layout cache."""
    root = args.out/"wide"
    if split == "stanford":
        uids = list(wall.stanford.inputs())
        sources = [wall.stanford.PAIRS, *sorted(wall.stanford.INDEX.glob("area_*.json"))]
    else:
        uids = inputs.groups()[split]
        sources = [inputs.old.ROOT/"manifest.json", wall.ZIND/"index/observations.csv"]
    sources.extend(Path(m.__file__) for m in (wall, wall_dino, wall.frontend, inputs, wall.stanford))
    sources.append(Path(__file__))
    spec = dict(backbone="dinov2_vits14", frontend=wall_dino.SHA256, split=split, rooms=uids,
                mode="wide", seed=wall.PROJECTION_SEED, channels=64, grid=wall.GRID.tolist(),
                offsets=wall.OFFSETS["wide"].tolist(), torch=str(torch.__version__),
                device=args.device, sources={p.name: inputs.digest(p) for p in sources})
    contract = root/f"contract_{split}.json"
    if contract.exists() and inputs.read(contract) != spec:
        raise ValueError("DINO extraction contract changed, use a new output root")
    inputs.save(contract, spec)
    uids = uids[:args.limit]
    index = root/f"index_{split}.json"
    hashes = inputs.read(index) if index.exists() else {}
    pending = set()
    for uid in uids:
        file = root/(uid+".npz")
        if uid not in hashes or not file.exists() or inputs.digest(file) != hashes[uid]:
            pending.add(uid)
    skipped = len(uids) - len(pending)
    start = monotonic()

    def report(added):
        status = dict(mode="wide", split=split, total=len(uids), completed=skipped+added,
                      skipped=skipped, elapsed_s=round(monotonic()-start, 2))
        if args.device == "cuda":
            status["peak_mib"] = torch.cuda.max_memory_allocated()/2**20
        inputs.save(index, hashes)
        inputs.save(root/f"progress_{split}.json", status)
        print(status, flush=True)

    report(0)
    if not pending:
        return
    model = wall_dino.load_backbone(args.device)
    batches = prefetch(wall.rooms(split, pending), args.workers)
    for i, (uid, obs, records, futures) in enumerate(batches, 1):
        rgb = [f.result() for f in futures]
        row = wall_dino.features(model, rgb, obs, records, args.device)
        dest = root/(uid+".npz")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, **row)
        tmp.replace(dest)
        hashes[uid] = inputs.digest(dest)
        if i in (1, 8) or i % 10 == 0 or i == len(pending):
            report(i)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", nargs="+", required=True,
                        choices=("train", "selection", "calibration", "stanford"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="First N rooms per split")
    args = parser.parse_args()
    if (args.out/"wide").exists() and not (args.out/"dino_contract.json").exists():
        raise ValueError("Choose a dedicated empty output root for DINOv2")
    inputs.save(args.out/"dino_contract.json", dict(frontend=wall_dino.SHA256))
    for split in args.split:
        prepare(args, split)


if __name__ == "__main__":
    main()
