"""Run the frozen, all-station development study, without ground-truth geometry."""
import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch

from portallayout.continuation import inputs, verify
from portallayout.continuation.inputs import SEEDS, digest, read, save
from portallayout.partition import ROOT, data, inference, reconstruction, training, unified


DEST = ROOT.parents[2] / "innovation_20261216" / "unified"
SPLITS = ("selection", "calibration", "target_val")


def source_contract(groups):
    uids = [uid for g in SPLITS for uid in groups[g]]
    if len(uids) != len(set(uids)) or tuple(map(lambda g: len(groups[g]), SPLITS)) != (16, 18, 19):
        raise ValueError("Invalid development sets")
    modules = [inputs, verify, verify.geometry, verify.radial, inference.reprojection,
               data, training, training.network, inference, reconstruction, unified]
    files = [Path(m.__file__) for m in modules]
    files.extend([Path(__file__), ROOT / "manifest.json", ROOT / "cache/contract.json",
                  DEST / "PROTOCOL.md"])
    for seed in SEEDS:
        folder = training.path(ROOT, "weak", seed)
        cfg = read(folder / "contract.json")
        if (cfg["arm"] != "weak" or cfg["seed"] != seed or cfg["selection"] != groups["selection"]
                or cfg["manifest"] != digest(ROOT / "manifest.json")
                or cfg["cache"] != digest(ROOT / "cache/contract.json")
                or {u[:4] for u in cfg["train"] + cfg["weak"]} & {u[:4] for u in uids}):
            raise ValueError("Wrong frozen checkpoint or training-residence overlap")
        training.selected(folder)
        files += [folder / "contract.json", folder / "best.pt", ROOT / f"gain/{seed}/all/gate.json"]
    return dict(files={str(p.resolve().relative_to(ROOT.parents[3])): digest(p) for p in files},
                caches=training.verified_files(ROOT, uids), groups=groups,
                seeds=list(SEEDS), mode="all", torch=str(torch.__version__))


@torch.no_grad()
def predictions(groups, seed):
    """Use only source and weak cache records checked by source_contract."""
    model = training.load(training.path(ROOT, "weak", seed), "cpu")
    records = {}
    for group, ids in groups.items():
        ds = data.PartitionDataset(ROOT / "cache", ids, None, "all", seed)
        for start in range(0, len(ds), 12):
            batch = data.collate([ds[i] for i in range(start, min(start + 12, len(ds)))])
            output = inference.predict(model, batch)
            for uid, (pred, _) in zip(batch["uid"], inference.decode(output, batch)):
                records[uid] = pred
    return records


def predict_one(job):
    uid, group, seed, pred, gate = job
    with np.load(ROOT / "cache" / "all" / (uid + ".npz"), allow_pickle=False) as cache:
        ids = cache["view_ids"].tolist()
        if ids != pred["view_ids"]:
            raise ValueError("Mismatched station list")
        obs = reconstruction.observation(cache, seed)
    result = unified.predict(obs, seed, pred, gate)
    return dict(result, uid=uid, group=group, seed=seed, view_ids=ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = time.monotonic()
    manifest = read(ROOT / "manifest.json")
    groups = {k: manifest[k] for k in SPLITS}
    contract = source_contract(groups)
    path = args.output / "contract.json"
    if path.exists() and read(path) != contract:
        raise RuntimeError("Contract changed, choose a new --output")
    save(path, contract)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for seed in SEEDS:
            dst = args.output / ("predicted_%d.json" % seed)
            if dst.exists():
                continue
            gate = read(ROOT / f"gain/{seed}/all/gate.json")
            print("Predicting", seed, len(contract["caches"]), flush=True)
            records = predictions(groups, seed)
            jobs = [(uid, name, seed, records[uid], gate)
                    for name, ids in groups.items() for uid in ids]
            rows = []
            for row in pool.imap(predict_one, jobs):
                rows.append(row)
                if len(rows) % 10 == 0:
                    print(seed, len(rows), "elapsed", round(time.monotonic()-start, 2), flush=True)
            save(dst, dict(rows=rows, predictions=records))
    print("Finished predicting in", round(time.monotonic()-start, 2), "s", flush=True)


if __name__ == "__main__":
    main()
