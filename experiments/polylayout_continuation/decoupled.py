"""Exploratory follow-up. Train the T3 auxiliary task on its own spare channel."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
import multiprocessing
from pathlib import Path

import torch

from .common import (HERE, INPUTS, LABELS, OBSERVATIONS, ROOT, SEEDS, digest, manifest,
                     save_json)
from .evaluate import frozen_models
from .model import ContinuationModel
from .train import load_set, train_one


class Decoupled(ContinuationModel):
    """Keep the T2 depth mixture and classifier independent after the shared trunk.

    T3 leaves the third linear output unused (only T4 uses it as scale).
    Reuse it with the same initialization, parameter count and loss coefficients.
    """
    def __init__(self):
        super().__init__("T3")

    def forward(self, batch):
        out = super().forward(batch)
        # Invert softplus in float32 to recover channel 3 before its scale transform.
        x = (out.pop("uncertainty") - .02).clamp_min(1e-7)
        out["logits"] = x + torch.log(-torch.expm1(-x))
        out["opening_probability"] = out["logits"].sigmoid()
        return out


def names():
    return tuple(f"T3_decoupled_{seed}" for seed in SEEDS)


def train(root, workers):
    groups = manifest(root)
    frozen_models(root, [f"T3_{seed}" for seed in SEEDS])
    torch.cuda.init()
    torch.cuda.set_per_process_memory_fraction(1.75 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    training, samples = load_set(root, groups["train"], INPUTS + LABELS, "cuda", False)
    del samples
    val, rooms = load_set(root, groups["val"], OBSERVATIONS + LABELS + ("polygon",), "cuda", False)
    rooms = [{k: s[k] for k in OBSERVATIONS + ("polygon",)} for s in rooms]
    fingerprints = {}
    for split, tensors in (("train", training), ("val", val)):
        checksum = hashlib.sha256()
        for key, tensor in tensors.items():
            checksum.update(key.encode())
            checksum.update(tensor.cpu().numpy().tobytes())
        fingerprints[split + "_tensors"] = checksum.hexdigest()
    results = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for seed, name in zip(SEEDS, names()):
            config = json.loads((root / f"models/T3_{seed}/contract.json").read_text())
            if (not config["amp"] or config["torch"] != str(torch.__version__) or
                    any(config[k] != v for k, v in fingerprints.items())):
                raise ValueError("Source data or training environment differs from T3")
            config["sources"]["decoupled.py"] = digest(HERE / "decoupled.py")
            config["experiment"] = "exploratory_decoupled"
            torch.manual_seed(seed)
            model = Decoupled().cuda()
            results[name] = train_one(model, "T3", seed, root / "models" / name, config,
                                      training, val, rooms, pool)
    save_json(root / "freeze_decoupled.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with (args.root / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args.root, args.workers)
