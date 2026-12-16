"""Data boundaries shared by the experiment entry points."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE / "runs/first"
INPUTS = ("centers", "rays", "near", "far", "prob")
LABELS = ("gt", "valid", "continuation")
OBSERVATIONS = INPUTS + ("ceiling", "opening_mask")
ARMS = ("T1", "T2", "T3", "T4")
SEEDS = (123, 3407, 2026)


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 ** 2), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, allow_nan=False, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.replace(stream.name, path)


def manifest(root):
    groups = json.loads((root / "manifest.json").read_text())
    households = set()
    for split in ("train", "val", "target_train", "target_val", "test"):
        uids = groups[split]
        if not uids or len(uids) != len(set(uids)):
            raise ValueError("Empty or duplicate room list: " + split)
        homes = {uid.split("/")[0] for uid in uids}
        if homes & households:
            raise ValueError("Training/selection or holdout household overlap: " + split)
        households.update(homes)
    test_ids = groups["target_test"] + groups["hidden_test"] + groups["simple_test"]
    if len(set(test_ids)) != len(test_ids) or set(test_ids) != set(groups["test"]):
        raise ValueError("Incomplete or overlapping official test strata")
    return groups


def read_room(root, uid, keys=None, visual=False):
    with np.load(root / "rooms" / (uid + ".npz"), allow_pickle=False) as f:
        sample = {key: f[key] for key in (f.files if keys is None else keys)}
    if visual:
        sample["visual"] = np.load(root / "visual" / (uid + ".npy"), allow_pickle=False)
    return sample


def to_tensors(samples, keys, device):
    import torch

    result = {}
    for k in keys:
        batch = np.stack([s[k] for s in samples])
        if k == "valid":
            batch = batch.astype(bool)
        elif k != "visual":
            batch = batch.astype(np.float32)
        result[k] = torch.from_numpy(batch).to(device)
    if "gt" in result:
        valid = result["valid"] & torch.isfinite(result["gt"]) & (result["gt"] > 0)
        result["gt"] = torch.where(valid, result["gt"], torch.zeros_like(result["gt"]))
        result["continuation"] = result["continuation"].masked_fill(~valid, -1.)
        result["valid"] = valid
    return result


def model_inputs(batch):
    """Expose only frozen visual outputs and poses to the model."""
    names = INPUTS + (("visual",) if "visual" in batch else ())
    return {name: batch[name] for name in names}


def experiment_name(arm, seed, fraction=1., visual=False):
    suffix = "_visual" if visual else ""
    if fraction < 1.:
        suffix += f"_labels{round(fraction * 100)}"
    return f"{arm}_{seed}{suffix}"


def indexed(batch, indices):
    return {name: values[indices] for name, values in batch.items()}
