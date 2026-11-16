"""Atomic epoch checkpoints with explicit random-generator restoration."""
from __future__ import annotations

import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch


def random_state(generator, device):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "loader": generator.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if str(device).startswith("cuda") else None}


def restore_random_state(state, generator, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    generator.set_state(state["loader"])
    if str(device).startswith("cuda"):
        if state["cuda"] is None or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA devices differ from the checkpoint")
        torch.cuda.set_rng_state_all(state["cuda"])


def save_atomic(path, payload):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, str(temporary))
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists(): temporary.unlink()


def resume_epoch(path, metadata, model, optimizer, generator, device):
    path = Path(path)
    if not path.is_file(): raise ValueError("resume requested without an epoch checkpoint")
    payload = torch.load(str(path), map_location="cpu")
    if any(payload.get(key) != value for key, value in metadata.items()):
        raise ValueError("resume training contract differs from the saved checkpoint")
    epoch = payload.get("epoch")
    history = payload.get("history")
    if (type(epoch) is not int or epoch < 1 or epoch > metadata["settings"]["epochs"] or
            not isinstance(history, list) or len(history) != epoch or
            "optimizer_state" not in payload or "random_state" not in payload):
        raise ValueError("checkpoint cannot resume at an epoch boundary")
    model.load_state_dict(payload["state_dict"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state"])
    restore_random_state(payload["random_state"], generator, device)
    return epoch, history, float(payload["best_selection_loss"])
