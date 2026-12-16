"""Train the four prespecified arms on source households with paired openings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import torch

from .common import (
    ARMS, HERE, INPUTS, LABELS, OBSERVATIONS, ROOT, SEEDS, digest, experiment_name,
    indexed, manifest, model_inputs, read_room, save_json, to_tensors,
)


def save_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def schedule(epoch, epochs):
    if epoch <= 3:
        return 3e-4 * epoch / 3
    return 3e-4 * .5 * (1 + math.cos(math.pi * (epoch - 3) / (epochs - 2)))


def augment(batch):
    """Roll each view independently, keeping all world rays and labels aligned."""
    size, views, width = batch["near"].shape
    device = batch["near"].device
    shifts = torch.randint(width, (size, views, 1), device=device)
    columns = (torch.arange(width, device=device) + shifts) % width
    order = torch.rand(size, views, device=device).argsort(-1)
    rows = torch.arange(size, device=device)[:, None]
    augmented = {}
    for key, data in batch.items():
        if key != "centers":
            data = data[rows[..., None], torch.arange(views, device=device)[None, :, None], columns]
        augmented[key] = data[rows, order]
    return augmented


def supervision(batch, uids, fraction, shift):
    """Subsample only the auxiliary annotation budget, by household."""
    if not shift and fraction == 1:
        return batch
    labels = batch["continuation"].clone()
    homes = sorted({uid.split("/")[0] for uid in uids},
                   key=lambda h: hashlib.sha256(("ratio/" + h).encode()).digest())
    keep = set(homes[:round(len(homes) * fraction)])
    if shift:
        # Same room-dependent shifts in every epoch, including the unknown mask.
        offsets = [[64 + hashlib.sha256(f"{uid}/{i}".encode()).digest()[0] % 129
                    for i in range(labels.shape[1])] for uid in uids]
        idx = torch.tensor(offsets, device=labels.device)[:, :, None]
        labels = labels.gather(-1, (idx + torch.arange(labels.shape[2], device=labels.device)) % labels.shape[2])
    mask = torch.tensor([u.split("/")[0] in keep for u in uids], device=labels.device)
    labels[~mask] = -1
    return dict(batch, continuation=labels)


def training_step(model, batch, optimizer, scaler, amp):
    optimizer.zero_grad(set_to_none=True)
    with torch.cuda.amp.autocast(enabled=amp):
        pred = model(model_inputs(batch))
    # Accumulate metric distances and geometric visibility in float32.
    losses = model.loss(batch, {key: value.float() for key, value in pred.items()})
    scaler.scale(losses["total"]).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    scaler.step(optimizer)
    scaler.update()
    return {key: val.detach() for key, val in losses.items()}


def overfit_check(batch, device, amp, visual_dim, steps=80):
    from .model import ContinuationModel

    torch.manual_seed(123)
    model = ContinuationModel("T4", visual_dim=visual_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=amp, init_scale=4096.)
    # Disable input dropout for the fixed-batch optimization check.
    model.eval()
    sample = indexed(batch, slice(0, 8))
    if not (sample["continuation"] == 1).any():
        raise ValueError("Overfit batch does not contain a valid continuation")
    trace = []
    for _ in range(steps):
        losses = training_step(model, sample, optimizer, scaler, amp)
        trace.append(losses["total"])
    values = torch.stack(trace).cpu().tolist()
    if not all(map(math.isfinite, values)) or np.mean(values[-5:]) >= np.mean(values[:5]):
        raise RuntimeError("Single-batch overfit check failed")
    return {"batch_size": 8, "steps": steps, "first": values[0], "last": values[-1],
            "min": min(values), "trace": values}


def fit_job(args):
    from .geometry import fit_iou
    return fit_iou(*args)


@torch.no_grad()
def predict(model, data, batch_size):
    model.eval()
    depth, weight = [], []
    for i in range(0, len(data["near"]), batch_size):
        out = model(model_inputs(indexed(data, slice(i, i + batch_size))))
        depth.append(out["depth"].float())
        weight.append(out["weight"].float())
    return torch.cat(depth).cpu().numpy(), torch.cat(weight).cpu().numpy()


def validate(model, val, rooms, arm, pool, batch_size):
    depths, weights = predict(model, val, batch_size)
    jobs = ((sample, arm, depth, weight) for sample, depth, weight in zip(rooms, depths, weights))
    ious = np.array(list(pool.map(fit_job, jobs, chunksize=4)), dtype=float)
    if not np.isfinite(ious).all():
        invalid = np.flatnonzero(~np.isfinite(ious))
        raise RuntimeError(f"Source validation could not score rooms {invalid.tolist()}")
    error = np.abs(depths - val["gt"].cpu().numpy())
    valid = val["valid"].cpu().numpy()
    return dict(iou2d=float(ious.mean()), rooms=len(ious), mae_m=float(error[valid].mean()))


def train_one(model, arm, seed, folder, config, training, val, rooms, pool):
    folder.mkdir(exist_ok=True, parents=True)
    last, best = folder / "last.pt", folder / "best.pt"
    contract = folder / "contract.json"
    if contract.exists() and json.loads(contract.read_text()) != config:
        raise RuntimeError(f"Different experiment contract in {folder}. Choose a new run root.")
    save_json(contract, config)
    if (folder / "complete.json").exists():
        previous = json.loads((folder / "complete.json").read_text())
        if digest(best) != previous["sha256"]:
            raise ValueError("Changed frozen weights in " + str(folder))
        print("Verified and reused", folder.name, flush=True)
        return previous

    amp = config["amp"]
    epochs, batch_size = config["epochs"], config["batch_size"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=amp, init_scale=4096.)
    device = training["near"].device
    history, best_epoch, best_score = [], 0, -math.inf
    if last.exists():
        state = torch.load(last, map_location="cpu")
        if state["contract"] != config:
            raise ValueError("Checkpoint contract mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history, best_epoch, best_score = state["history"], state["best_epoch"], state["best_score"]
        torch.random.set_rng_state(state["cpu_rng"])
        if amp:
            torch.cuda.set_rng_state(state["cuda_rng"])
        print("Resume", folder.name, "after epoch", len(history), flush=True)

    if amp:
        torch.cuda.reset_peak_memory_stats()
    count = len(training["near"])
    for epoch in range(len(history) + 1, epochs + 1):
        if epoch > 20 and epoch - 1 - best_epoch >= 12:
            break
        start = time.perf_counter()
        model.train()
        lr = schedule(epoch, epochs)
        optimizer.param_groups[0]["lr"] = lr
        order = torch.randperm(count, device=device)
        summed = {}
        for indices in order.split(batch_size):
            samples = augment(indexed(training, indices))
            losses = training_step(model, samples, optimizer, scaler, amp)
            for k, value in losses.items():
                summed[k] = summed.get(k, 0.) + value * len(indices)
        mean = {k: float(v / count) for k, v in summed.items()}
        if not all(map(math.isfinite, mean.values())):
            raise FloatingPointError(f"Non-finite loss in {folder}, epoch {epoch}")
        trained = time.perf_counter()
        validation = validate(model, val, rooms, arm, pool, batch_size)
        row = dict(epoch=epoch, lr=lr, losses=mean, val=validation, train_s=trained-start,
                   val_s=time.perf_counter()-trained, scale=scaler.get_scale(),
                   peak_mib=torch.cuda.max_memory_allocated()/2**20 if amp else 0)
        history.append(row)
        if validation["iou2d"] > best_score:
            best_epoch, best_score = epoch, validation["iou2d"]
            save_checkpoint(best, dict(contract=config, model=model.state_dict(), row=row))
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                     history=history, contract=config, best_epoch=best_epoch, best_score=best_score,
                     cpu_rng=torch.random.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if amp else None)
        save_checkpoint(last, state)
        save_json(folder / "history.json", history)
        print(f"{folder.name} epoch={epoch} loss={mean['total']:.5f} val_iou={validation['iou2d']:.5f} "
              f"mae={validation['mae_m']:.4f} best={best_epoch} train={row['train_s']:.2f}s "
              f"val={row['val_s']:.2f}s peak={row['peak_mib']:.0f}MiB", flush=True)
    if not best.exists() or torch.load(best, map_location="cpu")["row"]["epoch"] != best_epoch:
        raise RuntimeError("Best epoch and stored model disagree")
    result = dict(arm=arm, seed=seed, epochs=len(history), best_epoch=best_epoch,
                  best_iou=best_score, sha256=digest(best), train_rooms=count, val_rooms=len(rooms))
    save_json(folder / "complete.json", result)
    return result


def load_set(root, uids, keys, device, visual):
    samples = [read_room(root, uid, keys, visual) for uid in uids]
    inputs = INPUTS + LABELS + (("visual",) if visual else ())
    tensors = to_tensors(samples, inputs, device)
    return tensors, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--arms", nargs="+", choices=(*ARMS, "shift"), default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--fraction", type=float, default=1., choices=(.1, .25, .5, 1.))
    parser.add_argument("--visual", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    root = args.root
    lock = (root / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    amp = args.device == "cuda"
    if amp:
        torch.cuda.init()
    from .model import ContinuationModel

    groups = manifest(root)
    print("Training", torch.cuda.get_device_name() if amp else "cpu", "torch", torch.__version__,
          "train", len(groups["train"]), "val", len(groups["val"]), flush=True)
    visual_dim = 128 if args.visual else 0
    training, _ = load_set(root, groups["train"], INPUTS + LABELS, args.device, args.visual)
    del _
    val, rooms = load_set(root, groups["val"], OBSERVATIONS + LABELS + ("polygon",), args.device, args.visual)
    rooms = [{key: sample[key] for key in OBSERVATIONS + ("polygon",)} for sample in rooms]
    files = [HERE / f"{name}.py" for name in ("common", "data", "model", "geometry", "train")]
    sources = {f.name: digest(f) for f in files}
    contract = dict(sources=sources, manifest=digest(root / "manifest.json"), epochs=args.epochs,
                    device=args.device, amp=amp, batch_size=args.batch_size, visual_dim=visual_dim,
                    source_fraction=args.fraction, torch=str(torch.__version__), selection="source_val_mean_iou")
    for name in ("data_audit.json", "visual_source.json"):
        if (root / name).exists() and (name != "visual_source.json" or args.visual):
            contract[name] = digest(root / name)
    for split, tensors in (("train", training), ("val", val)):
        checksum = hashlib.sha256()
        for key, tensor in tensors.items():
            checksum.update(key.encode())
            checksum.update(tensor.cpu().numpy().tobytes())
        contract[split + "_tensors"] = checksum.hexdigest()
    proof = root / ("overfit_visual.json" if args.visual else "overfit.json")
    if not proof.exists() or json.loads(proof.read_text())["contract"] != contract:
        stats = overfit_check(training, args.device, amp, visual_dim)
        save_json(proof, dict(contract=contract, **stats))
        print("Single-batch overfit", stats["first"], "->", stats["last"], flush=True)

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for seed in args.seeds:
            for arm in args.arms:
                torch.manual_seed(seed)
                model = ContinuationModel(arm, visual_dim=visual_dim).to(args.device)
                data = supervision(training, groups["train"], args.fraction, arm == "shift")
                name = experiment_name(arm, seed, args.fraction, args.visual)
                config = dict(contract, arm=arm, seed=seed)
                result = train_one(model, arm, seed, root / "models" / name, config, data, val, rooms, pool)
                print("Frozen", name, result, flush=True)


if __name__ == "__main__":
    main()
