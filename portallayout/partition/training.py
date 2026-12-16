"""Reproducible supervised partition training, transfer, and household cross-fitting."""
import hashlib
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from portallayout.continuation.inputs import digest, read, save
from portallayout.partition import data, metrics, network

# All ablations keep the frozen ray fusion and poses identical.
ARMS = {
    "geometry": dict(visual=False, opening=False, boundary=False, camera=False),
    "visual": dict(boundary=False, camera=False),
    "boundary": dict(camera=False),
    "implicit": dict(opening=False),
    "joint": {},
    "direct": {},
    "weak": {},
    "overfit": {},
}
PUBLIC = ("features", "centers", "rays", "near", "far", "opening", "depth", "valid", "origin", "span")
BATCH = 16


def folds(manifest):
    homes = sorted({uid.split("/")[0] for uid in manifest["source_train"] + manifest["aux_train"]},
                   key=lambda h: hashlib.sha256(("partition/" + h).encode()).digest())
    return {h: i % 5 for i, h in enumerate(homes)}


def lists(manifest, arm, fold=None):
    source = manifest["source_train"] + manifest["aux_train"]
    weak = manifest["target_train"] if arm == "weak" else []
    if arm == "overfit":
        first = manifest["source_train"][:16]
        return first, [], first
    if fold is not None:
        index = folds(manifest)
        source = [u for u in source if index[u.split("/")[0]] != fold]
    return source, weak, manifest["selection"]


def path(root, arm, seed, fold=None):
    return root / "models" / str(seed) / (arm if fold is None else "%s_fold%d" % (arm, fold))


def move(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def public(batch):
    return {k: batch[k] for k in PUBLIC}


def _store(filename, state):
    with tempfile.NamedTemporaryFile(dir=filename.parent, delete=False) as stream:
        torch.save(state, stream)
    os.replace(stream.name, filename)


def _examples(root, ids, supervised, seed):
    ds = data.PartitionDataset(root / "cache", ids, supervised, seed=seed)
    return [ds[i] for i in range(len(ds))]


def _batches(source, weak, epoch, seed, adaptation):
    rng = np.random.default_rng(seed + epoch)
    if adaptation:
        # Every target participates once per epoch. Direct transfer gets the
        # same number of examples, updates, and shared source half-batches.
        count = 183
        first = rng.permutation(len(source))[:count]
        other = weak if weak else source
        second = rng.permutation(len(other))[:count]
        assert len(first) == len(second) == count
        indices = [x for i, j in zip(first, second) for x in (source[i], other[j])]
    else:
        indices = [source[i] for i in rng.permutation(len(source))]
    for i in range(0, len(indices), BATCH):
        yield data.collate(indices[i:i+BATCH])


@torch.no_grad()
def validate(model, items, device):
    model.eval()
    batch = move(data.collate(items), device)
    output = model(public(batch))
    results = metrics.scores(output, batch)
    rows = [{k: float(a[i]) for k, a in results.items()} for i in range(len(items))]
    stats = metrics.summarize(rows)
    # The same criterion is shared across all variants. No target-val selection.
    stats["selection"] = (stats["miou"] + stats["camera"] + stats["exact"]
                          + stats["joint"]) / 4.
    return stats


def selected(folder):
    info = read(folder / "complete.json")
    if (info["sha256"] != digest(folder / "best.pt") or
            info["contract"] != digest(folder / "contract.json")):
        raise ValueError("Selected weights changed " + str(folder))
    return info


def load(folder, device):
    selected(folder)
    model = network.PartitionNet(**read(folder / "contract.json")["options"])
    model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu")["model"])
    return model.to(device).eval()


def verified_files(root, ids):
    records = {}
    for stage in ("source", "weak"):
        journal = root / "cache" / (stage + ".json")
        if journal.exists():
            records.update(read(journal))
    files = {}
    for uid in ids:
        name = "all/" + uid
        sha = records[uid]["files"][name]
        if digest(root / "cache" / (name + ".npz")) != sha:
            raise ValueError("Feature mismatch " + uid)
        files[uid] = sha
    return files


def run(root, manifest, arm, seed, device="cuda", fold=None):
    folder = path(root, arm, seed, fold)
    folder.mkdir(parents=True, exist_ok=True)
    training, weak_ids, selection = lists(manifest, arm, fold)
    adapt = arm in ("weak", "direct")
    overfit = arm == "overfit"
    start = path(root, "joint", seed, fold) if adapt else None
    epochs = 160 if overfit else (30 if adapt else 80)
    files = verified_files(root, training + weak_ids + selection)
    contract = dict(arm=arm, options=ARMS[arm], seed=seed, fold=fold, train=training, weak=weak_ids,
                    selection=selection, epochs=epochs, batch=BATCH, lr=.0003, weight_decay=.0001,
                    initial=selected(start)["sha256"] if adapt else None, observations=files,
                    manifest=digest(root / "manifest.json"), cache=digest(root / "cache/contract.json"),
                    code={p.name: digest(p) for p in (Path(__file__), Path(data.__file__),
                          Path(network.__file__), Path(metrics.__file__))}, device=device,
                    torch_version=str(torch.__version__))
    lock = folder / "contract.json"
    if lock.exists() and read(lock) != contract:
        raise RuntimeError("Training contract changed, choose a new root: " + str(folder))
    if (folder / "complete.json").exists():
        return selected(folder)
    save(lock, contract)
    identity = digest(lock)
    torch.manual_seed(seed)
    model = network.PartitionNet(**ARMS[arm]).to(device)
    if adapt:
        model.load_state_dict(torch.load(start / "best.pt", map_location="cpu")["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=contract["lr"], weight_decay=contract["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")
    history, best, best_epoch = [], -1., 0
    checkpoint = folder / "last.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu")
        if state["contract"] != identity:
            raise RuntimeError("Stale checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
        if torch.load(folder / "best.pt", map_location="cpu")["epoch"] != best_epoch:
            # An interruption after saving best.pt but before saving last.pt.
            _store(folder / "best.pt", state["best_state"])
    source = _examples(root, training, True, seed)
    weak = _examples(root, weak_ids, False, seed) if weak_ids else []
    val = source if overfit else _examples(root, selection, True, seed)
    print("starting", folder.name, seed, "source", len(source), "weak", len(weak),
          "selection", len(val), "resume", len(history), flush=True)
    for epoch in range(len(history) + 1, epochs + 1):
        if (not adapt and not overfit and epoch - 1 - best_epoch >= 12):
            break
        t0 = time.monotonic()
        torch.manual_seed(seed + epoch)
        model.train()
        losses = []
        for raw in _batches(source, weak, epoch, seed, adapt):
            batch = move(raw, device)
            if not overfit:
                batch = network.augment(batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device == "cuda"):
                pred = model(public(batch))
                loss, parts = model.loss(batch, pred)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss at %s/%s" % (folder, epoch))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scaler.step(optimizer)
            scaler.update()
            losses.append(parts)
        stats = validate(model, val, device)
        row = dict(epoch=epoch, steps=len(losses), validation=stats,
                   train={k: float(torch.stack([l[k] for l in losses]).mean()) for k in losses[0]},
                   seconds=round(time.monotonic() - t0, 3))
        history.append(row)
        if stats["selection"] > best:
            best, best_epoch = stats["selection"], epoch
            _store(folder / "best.pt", dict(epoch=epoch, model=model.state_dict(), contract=identity))
        if not overfit or epoch % 10 == 0 or epoch == 1:
            best_state = torch.load(folder / "best.pt", map_location="cpu")
            _store(checkpoint, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                    scaler=scaler.state_dict(), contract=identity, history=history,
                                    best=best, best_epoch=best_epoch, best_state=best_state))
            save(folder / "history.json", history)
            print(folder.name, seed, "epoch", epoch, "loss %.4f miou %.4f camera %.4f exact %.4f"
                  " endpoint %.3fm joint %.4f sec %.2f" % (row["train"]["total"], stats["miou"],
                  stats["camera"], stats["exact"], stats["median_endpoint_m"], stats["joint"],
                  row["seconds"]), flush=True)
        if overfit and epoch % 10 == 0 and stats["miou"] >= .85 and stats["joint"] >= .75:
            break
    score = history[best_epoch - 1]["validation"]
    if overfit and (score["miou"] < .65 or score["camera"] < .9 or score["median_endpoint_m"] > .6):
        raise RuntimeError("Overfit sanity check failed: " + str(score))
    result = dict(contract=identity, sha256=digest(folder / "best.pt"), best_epoch=best_epoch,
                  epochs=len(history), updates=sum(x["steps"] for x in history), validation=score,
                  overfit_only=overfit)
    save(folder / "complete.json", result)
    print("completed", folder, result, flush=True)
    return result
