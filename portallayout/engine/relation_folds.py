"""Household-disjoint Z3 fits for out-of-fold floor-relation training."""
import hashlib
import io
import math
from functools import lru_cache
from pathlib import Path
from time import monotonic

import torch

from portallayout.continuation import inputs, layout_runner as runner, relation_inputs as data


EPOCHS = 60
MICRO = 2


def split_ids(train, selection, mapping, fold, limit=None):
    """The excluded unit is a house, including every floor and room it owns."""
    train_houses = {u.split("/")[0] for u in train}
    val_houses = {u.split("/")[0] for u in selection}
    if (fold not in range(5) or set(mapping) != train_houses or set(mapping.values()) != set(range(5))
            or train_houses & val_houses):
        raise ValueError("Invalid household partition for out-of-fold Z3")
    kept = [i for i, u in enumerate(train) if mapping[u.split("/")[0]] != fold][:limit]
    held = sorted(h for h in train_houses if mapping[h] == fold)
    return kept, held


def _folder(folds, fold, seed):
    return Path(folds) / f"f{fold}_Z3_{seed}"


def source():
    """Bind the same data manifest, architecture and mixed-view objective as Z3."""
    base = data.SOURCE
    previous = inputs.read(base/"run.json")
    groups = inputs.read(base/"rooms.json")
    original = inputs.groups()
    if (inputs.digest(base/"rooms.json") != previous["rooms"]
            or inputs.digest(inputs.old.ROOT/"manifest.json") != previous["manifest"]
            or any(groups[k] != original[k] for k in ("train", "selection"))):
        raise ValueError("Changed Z3 room manifest")
    for name, digest in previous["source"].items():
        if inputs.digest(data.PROJECT/name) != digest:
            raise ValueError("Changed Z3 training code " + name)
    mapping = data.fold_map()
    spec = dict(arm="Z3", batch_size=32, micro=MICRO, selection="two_four_mean_single_fit",
                torch=str(torch.__version__), source=inputs.digest(base/"run.json"),
                folds=data.signature(mapping), manifest=previous["manifest"], rooms=previous["rooms"],
                engine=inputs.digest(Path(__file__)),
                cache={k:inputs.digest(base/"cache/wide"/f"index_{k}.json") for k in ("train","selection")})
    return groups, mapping, spec


def fold_contract(groups, mapping, base, fold, limit):
    ids, excluded = split_ids(groups["train"], groups["selection"], mapping, fold, limit)
    train = [groups["train"][i] for i in ids]
    val = groups["selection"][:limit]
    return ids, dict(base, fold=fold, limit=limit, held_houses=excluded,
                     train_ids=data.signature(train), selection_ids=data.signature(val),
                     n_train=len(train), n_val=len(val))


def _complete(folder, spec):
    done = inputs.read(folder/"complete.json")
    if (done["contract"] != data.signature(spec) or done["epochs"] != spec["epochs"]
            or done["sha256"] != inputs.digest(folder/"best.pt")):
        raise ValueError("Checkpoint or contract mismatch " + str(folder))
    return done


@lru_cache(maxsize=15)
def _load_model(path, contract, digest, device):
    state = torch.load(path, map_location="cpu")
    if state["contract"] != contract:
        raise ValueError("Best checkpoint belongs to another fold")
    model = runner.network("Z3")
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def load_fold(folds, fold, seeds, device):
    """Load only complete 60-epoch models trained without the requested fold."""
    groups, mapping, base = source()
    _, expected = fold_contract(groups, mapping, base, fold, None)
    models = {}
    for seed in seeds:
        folder = _folder(folds, fold, seed)
        spec = inputs.read(folder/"contract.json")
        required = dict(expected, seed=seed, epochs=EPOCHS)
        if any(spec[k] != value for k, value in required.items()):
            raise ValueError("Changed or preview Z3 fold " + str(folder))
        done = _complete(folder, spec)
        models[f"Z3_{seed}"] = _load_model(folder/"best.pt", done["contract"], done["sha256"], device)
    return models


def _save_last(path, state):
    # Keep the hash and the payload in one atomically replaced file. A crash
    # between the optimizer checkpoint and history.json cannot lose an epoch.
    buf = io.BytesIO()
    torch.save(state, buf)
    payload = buf.getvalue()
    runner._checkpoint(path, dict(sha256=hashlib.sha256(payload).hexdigest(), payload=payload))


def _restore(path, contract):
    saved = torch.load(path, map_location="cpu")
    if hashlib.sha256(saved["payload"]).hexdigest() != saved["sha256"]:
        raise ValueError("Damaged optimizer checkpoint " + str(path))
    state = torch.load(io.BytesIO(saved["payload"]), map_location="cpu")
    if state["contract"] != contract:
        raise ValueError("Checkpoint belongs to another training contract")
    return state


def fit(folds, spec, train, rooms, val, pool):
    fold, seed, device = (spec[k] for k in ("fold", "seed", "device"))
    folder = _folder(folds, fold, seed)
    contract = data.frozen(folder/"contract.json", spec)
    if (folder/"complete.json").exists():
        return _complete(folder, spec)
    torch.manual_seed(seed)
    model = runner.network("Z3").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")
    history, best, best_epoch, best_model = [], -math.inf, 0, None
    last = folder/"last.pt"
    if last.exists():
        saved = _restore(last, contract)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        scaler.load_state_dict(saved["scaler"])
        history, best, best_epoch, best_model = (saved[k] for k in ("history","best","best_epoch","best_model"))
        torch.set_rng_state(saved["cpu_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(saved["gpu_rng"])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    epochs = spec["epochs"]
    for epoch in range(len(history)+1, epochs+1):
        start = monotonic()
        lr = 3e-4 * (epoch/3 if epoch <= 3 else .5*(1+math.cos(math.pi*(epoch-3)/(epochs-2))))
        opt.param_groups[0]["lr"] = lr
        losses = runner.train_epoch(model, opt, scaler, train, "Z3", seed, epoch, MICRO, device)
        middle = monotonic()
        metrics = runner.validation(model, rooms, val, pool, MICRO*2)
        if metrics["eligible"] and metrics["score"] > best:
            best, best_epoch = metrics["score"], epoch
            best_model = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        row = dict(epoch=epoch, lr=lr, losses=losses, val=metrics, best=best if best_epoch else None,
                   best_epoch=best_epoch, train_s=middle-start, val_s=monotonic()-middle,
                   peak_mib=torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else None,
                   scale=scaler.get_scale())
        history.append(row)
        _save_last(last, dict(contract=contract, model=model.state_dict(), opt=opt.state_dict(),
                              scaler=scaler.state_dict(), history=history, best=best, best_epoch=best_epoch,
                              best_model=best_model, cpu_rng=torch.get_rng_state(),
                              gpu_rng=torch.cuda.get_rng_state() if device=="cuda" else None))
        inputs.save(folder/"history.json", history)
        inputs.save(folds/"status.json", dict(stage="training", trial=folder.name, epochs=epochs, **row))
        print(folder.name, row, flush=True)
    if not best_epoch:
        raise RuntimeError("No checkpoint with complete two- and four-view selection coverage")
    runner._checkpoint(folder/"best.pt", dict(model=best_model, epoch=best_epoch, score=best, contract=contract))
    inputs.save(folder/"history.json", history)
    done = dict(arm="Z3", fold=fold, seed=seed, epochs=len(history), best=best, best_epoch=best_epoch,
                contract=contract, sha256=inputs.digest(folder/"best.pt"))
    inputs.save(folder/"complete.json", done)
    return done


def run(folds, numbers, seeds, device, pool, limit=None, epochs=EPOCHS):
    groups, mapping, base = source()
    plans = [fold_contract(groups, mapping, base, f, limit) for f in numbers]
    data.frozen(folds/"houses.json", mapping)
    inputs.save(folds/"status.json", dict(stage="loading", folds=numbers, seeds=seeds, limit=limit))
    # The source cache fits on the host. Transfer only non-held rows to the
    # training device, without doubling the peak accelerator allocation.
    prefix = max(max(ids) for ids, _ in plans)+1 if limit else None
    cache = data.SOURCE/"cache"
    _, all_train = runner.dataset("train", "Z3", cache, "cpu", prefix)
    rooms, val = runner.dataset("selection", "Z3", cache, device, limit)
    val_hash = runner.fingerprint(val)
    if limit is None:
        ref = inputs.read(data.SOURCE/"visual/Z3_123/contract.json")
        if runner.fingerprint(all_train) != ref["train"] or val_hash != ref["val"]:
            raise ValueError("Mixed-view features differ from the original Z3 data")
    completed = []
    for ids, plan in plans:
        index = torch.tensor(ids)
        train = {k:v.index_select(0,index).to(device) for k,v in all_train.items()}
        common = dict(plan, epochs=epochs, device=device, train=runner.fingerprint(train), val=val_hash,
                      hardware=torch.cuda.get_device_name() if device=="cuda" else "cpu")
        for seed in seeds:
            trial = dict(common, seed=seed)
            result = fit(folds, trial, train, rooms, val, pool)
            completed.append(result)
            inputs.save(folds/"completed.json", completed)
        del train
    inputs.save(folds/"status.json", dict(stage="finished", count=len(completed), folds=numbers,
                                        seeds=seeds, limit=limit, epochs=epochs))
