"""Matched, mixed-view experiments using the frozen four-camera ZInD cache."""
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch

from portallayout.continuation import inputs, learning, verify
from portallayout.datasets import layout_rays


def distances(device):
    return torch.cat([a + step*torch.arange(n, device=device) for a, step, n in
                      [(.05, .10, 10), (1., .25, 60), (16., .5, 10)]]).float()


def network(arm):
    if arm == "Z0":
        return learning.ContinuationModel("T2")
    from portallayout.models.layout_termination import LayoutTermination
    return LayoutTermination(arm)


def stanford_observations():
    from portallayout.evaluation import stanford_portal as sp
    records = sp.inputs()
    names = list(records)
    out = {}
    for i in range(0, len(names), 2):
        with np.load(sp.OUT/"observations"/f"{i:03d}.npz", allow_pickle=False) as blob:
            for j, uid in enumerate(names[i:i+2]):
                s = slice(2*j, 2*j+2)
                out[uid] = {k: blob[k][s] for k in (*inputs.old.OBSERVATIONS, "view_ids")}
                if out[uid]["view_ids"].tolist() != [r["uid"] for r in records[uid]]:
                    raise ValueError("Stanford observations out of order " + uid)
    return out


def dataset(split, arm, cache, device, limit=None):
    """Keep compressed feature pairs in device memory. Validation labels stay on CPU."""
    old = inputs.old
    if split == "stanford":
        rooms = stanford_observations()
    else:
        keys = (*old.OBSERVATIONS, "view_ids", *(old.LABELS if split == "train" else ("polygon",)))
        rooms = {u: old.read_room(old.ROOT, u, keys) for u in inputs.groups()[split][:limit]}
    uids = list(rooms)
    data = old.to_tensors(list(rooms.values()), old.INPUTS + (old.LABELS if split == "train" else ()), device)
    if split == "train" and arm in ("Z5", "Z6"):
        cross = layout_rays.prepare_crossings(uids)
        data["crossing"] = torch.from_numpy(np.stack([cross[u] for u in uids])).to(device)
    if arm not in ("Z0", "Z1"):
        mode = arm if arm in ("narrow", "shift") else "wide"
        names = ("visual",) if arm == "Z2" else ("visual", "corr")
        for i, u in enumerate(uids):
            with np.load(cache/mode/(u+".npz"), allow_pickle=False) as z:
                if not np.array_equal(z["view_ids"], rooms[u]["view_ids"]):
                    raise ValueError("Visual feature order mismatch " + u)
                for k in names:
                    x = torch.from_numpy(z[k])
                    if i == 0:
                        data[k] = torch.empty((len(uids), *x.shape), dtype=x.dtype, device=device)
                    data[k][i].copy_(x)
    return rooms, data


def batch(data, ids, order, shifts, train=False):
    """Select anchor rays and reindex the directed partner axis after view permutation."""
    n, views = order.shape
    width = data["near"].shape[-1]
    dev = ids.device
    cols = (torch.arange(width, device=dev) + shifts[..., None]) % width
    values = {}
    for k, tensor in data.items():
        if k == "centers":
            values[k] = tensor[ids[:, None], order]
        elif k == "corr":
            anchor = torch.arange(views, device=dev)
            dst = anchor[:-1]
            neighbour = order[:, dst + (dst >= anchor[:, None]).long()]
            partner = neighbour - (neighbour > order[..., None]).long()
            # Index neighbouring columns in the *original* frame. Target-view roll
            # cancels out of the physical correspondence in a precomputed volume.
            x = tensor[ids[:, None, None, None], order[:, :, None, None],
                       cols[..., None], :, partner[:, :, None, :], :]
            values[k] = x.transpose(3, 4).half()/127.
        else:
            values[k] = tensor[ids[:, None, None], order[..., None], cols]
    obs = {k: values[k] for k in (*inputs.old.INPUTS, "corr", "visual") if k in values}
    obs["grid"] = distances(dev)
    if train and "crossing" not in values:
        values["crossing"] = torch.full_like(obs["near"], float("nan"))
    return obs, dict(values, grid=obs["grid"])


def epoch_batches(count, seed, epoch, device, micro):
    """Each optimiser update covers 32 rooms, including mixed camera counts."""
    rnd = np.random.default_rng([seed, epoch])
    order = np.stack([rnd.permutation(4) for _ in range(count)])
    shifts = rnd.integers(0, 256, size=(count, 4))
    views = rnd.integers(2, 5, size=count)
    permutation = rnd.permutation(count)
    for pos in range(0, count, 32):
        group = permutation[pos:pos+32]
        chunks = []
        for v in (2, 3, 4):
            selected = group[views[group] == v]
            for start in range(0, len(selected), micro):
                ids = selected[start:start+micro]
                chunks.append(tuple(torch.as_tensor(x, device=device) for x in
                                    (ids, order[ids, :v], shifts[ids, :v])))
        yield len(group), chunks


@torch.no_grad()
def predict(model, data, views, micro):
    model.eval()
    dev = data["near"].device
    pred = []
    for ids in torch.arange(len(data["near"]), device=dev).split(micro):
        order = torch.arange(views, device=dev).expand(len(ids), -1)
        obs, _ = batch(data, ids, order, torch.zeros_like(order))
        pred.append(model(obs)["depth"].float())
    x = torch.cat(pred).cpu().numpy()
    if not np.isfinite(x).all():
        raise FloatingPointError("Non-finite predicted ranges")
    return x


def _fit(job):
    obs, depth = job
    return verify.geometry.fit_iou(obs, "T2", depth)


def validation(model, rooms, data, pool, micro):
    metrics = {}
    for v in (2, 4):
        depth = predict(model, data, v, micro)
        jobs = ((dict({k: r[k][:v] for k in inputs.old.OBSERVATIONS}, polygon=r["polygon"]), d)
                for r, d in zip(rooms.values(), depth))
        scores = np.asarray(list(pool.map(_fit, jobs, chunksize=3)))
        metrics[str(v)] = dict(count=int(np.isfinite(scores).sum()), iou=float(np.nanmean(scores)))
    metrics["score"] = sum(metrics[str(v)]["iou"] for v in (2, 4)) / 2
    metrics["eligible"] = all(metrics[str(v)]["count"] == len(rooms) for v in (2, 4))
    return metrics


def _checkpoint(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def fingerprint(data):
    h = hashlib.sha256()
    for k, value in sorted(data.items()):
        h.update(k.encode())
        for chunk in value.split(32):
            h.update(chunk.cpu().numpy().tobytes())
    return h.hexdigest()


def train_epoch(model, opt, scaler, train, arm, seed, epoch, micro, device):
    model.train()
    losses = {}
    n = len(train["near"])
    for size, chunks in epoch_batches(n, seed, epoch, device, micro):
        opt.zero_grad(set_to_none=True)
        for ids, order, shifts in chunks:
            obs, targets = batch(train, ids, order, shifts, train=True)
            if arm in ("Z4", "Z5", "Z6"):
                targets["states"] = layout_rays.view_states(obs, targets)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                output = model(obs)
            terms = model.loss({**targets}, {k: v.float() for k, v in output.items()}) if arm == "Z0" else model.loss(output, targets)
            scaler.scale(terms["total"] * (len(ids)/size)).backward()
            for key, val in terms.items():
                losses[key] = losses.get(key, 0.) + val.detach() * len(ids)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        scaler.step(opt)
        scaler.update()
    result = {k: float(v/n) for k, v in losses.items()}
    if not all(map(math.isfinite, result.values())):
        raise FloatingPointError(result)
    return result


def fit(root, cache, arm, seed, epochs, device, pool, micro, limit=None):
    folder = root / f"{arm}_{seed}"
    folder.mkdir(exist_ok=True, parents=True)
    contract_path, last = folder/"contract.json", folder/"last.pt"
    names = [Path(__file__), Path(layout_rays.__file__), Path(verify.__file__),
             inputs.old.HERE/"model.py", inputs.old.HERE/"geometry.py", Path(inputs.__file__)]
    if arm != "Z0":
        names.append(Path(__file__).parents[1]/"models/layout_termination.py")
    spec = dict(arm=arm, seed=seed, epochs=epochs, micro=micro, batch_size=32, device=device,
                hardware=torch.cuda.get_device_name() if device=="cuda" else "cpu",
                torch=str(torch.__version__), limit=limit, manifest=inputs.digest(inputs.old.ROOT/"manifest.json"),
                sources={p.name:inputs.digest(p) for p in names}, selection="two_four_mean_single_fit")
    if (folder/"complete.json").exists():
        prev = inputs.read(contract_path)
        complete = inputs.read(folder/"complete.json")
        if any(prev[k]!=v for k,v in spec.items()) or complete["sha256"] != inputs.digest(folder/"best.pt"):
            raise ValueError("Changed completed experiment " + str(folder))
        return complete
    torch.manual_seed(seed)
    print("Loading", folder, spec["hardware"], flush=True)
    _, train = dataset("train", arm, cache, device, limit)
    rooms, val = dataset("selection", arm, cache, device, limit)
    spec.update(train=fingerprint(train), val=fingerprint(val), n_train=len(train["near"]), n_val=len(rooms))
    if contract_path.exists() and inputs.read(contract_path) != spec:
        raise ValueError("Changed experiment " + str(folder))
    inputs.save(contract_path, spec)
    model = network(arm).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=device=="cuda")
    history, best, best_epoch = [], -math.inf, 0
    if last.exists():
        checkpoint = torch.load(last, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        opt.load_state_dict(checkpoint["opt"])
        scaler.load_state_dict(checkpoint["scaler"])
        history, best, best_epoch = checkpoint["history"], checkpoint["best"], checkpoint["best_epoch"]
        torch.set_rng_state(checkpoint["cpu_rng"])
        if device=="cuda":
            torch.cuda.set_rng_state(checkpoint["gpu_rng"])
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(len(history)+1, epochs+1):
        start = time.monotonic()
        lr = 3e-4 * (epoch/3 if epoch <= 3 else .5*(1+math.cos(math.pi*(epoch-3)/(epochs-2))))
        opt.param_groups[0]["lr"] = lr
        losses = train_epoch(model, opt, scaler, train, arm, seed, epoch, micro, device)
        middle = time.monotonic()
        val_metrics = validation(model, rooms, val, pool, micro*2)
        if val_metrics["eligible"] and val_metrics["score"] > best:
            best, best_epoch = val_metrics["score"], epoch
            _checkpoint(folder/"best.pt", dict(model=model.state_dict(), epoch=epoch, score=best))
        row = dict(epoch=epoch, lr=lr, losses=losses, val=val_metrics, best=best if best_epoch else None,
                   best_epoch=best_epoch, train_s=middle-start, val_s=time.monotonic()-middle,
                   peak_mib=torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else None,
                   scale=scaler.get_scale())
        history.append(row)
        _checkpoint(last, dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                              history=history, best=best, best_epoch=best_epoch, cpu_rng=torch.get_rng_state(),
                              gpu_rng=torch.cuda.get_rng_state() if device=="cuda" else None))
        inputs.save(folder/"history.json", history)
        inputs.save(root/"status.json", dict(stage="training", arm=arm, seed=seed, **row))
        print(arm, seed, row, flush=True)
    if not best_epoch:
        raise RuntimeError("No checkpoint with complete validation coverage")
    complete = dict(arm=arm, seed=seed, best_epoch=best_epoch, epochs=len(history),
                    best=best, sha256=inputs.digest(folder/"best.pt"),
                    parameters=sum(p.numel() for p in model.parameters()))
    inputs.save(folder/"complete.json", complete)
    return complete
