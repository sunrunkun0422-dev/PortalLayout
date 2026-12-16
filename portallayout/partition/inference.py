"""Blind partition inference and post-hoc scoring. No proposal preselection."""
import numpy as np
import torch
from shapely.geometry import Polygon

from portallayout.continuation import inputs, reprojection, scoring
from portallayout.continuation.inputs import digest, read
from portallayout.partition import data, metrics, reconstruction as backend, training


ARMS = ("geometry", "visual", "boundary", "implicit", "joint", "direct", "weak", "shifted")


def observation(root, mode, uid, seed):
    with np.load(root / "cache" / mode / (uid + ".npz"), allow_pickle=False) as sample:
        return backend.observation(sample, seed)


def dataset_verified(root, uids, seed, mode):
    cache = root / "cache"
    records = {}
    for stage in ("source", "weak", "evaluation", "floor"):
        index = cache / (stage + ".json")
        if index.exists():
            records.update(read(index))
    for uid in uids:
        name = mode + "/" + uid
        if records[uid]["files"][name] != digest(cache / (name + ".npz")):
            raise ValueError("Evaluation cache changed " + name)
    return data.PartitionDataset(cache, uids, None, mode, seed)


def predict(model, batch, shifted=False):
    observed = training.public(batch)
    if shifted:
        # Alter only the explicitly supplied opening azimuth. Other inputs,
        # even the implicit opening features, are identical.
        observed["opening"] = observed["opening"].roll(64, dims=2)
    return model(observed)


def decode(output, batch):
    camera = output["camera"].float().softmax(-1).cpu().numpy()
    maps = output["region"].float().sigmoid().cpu().numpy()
    endpoints = output["endpoints"].float().cpu().numpy()
    if not all(np.isfinite(x).all() for x in (camera, maps, endpoints)):
        raise FloatingPointError("Non-finite partition prediction")
    for i, ids in enumerate(batch["view_ids"]):
        probs = camera[i, :len(ids)]
        best = maps[i].max(0)
        mask = np.where(best > .5, maps[i].argmax(0) + 1, 0).astype(np.uint8)
        areas = [int((mask == k).sum()) for k in (1, 2)]
        yield dict(view_ids=ids, membership=probs.argmax(1).tolist(), probabilities=probs.tolist(),
                   confidence=float(output["confidence"][i]), feasible=float(output["feasible"][i]),
                   endpoints=endpoints[i].tolist(), pixels=areas,
                   mask_confidence=float(best[mask > 0].mean()) if any(areas) else 0.,
                   origin=batch["origin"][i].tolist(), span=float(batch["span"][i])), mask


@torch.no_grad()
def predict_rooms(root, uids, seed, mode, arms, device, folder=None, fold=None, score_ids=()):
    ds = dataset_verified(root, uids, seed, mode)
    models = {key: training.load(training.path(root, key, seed, fold), device)
              for key in sorted(set("joint" if a == "shifted" else a for a in arms))}
    predictions = {}
    for start in range(0, len(ds), 12):
        group = [ds[i] for i in range(start, min(start + 12, len(ds)))]
        batch = training.move(data.collate(group), device)
        outputs = {arm: predict(models["joint" if arm == "shifted" else arm], batch, arm == "shifted")
                   for arm in arms}
        records = {u: dict(predictions={}, partitions={}) for u in batch["uid"]}
        for arm, output in outputs.items():
            for uid, (pred, mask) in zip(batch["uid"], decode(output, batch)):
                records[uid]["predictions"][arm] = pred
                if folder is not None:
                    target = folder / arm / (uid + ".npz")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(target, mask=mask, origin=pred["origin"], span=pred["span"])
        # Ground truth enters only once all predictions in this batch exist.
        indices = [i for i, uid in enumerate(batch["uid"]) if uid in score_ids]
        if indices:
            ids = [batch["uid"][i] for i in indices]
            labels = data.rooms(ids)
            truth = []
            for i in indices:
                item = group[i]
                gt = data.targets(labels[item["uid"]], item["view_ids"], item["origin"], item["span"])
                truth.append(dict(item, **gt))
            targets = training.move(data.collate(truth), device)
            for arm, output in outputs.items():
                sub = {k: v[indices] for k, v in output.items()}
                sub["camera"] = sub["camera"][:, :targets["valid"].shape[1]]
                values = metrics.scores(sub, targets)
                for i, uid in enumerate(ids):
                    records[uid]["partitions"][arm] = {k: float(v[i]) for k, v in values.items()}
        predictions.update(records)
    return predictions


def candidate(obs, seed, pred, refusion=False):
    if min(pred["pixels"]) == 0:
        return None, dict(status="rejected", reason="empty_region")
    return backend.split(obs, seed, pred["membership"], pred["endpoints"], refusion)


def descriptors(obs, whole, proposed, stats, pred):
    return backend.gain_features(obs, whole, proposed, stats, pred["membership"],
                                 pred["confidence"], pred["mask_confidence"])


def decide(polygon, stats, x, gate):
    """Conservative gain gate. Missing gains and infeasible calibration are explicit."""
    gain = backend.predict_gain(gate["model"], x)
    take = backend.should_split(gate["calibration"], gain) and polygon is not None
    reason = stats.get("reason")
    if not take and not reason:
        if gate["calibration"]["threshold"] is None:
            reason = "calibration_infeasible"
        else:
            reason = "missing_gain" if gain is None else "below_threshold"
    return (polygon if take else None), dict(stats, reason=reason, gain=gain,
                                            candidate_status=stats.get("status"),
                                            gate_applied=take,
                                            status="accepted" if take else "fallback")


def iou(p, truth):
    return None if p is None else float(p.intersection(truth).area / p.union(truth).area)


def gain_example(job):
    root, uid, mode, seed, pred = job
    obs = observation(root, mode, uid, seed)
    whole = backend.whole(obs, seed)
    proposed, stats = candidate(obs, seed, pred)
    x = descriptors(obs, whole, proposed, stats, pred)
    truth = Polygon(data.rooms([uid])[uid]["room_polygon"])
    y = None if x is None else iou(proposed, truth) - iou(whole, truth)
    return uid, dict(x=x, y=y, reason=stats["reason"], whole=iou(whole, truth),
                     split=iou(proposed, truth), prediction=pred)


def _quality(poly, truth, sample):
    result = dict(iou=iou(poly, truth), wkt=None if poly is None else poly.wkt,
                  extreme=None, retention=None, false_extension=None)
    if poly is not None and sample is not None:
        hits = np.minimum.reduce([reprojection.first_hits(sample, list(ring.coords)[:-1])
                                  for part in getattr(poly, "geoms", [poly])
                                  for ring in (part.exterior, *part.interiors)])
        if np.isfinite(hits[sample["valid"]]).all():
            result.update(scoring.ray_metrics(sample, hits))
    return result


def reconstruct(obs, seed, predictions, gate, full=True):
    """Predict without accessing room metadata. Gate variants use identical candidates."""
    if full:
        base, matched = backend.whole_pair(obs, seed)
    else:
        base, matched = backend.whole(obs, seed), None
    results = {"whole": (base, {})}
    if full:
        results["matched"] = (matched, {})
        results["distance"] = backend.split(obs, seed, backend.distance_groups(obs), None)
    for name, pred in predictions.items():
        p, info = candidate(obs, seed, pred)
        results[name] = p, info
        if name in ("direct", "weak", "joint") and gate is not None:
            x = descriptors(obs, base, p, info, pred)
            results[name + "_gate"] = decide(p, info, x, gate)
        if full and name == "joint":
            results["refusion"] = candidate(obs, seed, pred, refusion=True)
    return results


def room_job(job):
    root, uid, mode, seed, row, gate, full, rays = job
    obs = observation(root, mode, uid, seed)
    results = reconstruct(obs, seed, row["predictions"], gate, full)
    # Only scoring and the two clearly isolated Oracle rows can see ground truth.
    room = data.rooms([uid])[uid]
    truth = Polygon(room["room_polygon"])
    sample = inputs.load(uid, mode) if rays else None
    pred = next(iter(row["predictions"].values()))
    if sample is not None and sample["view_ids"].tolist() != pred["view_ids"]:
        raise RuntimeError("Mismatched scoring views " + uid)
    if full and row["partitions"]:
        target = data.targets(room, pred["view_ids"], np.array(pred["origin"]), pred["span"])
        for name, edge in (("oracle_camera", None), ("oracle_cut", target["endpoints"])):
            results[name] = backend.split(obs, seed, target["membership"], edge)
    scored, cache = {}, {}
    for name, (p, stats) in results.items():
        applied = p is not None and name not in ("whole", "matched")
        if p is None and name not in ("whole", "matched"):
            p = results["whole"][0]
        key = p.wkb if p is not None else None
        if key not in cache:
            cache[key] = _quality(p, truth, sample)
        scored[name] = dict(cache[key], applied=applied, reason=stats.get("reason"), diagnostics=stats)
    return uid, dict(row, methods=scored)
