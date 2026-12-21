"""Predict from frozen observations, then score the persisted depth arrays."""
from pathlib import Path

import numpy as np
import torch

from portallayout.continuation import inputs, layout_runner as runner, module_study, verify
from portallayout.evaluation import stanford_portal as stanford, wall_transfer_score as scoring


def _checkpoint(root, arm, seed, limit):
    name = f"{arm}_{seed}"
    if arm == "T2":
        folder = inputs.old.ROOT / "models" / name
        done = stanford.evaluate.frozen_models(inputs.old.ROOT, [name])[name]
        return folder, done, inputs.read(folder / "contract.json")
    folder = root / name
    done = inputs.read(folder / "complete.json")
    spec = inputs.read(folder / "contract.json")
    if (any(r["arm"] != arm or r["seed"] != seed for r in (done, spec))
            or done["epochs"] != spec["epochs"]
            or inputs.digest(folder / "best.pt") != done["sha256"]
            or spec["manifest"] != inputs.digest(inputs.old.ROOT / "manifest.json")):
        raise ValueError(f"Changed training contract or checkpoint for {name}")
    if spec["limit"] is not None and (limit is None or limit > spec["n_val"]):
        raise ValueError(f"Preview checkpoint {name} requires --limit <= {spec['n_val']}")
    for path in (Path(runner.__file__), inputs.old.HERE / "model.py",
                 Path(__file__).parents[1] / "models/layout_termination.py"):
        if path.name in spec["sources"] and inputs.digest(path) != spec["sources"][path.name]:
            raise ValueError(f"Training and evaluation sources differ for {path}")
    return folder, done, spec


def _observations(split, arm, cache, device, limit):
    """Never request polygons, structural labels or ray targets for inference."""
    old = inputs.old
    if split == "stanford":
        rooms = runner.stanford_observations()
    else:
        rooms = {uid: old.read_room(old.ROOT, uid, (*old.INPUTS, "view_ids"))
                 for uid in inputs.groups()[split][:limit]}
    data = old.to_tensors(list(rooms.values()), old.INPUTS, device)
    if arm not in ("T2", "Z0", "Z1"):
        mode = arm if arm in ("shift", "narrow") else "wide"
        keys = ("visual",) if arm == "Z2" else ("visual", "corr")
        for i, (uid, room) in enumerate(rooms.items()):
            with np.load(cache / mode / (uid + ".npz"), allow_pickle=False) as features:
                if not np.array_equal(features["view_ids"], room["view_ids"]):
                    raise ValueError(f"Visual cache view order changed for {uid}")
                for key in keys:
                    value = torch.from_numpy(features[key])
                    if not i:
                        data[key] = torch.empty((len(rooms), *value.shape), dtype=value.dtype, device=device)
                    data[key][i].copy_(value)
    return {uid: room["view_ids"].tolist() for uid, room in rooms.items()}, data


def _sources():
    paths = [Path(m.__file__) for m in (inputs, inputs.old, runner, scoring, scoring.geometry,
                                        module_study, verify, verify.geometry, stanford, stanford.radial)]
    paths.extend([Path(__file__), inputs.old.HERE / "model.py"])
    return {str(p.relative_to(inputs.dataset.PROJECT)): inputs.digest(p) for p in paths}


def _score_inputs(split, ids):
    if split == "stanford":
        return dict(labels=inputs.digest(scoring.geometry.STANFORD),
                    contract=inputs.digest(stanford.OUT / "contract.json"),
                    observations=[inputs.digest(stanford.OUT / "observations" / f"{i:03d}.npz")
                                  for i in range(0, len(ids), 2)])
    return {uid: inputs.digest(inputs.old.ROOT / "rooms" / (uid + ".npz")) for uid in ids}


def _persist(folder, key, spec, predict):
    path = folder / "depths" / (key + ".npz")
    meta = folder / "meta" / (key + ".json")
    if meta.exists():
        record = inputs.read(meta)
        if record["contract"] != spec or inputs.digest(path) != record["depth_sha256"]:
            raise ValueError(f"Prediction contract or file changed for {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **dict(zip(spec["ids"], predict())))
        tmp.replace(path)
        record = dict(contract=spec, depth_sha256=inputs.digest(path))
        inputs.save(meta, record)
    return path, meta, record


def _score(folder, key, split, views, ids, paths, pool):
    path, meta, record = paths
    output = folder / (key + ".json")
    evidence = _score_inputs(split, ids)
    if "score_sha256" in record:
        if record["score_inputs"] != evidence or inputs.digest(output) != record["score_sha256"]:
            raise ValueError(f"Score inputs or output changed for {output}")
        print("Reused", output, flush=True)
        return
    with np.load(path, allow_pickle=False) as saved:
        depths = dict(saved)
    rows = scoring.score_depths(split, views, depths, pool)
    inputs.save(output, rows)
    record.update(score_sha256=inputs.digest(output), score_inputs=evidence)
    inputs.save(meta, record)
    print("Scored", output, len(rows), "failed", sum(row["failed"] for row in rows.values()), flush=True)


def evaluate(root, cache, out, arm, seed, splits, device, pool, limit=None):
    """Use the selected epoch of a completed run. T2 selected on both ZInD subsets."""
    folder, done, training = _checkpoint(root, arm, seed, limit)
    target = out / folder.name
    micro = 32 if arm == "T2" else training["micro"] * 2
    spec = dict(arm=arm, seed=seed, checkpoint=done, training_contract=inputs.digest(folder / "contract.json"),
                selection=training["selection"], selection_rooms=done["val_rooms"] if arm == "T2" else training["n_val"],
                device=device, micro=micro, torch=str(torch.__version__), limit=limit, sources=_sources())
    model = None

    def predict():
        nonlocal model
        if model is None:
            if arm == "T2":
                model = stanford.evaluate.load_model(inputs.old.ROOT, folder.name, device)
            else:
                model = runner.network(arm)
                model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu")["model"])
                model.to(device)
        return runner.predict(model, data, views, micro)

    jobs = []
    for split in (["selection"] if limit is not None else splits):
        ids, data = _observations(split, arm, cache, device, limit)
        fingerprint = runner.fingerprint(data)
        if (arm != "T2" and split == "selection" and len(ids) == training["n_val"]
                and fingerprint != training["val"]):
            raise ValueError("Selection observations changed since training")
        for views in ((2,) if split == "stanford" else (2, 4)):
            key = f"{split}_{views}"
            contract = dict(spec, split=split, views=views, observations=fingerprint,
                            ids={uid: names[:views] for uid, names in ids.items()})
            paths = _persist(target, key, contract, predict)
            jobs.append((key, split, views, ids, paths))
        del data
    # Finish all inference for this checkpoint before reading the evaluation labels.
    del model
    for job in jobs:
        _score(target, *job, pool)
