"""Freeze selected models, then score the same rooms and compute robustness controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from .common import (ARMS, HERE, INPUTS, OBSERVATIONS, ROOT, SEEDS, digest, experiment_name,
                     manifest, read_room, save_json, to_tensors)


CONTROLS = ("B0", "B1", "B2", "B3", "B4", "B5")
EXTRA = ("shift_123", "T4_123_labels10", "T4_123_labels25", "T4_123_labels50", "T4_123_visual")
MAIN = tuple(experiment_name(arm, seed) for seed in SEEDS for arm in ARMS)
STRESS = ("views2", "views3", "xy05", "xy10", "xy20", "yaw1", "yaw3", "yaw5")


def frozen_models(root, names):
    result = {}
    for name in names:
        folder = root / "models" / name
        record = json.loads((folder / "complete.json").read_text())
        contract = json.loads((folder / "contract.json").read_text())
        if (record["sha256"] != digest(folder / "best.pt")
                or contract["manifest"] != digest(root / "manifest.json")
                or contract["data_audit.json"] != digest(root / "data_audit.json")
                or any(digest(HERE / file) != checksum for file, checksum in contract["sources"].items())
                or record["train_rooms"] != 1722 or record["val_rooms"] != 210
                or contract["selection"] != "source_val_mean_iou"
                or contract["epochs"] != 60 or contract["batch_size"] != 32
                or experiment_name(contract["arm"], contract["seed"], contract["source_fraction"],
                                   bool(contract["visual_dim"])) != name):
            raise ValueError("Unverified or changed training contract: " + name)
        if contract["visual_dim"] and contract["visual_source.json"] != digest(root / "visual_source.json"):
            raise ValueError("Visual feature provenance mismatch")
        result[name] = record
    return result


def perturb(sample, uid, condition):
    """Transform pose inputs only. All arms use identical draws and fixed GT coordinates."""
    visual = ("visual",) if "visual" in sample else ()
    obs = {key: sample[key] for key in OBSERVATIONS + visual}
    if not condition:
        return obs
    if condition.startswith("views"):
        return {key: data[:int(condition[-1])] for key, data in obs.items()}
    seed = int.from_bytes(hashlib.sha256(("pose/" + uid).encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    n = len(obs["centers"])
    if condition.startswith("xy"):
        angle = rng.uniform(-np.pi, np.pi, size=n)
        shift = np.stack([np.cos(angle), np.sin(angle)], axis=-1) * int(condition[2:]) / 100.
        shift[0] = 0.
        obs["centers"] = obs["centers"] + shift
    elif condition.startswith("yaw"):
        angle = rng.choice([-1, 1], n) * np.deg2rad(int(condition[3:]))
        angle[0] = 0.
        c, s = np.cos(angle), np.sin(angle)
        rot = np.stack([c, s, -s, c], axis=-1).reshape(n, 2, 2)
        obs["rays"] = obs["rays"] @ rot
    else:
        raise ValueError("Unsupported perturbation")
    return obs


def load_model(root, name, device):
    import torch
    from .model import ContinuationModel

    checkpoint = torch.load(root / "models" / name / "best.pt", map_location="cpu")
    config = checkpoint["contract"]
    model = ContinuationModel(config["arm"], config["visual_dim"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def _evaluate_one(job):
    from .geometry import score, solve

    root, uid, sample, condition, arm, depth, weight = job
    obs = perturb(sample, uid, condition)
    reference = None
    if arm in ("B0", "B5"):
        record = json.loads((root / "references" / (uid + ".json")).read_text())
        if record["view_ids"] != sample["view_ids"].tolist():
            raise ValueError("Mismatched PolyLayout views: " + uid)
        reference = record[arm]
        stored = reference["prediction"]
        # The historical 3D score is from the actual mesh. Compute only the 2D
        # metrics here and restore that score after verifying footprint parity.
        prediction = dict(status=stored["status"], polygons=stored["polygons"],
                          seconds=stored.get("seconds"))
    else:
        prediction = solve(obs, arm, depth, weight)
    # All metrics, including the weak-visibility strata, use the original four cameras.
    metrics = score(prediction, sample)
    if reference is not None:
        saved = reference["metrics"]
        if (saved["iou2d"] is not None and (metrics["iou2d"] is None
                or abs(saved["iou2d"] - metrics["iou2d"]) > 1e-6)):
            raise ValueError("Historical footprint changed: " + uid)
        for key in ("iou3d", "mode3d", "score3d_error"):
            metrics[key] = saved.get(key)
    if arm in ("B1", "B2", "B3"):
        depth = obs["near" if arm == "B2" else "far"]
    mae = None
    if depth is not None:
        valid = sample["valid"][:len(depth)]
        if valid.any():
            mae = float(np.abs(depth - sample["gt"][:len(depth)])[valid].mean())
    return dict(uid=uid, view_ids=sample["view_ids"][:len(obs["rays"])].tolist(),
                polygons=prediction.get("polygons", []), solve_s=prediction.get("seconds"),
                status=prediction.get("status"), failure=prediction.get("reason"),
                primary_unseen=bool(sample["primary_unseen"]), depth_mae_m=mae, **metrics)


def evaluate_arm(root, name, rooms, pool, device, condition="", data_hash=None):
    from .train import predict

    path = root / "scores" / (name + ("_" + condition if condition else "") + ".json")
    checksum = "fixed" if name in CONTROLS else digest(root / "models" / name / "best.pt")
    contract = dict(model=checksum, dataset=data_hash, method=name, condition=condition,
                    evaluation=digest(Path(__file__)), geometry=digest(HERE / "geometry.py"))
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["contract"] == contract and [v["uid"] for v in saved["rows"]] == list(rooms):
            return saved
    arm = name.split("_")[0]
    start = time.perf_counter()
    if name in CONTROLS:
        predictions = [(None, None)] * len(rooms)
        inference = None
    else:
        model = load_model(root, name, device)
        samples = [perturb(s, uid, condition) for uid, s in rooms.items()]
        keys = INPUTS
        if model.visual_dim:
            keys += ("visual",)
            for obs, uid in zip(samples, rooms):
                obs["visual"] = np.load(root / "visual" / (uid + ".npy"), allow_pickle=False)
        data = to_tensors(samples, keys, device)
        started = time.perf_counter()
        depth, weight = predict(model, data, 32)
        inference = time.perf_counter() - started
        predictions = zip(depth, weight)
    jobs = ((root, uid, sample, condition, arm, depth, weight)
            for (uid, sample), (depth, weight) in zip(rooms.items(), predictions))
    rows = list(pool.map(_evaluate_one, jobs, chunksize=6))
    record = dict(contract=contract, rows=rows, wall_s=time.perf_counter()-start, network_s=inference)
    save_json(path, record)
    print(path.stem, "scored", sum(r["iou2d"] is not None for r in rows), "/", len(rows),
          "elapsed", round(record["wall_s"], 1), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--part", choices=("references", "controls", "main", "extra", "stress", "learned", "all"), default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    root = args.root
    groups = manifest(root)
    part = args.part
    # Commit the complete set of source-selected weights before scoring holdouts.
    required = MAIN + (EXTRA if part in ("extra", "learned", "all") else ())
    frozen = frozen_models(root, required)
    save_json(root / ("freeze_all.json" if len(required) > len(MAIN) else "freeze_main.json"), frozen)
    if args.device == "cuda":
        import torch
        torch.cuda.init()
    data_hash = digest(root / "data_audit.json")
    uids = groups["val"] + groups["target_train"] + groups["target_val"] + groups["test"]
    rooms = {uid: read_room(root, uid) for uid in uids}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for suite, names in (("controls", CONTROLS[1:5]), ("main", MAIN), ("extra", EXTRA)):
            if part in (suite, "learned", "all"):
                for name in names:
                    evaluate_arm(root, name, rooms, pool, args.device, data_hash=data_hash)
        if part in ("stress", "learned", "all"):
            for condition in STRESS:
                for name in ("B3", "T4_123"):
                    evaluate_arm(root, name, rooms, pool, args.device, condition, data_hash)
        if part in ("references", "all"):
            holdouts = {uid: rooms[uid] for uid in groups["target_train"] + groups["target_val"] + groups["test"]}
            hashes = hashlib.sha256(data_hash.encode())
            for uid in holdouts:
                hashes.update(digest(root / "references" / (uid + ".json")).encode())
            for name in ("B0", "B5"):
                evaluate_arm(root, name, holdouts, pool, args.device, data_hash=hashes.hexdigest())


if __name__ == "__main__":
    main()
