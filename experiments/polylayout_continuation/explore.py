"""Retrospective controls. Keep the original predictions and decision criteria intact."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing
from pathlib import Path

import numpy as np

from .common import HERE, ROOT, INPUTS, OBSERVATIONS, SEEDS, digest, manifest, read_room, save_json, to_tensors
from .evaluate import evaluate_arm, frozen_models, load_model
from .geometry import score, solve
from .report import arm_stats, paired_delta, room_average, SUBSETS
from .topology import reconsider


def _review(job):
    uid, sample, arm, depth, weight, original = job
    obs = {key: sample[key] for key in OBSERVATIONS}
    pred = solve(obs, arm, depth, weight)
    if pred["status"] != "ok" or not np.allclose(original["polygons"], pred["polygons"], atol=1e-6, rtol=0):
        raise ValueError("Cannot reproduce original rectangle " + uid)
    updated = reconsider(obs, arm, depth, weight, pred)
    review = updated["diagnostics"]["review"]
    if review["stride_offset"] is None:
        return dict(original, review=review)
    return dict(original, polygons=updated["polygons"], solve_s=updated["seconds"],
                review=review, **score(updated, sample))


def run(root, device, workers):
    from .decoupled import names
    from .train import predict
    import torch

    if device == "cuda":
        torch.cuda.init()
        torch.cuda.set_per_process_memory_fraction(1.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    groups = manifest(root)
    freeze = json.loads((root / "freeze_decoupled.json").read_text())
    if tuple(freeze) != names():
        raise ValueError("Run all decoupled seeds before evaluating")
    for name, seed in zip(names(), SEEDS):
        folder = root / "models" / name
        original = json.loads((root / f"models/T3_{seed}/contract.json").read_text())
        original["experiment"] = "exploratory_decoupled"
        original["sources"]["decoupled.py"] = digest(HERE / "decoupled.py")
        if (json.loads((folder / "contract.json").read_text()) != original
                or json.loads((folder / "complete.json").read_text()) != freeze[name]
                or freeze[name]["sha256"] != digest(folder / "best.pt")):
            raise ValueError("Decoupled model or training protocol changed " + name)
    main = [f"{k}_{s}" for k in ("T2", "T3", "T4") for s in SEEDS]
    frozen_models(root, main)
    uids = groups["val"] + groups["target_train"] + groups["target_val"] + groups["test"]
    rooms = {uid: read_room(root, uid) for uid in uids}
    batch = to_tensors(list(rooms.values()), INPUTS, device)
    out = root / "explore"
    runs = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for name in ["B3"] + main + list(names()):
            # The additional output affects only the training loss. Inference uses the
            # exact same range and unit-weight tensors as the frozen T3 implementation.
            record = evaluate_arm(root, name, rooms, pool, device, data_hash=digest(root / "data_audit.json"))
            original = {row["uid"]: row for row in record["rows"]}
            if not all(row["score_status"] == "ok" for row in original.values()):
                raise ValueError("Incomplete original predictions " + name)
            rect = [uid for uid in uids if len(original[uid]["polygons"][0]) == 4]
            reviewed = dict(original)
            if rect:
                sample = [rooms[u] for u in rect]
                if name == "B3":
                    depths = np.stack([s["far"] for s in sample])
                    weights = np.ones_like(depths)
                else:
                    set_rect = set(rect)
                    indices = [i for i, uid in enumerate(uids) if uid in set_rect]
                    d, w = predict(load_model(root, name, device), batch, 32)
                    depths, weights = d[indices], w[indices]
                jobs = ((u, rooms[u], name.split("_")[0], d, w, original[u])
                        for u, d, w in zip(rect, depths, weights))
                for row in pool.map(_review, jobs, chunksize=4):
                    reviewed[row["uid"]] = row
            print(name, "rectangles", len(rect), "changed", sum(changed(r) for r in reviewed.values()), flush=True)
            save_json(out / (name + ".json"), {u: reviewed[u] for u in rect})
            runs[name] = original
            runs[name + "_review"] = reviewed

    groups["primary_unseen"] = [u for u in groups["test"] if runs["B3"][u]["primary_unseen"]]
    keys = ["B3", "T2", "T3", "T4", "T3_decoupled"]
    for k in keys[1:]:
        for suffix in ("", "_review"):
            runs[k + suffix] = room_average([runs[f"{k}_{s}{suffix}"] for s in SEEDS])
    comparisons = [(k + "_review", k) for k in keys]
    for suffix in ("", "_review"):
        comparisons += [(k + suffix, b + suffix) for k, b in (
            ("T3_decoupled", "T2"), ("T3_decoupled", "T3"), ("T3", "T2"), ("T4", "T2"),
            ("T2", "B3"), ("T4", "B3"))]
    results = dict(protocol="retrospective, after inspecting the original test results", training=freeze,
                   sources={f: digest(HERE / f) for f in ("explore.py", "topology.py", "evaluate.py")},
                   strata={})
    for subset in SUBSETS:
        ids = groups[subset]
        paired = {a + "-" + b: {k: paired_delta(runs[a], runs[b], ids, k)
                                 for k in ("iou2d", "weak_wall_recall", "boundary_f1")}
                  for a, b in comparisons}
        arms = {k: arm_stats(run, ids) for k, run in runs.items()}
        results["strata"][subset] = dict(arms=arms, paired=paired)
    save_json(out / "summary.json", results)
    with (out / "target_rooms.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["uid", "method", "seed", "original_vertices", "original_iou", "reviewed_vertices",
                         "reviewed_iou", "depth_mae_m", "stride_offset"])
        for uid in groups["target_test"]:
            for name in ["B3"] + main + list(names()):
                orig, alt = runs[name][uid], runs[name+"_review"][uid]
                arm, _, seed = name.rpartition("_")
                writer.writerow([uid, arm or name, seed if arm else "", len(orig["polygons"][0]), orig["iou2d"],
                                 len(alt["polygons"][0]), alt["iou2d"], orig["depth_mae_m"],
                                 alt.get("review", {}).get("stride_offset")])


def changed(row):
    return row.get("review", {}).get("stride_offset") is not None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.root, args.device, args.workers)
