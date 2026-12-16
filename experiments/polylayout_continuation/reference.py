"""Materialize frozen PolyLayout B0 and hard-partition B5 without model selection."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from experiments.polylayout_four_view import dataset, evaluation, polylayout_backend
from .common import ROOT, digest, manifest, read_room, save_json


STUDY = "1cede1f485361bf0146a65eb0c4cd3b86ff8ced69fd4f583cc65a7ac3ed2a15b"
BACKEND = "f7281e794b4bb9f75bde4c2b4d9be291ce81ddf0cb2f69910862fb94a1391485"
GROUPS = ("test", "target_val", "target_train")


def _old_record(root, case):
    from experiments.polylayout_four_view import observe

    uid, split = case["uid"], case["split"]
    path = observe.DEFAULT_RUN / "records" / STUDY / "natural" / split / (uid + ".json")
    previous = json.loads(path.read_text())
    sample = read_room(root, uid, keys=("view_ids", "centers"))
    if (previous["contract"] != STUDY or previous["protocol"] != "natural"
            or previous["uid"] != uid or previous["split"] != split
            or previous["view_ids"] != case["view_ids"] or previous["view_ids"] != sample["view_ids"].tolist()
            or previous["views_hash"] != observe.view_key(case["views"])
            or not np.array_equal(previous["centers"], sample["centers"])
            or previous.get("errors") or previous.get("failure")):
        raise ValueError("Stale or incomplete frozen observation for " + uid)
    return previous, digest(path)


def _cached_mesh(views, indices, cache):
    # The published worker keys each entry by actual RGB bytes, calibration and order.
    keys = [dict(rgb=digest(Path(views[i]["image_path"])),
                 **{key: views[i][key] for key in ("center", "rotation", "camera_height_m")})
            for i in indices]
    key = polylayout_backend._hash_json([BACKEND, 74, keys])
    path = cache / "predictions" / (key + ".json")
    if not path.is_file():
        return None
    pred = json.loads(path.read_text())
    if pred.get("contract") != BACKEND or pred.get("device") != "cuda" or pred["status"] != "ok":
        raise ValueError("Unexpected cache identity at " + str(path))
    return pred


def _wait_for_device():
    # Give the concurrent training process priority when other jobs consume VRAM.
    while True:
        free = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True)
        # A warm engine itself reserves ~8 GiB. Its next equal-sized forward
        # reuses these buffers. Avoid recycling it on each ordinary cache miss.
        warm = any(p.poll() is None for p in polylayout_backend._workers.values())
        if int(free.strip()) >= (3072 if warm else 10000):
            return
        polylayout_backend._shutdown()
        print("Waiting for GPU capacity", flush=True)
        time.sleep(15)


def _predictions(root, views, old):
    from experiments.polylayout_four_view import observe, run

    proposal = old["proposal"]
    groups = {"whole": list(range(4))}
    if proposal["groups"]:
        groups.update({str(i): sorted(indices) for i, indices in enumerate(proposal["groups"])})
    cache = root / "reference_cache"
    outputs = {}
    for name, indices in groups.items():
        for folder in (observe.DEFAULT_RUN / "poly_cache", cache):
            hit = _cached_mesh(views, indices, folder)
            if hit is not None:
                outputs[name] = hit
                break
    requested = {key: ids for key, ids in groups.items() if key not in outputs}
    if requested and "A" in old["solutions"] and "C_raw" in old["solutions"]:
        # Original metrics include exact Boolean mesh scores even if a local
        # mesh cache has since been evicted. Do not rerun a frozen test case.
        original = [dict(old["solutions"][key], seconds=old["backend_seconds"][key])
                    for key in ("A", "C_raw")]
        return original[0], original[1], False
    if requested:
        for attempt in range(3):
            _wait_for_device()
            result = polylayout_backend.estimate_groups(views, requested, cache, device="cuda", seed=74)
            errors = [p.get("reason", p["status"]) for p in result.values() if p["status"] != "ok"]
            if not errors:
                if any(p["contract"] != BACKEND or p["device"] != "cuda" for p in result.values()):
                    raise ValueError("PolyLayout upstream fingerprint changed")
                outputs.update(result)
                break
            polylayout_backend._shutdown()
            if attempt == 2:
                raise RuntimeError("PolyLayout inference failed: " + str(errors))
            time.sleep(10)
    whole = outputs["whole"]
    hard = run.combine([outputs[str(i)] for i in range(len(proposal["groups"]))]) if proposal["groups"] else whole
    return whole, hard, bool(requested)


def _reference(case, old, arm, prediction):
    # Prior overlays omitted the mesh, while the published 3D metric was taken
    # from that mesh. Verify the cache footprint before reusing those scores.
    if arm in old["solutions"]:
        if old["solutions"][arm]["polygons"] != prediction["polygons"]:
            raise ValueError("Cached mesh differs from the frozen study for " + case["uid"])
        metrics = old["metrics"][arm]
    else:
        metrics = evaluation.evaluate(prediction, case["truth"])
    if metrics["score_status"] != "ok" or (metrics["gt3d"] and metrics.get("iou3d") is None):
        raise RuntimeError("Reference scoring failed for " + case["uid"])
    return {"prediction": prediction, "metrics": metrics}


def _line_worker(root):
    """Run just the official RGB, projection, and DeepLSD preparation on CUDA."""
    backend = polylayout_backend
    d = backend._deps()
    if not d.torch.cuda.is_available() or backend._contract("cuda") != BACKEND:
        raise RuntimeError("DeepLSD or device contract mismatch")
    d.set_seed(1)
    cfg = d.OmegaConf.load(d.CONFIG)
    conf = d.OmegaConf.merge(dict(grayscale=False, crop=None, pad=None,
                                  max_num_line_segments=100, image_subpath="rgb",
                                  pose_subpath="pose"), cfg.data)
    lines = root / "reference_cache" / "lines"
    lines.mkdir(parents=True, exist_ok=True)
    task = json.load(sys.stdin)
    jobs, offset = task["views"], task["offset"]
    start = time.monotonic()
    for index, views in enumerate(jobs, 1):
        if (root / "freeze_all.json").exists():
            break
        with tempfile.TemporaryDirectory(prefix="continuation_lines_") as folder:
            folder = Path(folder)
            # Check one whole room against the already inferred reference before
            # publishing any arrays. File names include both RGB and model hashes.
            check = offset == 0 and index == 1
            out = folder / "proof" if check else lines
            out.mkdir(exist_ok=True)
            backend._prepare(d, conf, views, range(4), folder, out, BACKEND, 74)
            if check:
                arrays = sorted(out.glob("*.npy"))
                if not all((lines/a.name).exists() for a in arrays):
                    # A clean run has no earlier first-room cache to check.
                    with tempfile.TemporaryDirectory(prefix="continuation_verify_") as verify:
                        backend._prepare(d, conf, views, range(4), Path(verify), lines, BACKEND, 74)
                if len(arrays) != 16 or not all(digest(a) == digest(lines/a.name) for a in arrays):
                    raise RuntimeError("DeepLSD arrays differ from the previously inferred first room")
                print("Reproduced all 16 reference line arrays byte-for-byte", flush=True)
        status = dict(completed=offset+index, requested=task["total"],
                      batch_elapsed_s=time.monotonic()-start,
                      peak_mib=d.torch.cuda.max_memory_reserved() // 2**20, verified_arrays=16)
        save_json(root / "references/line_status.json", status)
        if index % 10 == 0 or index == len(jobs):
            print("Line cache", status, flush=True)


def _prefetch(root, groups, subsets):
    jobs = []
    for group in subsets:
        if group == "test":
            continue
        for case in dataset.iter_cases(group.split("_")[-1], seed=1, uids=groups[group]):
            _old_record(root, case)
            jobs.append([{k: v[k] for k in ("image_path", "center", "rotation", "camera_height_m")}
                         for v in case["views"]])
    if not jobs:
        return
    cmd = [str(polylayout_backend.POLY / ".venv/bin/python"), "-u", "-m",
           "experiments.polylayout_continuation.reference", "--root", str(root), "--line-worker"]
    # The upstream line extractor retains CPU allocations even after moving
    # on to another room. Bound its lifetime just like the full mesh worker.
    for offset in range(0, len(jobs), 6):
        if (root / "freeze_all.json").exists():
            break
        task = dict(views=jobs[offset:offset+6], offset=offset, total=len(jobs))
        subprocess.run(cmd, input=json.dumps(task), text=True, check=True)


def prepare(root, subsets, wait_for_freeze):
    from experiments.polylayout_four_view import run

    groups = manifest(root)
    if run.contracts("cuda", 1)[1] != STUDY:
        raise ValueError("Frozen four-view code, inputs or models changed")
    output = root / "references"
    if wait_for_freeze and not (root / "freeze_all.json").exists():
        _prefetch(root, groups, subsets)
        while not (root / "freeze_all.json").exists():
            time.sleep(15)
    for group in subsets:
        split = group.split("_")[-1]
        count = reused = fresh = 0
        for case in dataset.iter_cases(split, seed=1, uids=groups[group]):
            uid = case["uid"]
            old, record_hash = _old_record(root, case)
            out = output / (uid + ".json")
            metadata = dict(uid=uid, view_ids=case["view_ids"], views_hash=old["views_hash"],
                            study=STUDY, backend=BACKEND, previous_sha256=record_hash,
                            proposal=old["proposal"], cut_status=old["truth_status"])
            if out.exists():
                row = json.loads(out.read_text())
                if any(row.get(k) != v for k, v in metadata.items()):
                    raise ValueError("Existing baseline belongs to different inputs: " + uid)
                reused += 1
            else:
                baseline, hard, requested = _predictions(root, case["views"], old)
                fresh += requested
                whole = _reference(case, old, "A", baseline)
                if hard is baseline and "C_raw" not in old["solutions"]:
                    split_result = whole
                else:
                    split_result = _reference(case, old, "C_raw", hard)
                save_json(out, dict(metadata, B0=whole, B5=split_result))
            count += 1
            status = dict(group=group, expected=len(groups[group]), completed=count,
                          resumed=reused, inference_requests=fresh)
            save_json(output / ("status_" + group + ".json"), status)
            if count % 10 == 0 or count == len(groups[group]):
                print(status, flush=True)
        if count != len(groups[group]):
            raise RuntimeError("Incomplete reference input coverage for " + group)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--wait-for-freeze", action="store_true",
                        help="Precompute lines during training, start PolyLayout after freeze_all.json")
    parser.add_argument("--line-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.line_worker:
        _line_worker(args.root)
    else:
        prepare(args.root, args.groups, args.wait_for_freeze)
