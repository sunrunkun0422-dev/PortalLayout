"""Recompute the frozen 128-D opening-head context for the four selected RGBs."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

from .common import ROOT, digest, manifest, read_room, save_json


SOURCE = ("train", "val")
EVALUATION = ("test", "target_val", "target_train")
SHAPE = (4, 256, 128)
DEPTH_TOLERANCE_M = 1e-4
PROBABILITY_TOLERANCE = 1e-5


def _memory_check():
    result = subprocess.check_output([
        "nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"
    ], text=True)
    if int(result.strip()) < 9 * 1024:
        raise RuntimeError("Visual extraction deferred: less than 9 GiB free on GPU 0")


def _selected(root, groups, splits, dataset, frontend):
    """Revisit only the selected station IDs. No labels enter the RGB worker."""
    with (dataset.MANIFEST / "room_index.jsonl").open() as stream:
        index = {row["uid"]: row for row in map(json.loads, stream)}
    with (dataset.MANIFEST / "all_rooms.jsonl").open("rb") as stream:
        for split in splits:
            for uid in groups[split]:
                ref = index[uid]
                stream.seek(ref["offset"])
                room = json.loads(stream.read(ref["length"]))
                if room["uid"] != uid:
                    raise ValueError("Invalid station index: " + uid)
                cached = read_room(root, uid, ("view_ids", "centers", "rays", "near", "far", "prob"))
                by_id = {v["id"]: v for v in dataset._views(room)}
                views = [by_id[pid] for pid in cached["view_ids"]]
                centers = [v["center"] for v in views]
                directions = [frontend.world_rays(256, v["rotation"]) for v in views]
                if not (np.allclose(cached["centers"], centers, atol=1e-8, rtol=0)
                        and np.allclose(cached["rays"], directions, atol=1e-8, rtol=0)):
                    raise ValueError("Station geometry differs from the prepared observations: " + uid)
                yield split, uid, views, cached


def _decode(view):
    with Image.open(view["image_path"]) as image:
        resized = image.convert("RGB").resize((1024, 512), getattr(Image, "Resampling", Image).BICUBIC)
        rgb = np.asarray(resized, dtype=np.float32) / 255.
    return rgb.transpose(2, 0, 1).copy()


def _prefetch(items):
    with ThreadPoolExecutor(max_workers=4) as pool:
        queue = deque()
        for item in items:
            futures = [pool.submit(_decode, view) for view in item[2]]
            queue.append((item, futures))
            if len(queue) >= 4:
                yield queue.popleft()
        yield from queue


def _extract(model, head, views, futures):
    import torch
    from portallayout.models.cross_scene_matcher import resolve_enclosed_extended_depth

    features, ranges, probabilities = [], [], []

    def capture(_module, inputs):
        # The final linear convolution consumes GELU(context(...)).
        features.append(inputs[0].transpose(1, 2).half())

    handle = head.output.register_forward_pre_hook(capture)
    try:
        with torch.inference_mode():
            for view, future in zip(views, futures):
                image = torch.from_numpy(future.result()).unsqueeze(0).cuda()
                output = model(image, return_features=True)
                near, far = resolve_enclosed_extended_depth(output, "extended_first")
                prediction = head(output["layout_feature"], near, far)
                probabilities.append(prediction["opening_probability"])
                ranges.append(torch.stack((near, far), 1).abs().clamp_min(1e-3) * view["camera_height_m"])
            return (torch.cat(features).cpu().numpy(), torch.cat(ranges).cpu().numpy(),
                    torch.cat(probabilities).cpu().numpy())
    finally:
        handle.remove()


def _validate(uid, cached, features, ranges, probabilities):
    if features.shape != SHAPE or features.dtype != np.float16 or not np.isfinite(features).all():
        raise ValueError("Invalid visual context: " + uid)
    depth = np.stack((cached["near"], cached["far"]), axis=1)
    depth_error = float(np.abs(ranges - depth).max())
    probability_error = float(np.abs(probabilities - cached["prob"]).max())
    if not (depth_error <= DEPTH_TOLERANCE_M and probability_error <= PROBABILITY_TOLERANCE):
        raise ValueError(f"Frozen RGB output mismatch {uid}: depth={depth_error} prob={probability_error}")
    return depth_error, probability_error


def _store(path, features):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        np.save(stream, features, allow_pickle=False)
    os.replace(stream.name, path)


def _pending(root, items, previous, observe):
    for split, uid, views, cached in items:
        identity = hashlib.sha256(observe.view_key(views).encode())
        for field in ("near", "far", "prob"):
            identity.update(cached[field].tobytes())
        fingerprint = identity.hexdigest()
        path = root / "visual" / (uid + ".npy")
        if uid in previous:
            record = previous[uid]
            if (record["inputs"] != fingerprint or not path.exists()
                    or record["sha256"] != digest(path)):
                raise ValueError("Previous feature source changed: " + uid)
            continue
        yield split, uid, views, cached, fingerprint, path


def prepare(root, source_only=False):
    _memory_check()
    import torch
    torch.cuda.init()
    torch.cuda.set_per_process_memory_fraction((2 * 1024**3) / torch.cuda.get_device_properties(0).total_memory)
    from experiments.polylayout_four_view import dataset, frontend, observe

    groups = manifest(root)
    audit = json.loads((root / "data_audit.json").read_text())
    contract = dict(frontend=observe.observation_contract("cuda"), weights=frontend.CHECKPOINT_SHA256,
                    extractor=digest(Path(__file__)), feature="OpeningSignalHead.output.input",
                    shape=list(SHAPE), dtype="float16", depth_tolerance_m=DEPTH_TOLERANCE_M,
                    probability_tolerance=PROBABILITY_TOLERANCE)
    if any(contract[k] != audit["inputs"][k] for k in ("frontend", "weights")):
        raise ValueError("Frozen observation source does not match data preparation")
    journal = root / "visual_progress.jsonl"
    records = {}
    if journal.exists():
        with journal.open() as stream:
            if json.loads(next(stream)) != contract:
                raise ValueError("Incompatible visual feature source")
            for line in stream:
                record = json.loads(line)
                records[record["uid"]] = record
    else:
        with journal.open("x") as stream:
            print(json.dumps(contract), file=stream)
    model, head = frontend._models("cuda")
    start = time.monotonic()
    initial = len(records)
    with journal.open("a") as stream:
        for splits in ([SOURCE] if source_only else [SOURCE, EVALUATION]):
            items = _selected(root, groups, splits, dataset, frontend)
            for item, futures in _prefetch(_pending(root, items, records, observe)):
                split, uid, views, cached, fingerprint, path = item
                features, depths, probabilities = _extract(model, head, views, futures)
                errors = _validate(uid, cached, features, depths, probabilities)
                _store(path, features)
                record = dict(uid=uid, inputs=fingerprint, sha256=digest(path),
                              depth_error_m=errors[0], probability_error=errors[1])
                records[uid] = record
                print(json.dumps(record), file=stream, flush=True)
                count = len(records) - initial
                if count == 1 or count % 50 == 0:
                    elapsed = time.monotonic() - start
                    peak = torch.cuda.max_memory_reserved() // (1024**2)
                    print(f"{split} {len(records)} rooms, {count / elapsed:.2f} rooms/s, "
                          f"peak {peak} MiB, latest errors {errors}", flush=True)
            uids = [uid for name in splits for uid in groups[name]]
            subset = [records[uid] for uid in uids]
            result = dict(contract=contract, rooms=subset, counts={k: len(groups[k]) for k in splits})
            filename = "visual_source.json" if splits == SOURCE else "visual_evaluation.json"
            save_json(root / filename, result)
            print(filename, len(subset), "rooms, max |depth| error", max(r["depth_error_m"] for r in subset),
                  "max probability error", max(r["probability_error"] for r in subset), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source-only", action="store_true")
    args = parser.parse_args()
    prepare(args.root, args.source_only)
