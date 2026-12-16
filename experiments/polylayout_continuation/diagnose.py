"""Source-only diagnostic: distinguish boundary labels from final metric depth quality."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .common import ARMS, INPUTS, ROOT, SEEDS, indexed, manifest, read_room, save_json, to_tensors
from .evaluate import frozen_models, load_model


def measure(depth, gt, masks, prob=None):
    output = {}
    for k, mask in masks.items():
        error = np.abs(depth-gt)[mask]
        output[k] = {"n": int(mask.sum()), "mae_m": float(error.mean()) if error.size else None,
                     "within_25cm": float((error <= .25).mean()) if error.size else None}
    if prob is not None:
        positive, negative = masks["through"], masks["solid"]
        tp = int(((prob >= .5) & positive).sum())
        fp = int(((prob >= .5) & negative).sum())
        fn = int(((prob < .5) & positive).sum())
        output["auxiliary"] = dict(tp=tp, fp=fp, fn=fn, threshold=.5,
                                   precision=tp/(tp+fp) if tp+fp else None,
                                   recall=tp/(tp+fn) if tp+fn else None)
    return output


@torch.no_grad()
def diagnose(root, device, seeds):
    uids = manifest(root)["val"]
    frozen = frozen_models(root, [f"{arm}_{seed}" for seed in seeds for arm in ARMS])
    keys = INPUTS + ("valid", "gt", "continuation", "weak")
    samples = [read_room(root, uid, keys) for uid in uids]
    arrays = {k: np.stack([s[k] for s in samples]) for k in keys}
    masks = dict(valid=arrays["valid"], through=arrays["continuation"] == 1,
                 solid=arrays["continuation"] == 0, weak=arrays["weak"])
    batch = to_tensors(samples, INPUTS, device)
    results = {"B3": measure(arrays["far"], arrays["gt"], masks, arrays["prob"])}
    for name in frozen:
        model = load_model(root, name, device)
        pred = [model(indexed(batch, slice(i, i+32))) for i in range(0, len(uids), 32)]
        depth = torch.cat([p["depth"] for p in pred]).cpu().numpy()
        q = torch.cat([p["q"] for p in pred]).cpu().numpy()
        results[name] = measure(depth, arrays["gt"], masks, q)
        print(name, "through MAE", round(results[name]["through"]["mae_m"], 4),
              "weak MAE", round(results[name]["weak"]["mae_m"], 4), flush=True)
    save_json(root / ("rays_source.json" if len(seeds) == 3 else "rays_pilot.json"),
              dict(split="source_val", rooms=len(uids), micro_average="valid projected rays",
                   target="paired virtual interface crossing, not physical door visibility",
                   B3_probability="frozen 1D opening score", results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    diagnose(args.root, args.device, [123] if args.pilot else SEEDS)
