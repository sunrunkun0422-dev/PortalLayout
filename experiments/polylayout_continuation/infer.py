"""Run a frozen continuation model on four posed RGB panoramas, without labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .common import INPUTS, ROOT, save_json, to_tensors


def reconstruct(views, checkpoint, device="cuda", review_rectangles=False):
    if len(views) != 4:
        raise ValueError("Supply four panoramic RGB observations of one complete room")
    public = [{k: v[k] for k in ("image_path", "center", "rotation", "camera_height_m")} for v in views]
    if len({tuple(x["center"]) for x in public}) != 4:
        raise ValueError("Four distinct camera centers are required")
    if device == "cuda":
        torch.cuda.init()
    from experiments.polylayout_four_view import frontend
    from .data import _inputs
    from .geometry import solve
    from .model import ContinuationModel
    from .train import predict

    saved = torch.load(checkpoint, map_location="cpu")
    config = saved["contract"]
    model = ContinuationModel(config["arm"], config["visual_dim"])
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    features = []
    handle = None
    if config["visual_dim"]:
        _, head = frontend._models(device)
        def capture(_module, inputs):
            features.append(inputs[0].transpose(1, 2).half().cpu().numpy())
        handle = head.output.register_forward_pre_hook(capture)
    try:
        obs = frontend.predict(public, device)
    finally:
        if handle is not None:
            handle.remove()
    sample = _inputs([dict(v, id=str(i)) for i, v in enumerate(public)], obs)
    if config["visual_dim"]:
        sample["visual"] = np.concatenate(features)
    batch = to_tensors([sample], INPUTS + (("visual",) if features else ()), device)
    depth, weight = predict(model, batch, 1)
    result = solve(sample, config["arm"], depth[0], weight[0])
    if review_rectangles:
        from .topology import reconsider
        result = reconsider(sample, config["arm"], depth[0], weight[0], result)
    result.update(visual_dim=config["visual_dim"], review_rectangles=review_rectangles,
                  experiment=config.get("experiment", "first"))
    result.update(arm=config["arm"], seed=config["seed"], epoch=saved["row"]["epoch"],
                  world="metric XY", mean_weight=float(np.mean(weight)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", type=Path, help="JSON list of image_path, center, rotation, camera_height_m")
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/T4_123/best.pt")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--review-rectangles", action="store_true", help="Exploratory topology check")
    args = parser.parse_args()
    views = json.loads(args.views.read_text())
    for item in views:
        item["image_path"] = str(args.views.parent / item["image_path"])
    result = reconstruct(views, args.checkpoint, args.device, args.review_rectangles)
    save_json(args.output, result)
    if result["status"] != "ok":
        raise RuntimeError(result.get("reason", "Geometry fit failed"))


if __name__ == "__main__":
    main()
