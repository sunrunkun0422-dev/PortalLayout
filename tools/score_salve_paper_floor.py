"""Render and score a neutral candidate archive for one manifest floor."""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np
import torch


VERIFIER_MD5 = "9fcbb628bd5efffbdcc4ce55a9eb380d"


def file_digest(path, alg="sha256"):
    digest = hashlib.new(alg)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def render_inputs(house, floor, key, pose, inputs, depths):
    from salve.common.sim2 import Sim2
    from salve.utils.bev_rendering_utils import render_bev_pair

    i1, i2 = key[:2]
    c, s, tx, ty = pose
    sim = Sim2(np.array([[c, -s], [s, c]]), np.array([tx, ty]), 1.0)
    rgb1, rgb2 = inputs[i1], inputs[i2]
    cfg = SimpleNamespace(img_i1=str(rgb1), img_i2=str(rgb2), depth_i1=str(depths[i1]),
                          depth_i2=str(depths[i2]), scale=0.001, crop_ratio=80 / 512)
    decoded = []
    for z_range in ([0.5, float("inf")], [-float("inf"), -1.0]):
        cfg.crop_z_range = z_range
        first, second = render_bev_pair(cfg, house, floor, int(i1), int(i2), sim, is_semantics=False)
        if first is None or second is None:
            return None
        # Official zind_data sorts filenames lexicographically within each surface.
        for _, rgb in sorted([(rgb1.name, first), (rgb2.name, second)], key=lambda item: item[0]):
            encoded = io.BytesIO()
            imageio.imwrite(encoded, rgb, format="JPEG")
            decoded.append(imageio.imread(encoded.getvalue(), format="JPEG"))
    return decoded


def run(args):
    root = args.salve.resolve()
    hoho = root / "third_party/HoHoNet"
    sys.path[:0] = [str(root), str(hoho)]
    row, = [r for r in json.loads((args.candidates / "manifest.json").read_text())
            if (r["house"], r["floor"]) == (args.house, args.floor)]
    inputs = {int(Path(p).stem.rsplit("_", 1)[1]): args.raw / args.house / p for p in row["images"]}
    if len(inputs) != len(row["images"]):
        raise ValueError("Nonunique panorama IDs")
    if file_digest(args.verifier, "md5") != VERIFIER_MD5:
        raise ValueError("Incorrect 587-tour verifier")
    target = args.output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if args.engineering_depths:
        depth_dir = args.engineering_depths / args.house
        depth_source = "engineering_check"
        depth_sha256 = hashlib.sha256("".join(file_digest(depth_dir / (im.stem + ".depth.png"))
                                              for im in inputs.values()).encode()).hexdigest()
    else:
        from salve.utils.hohonet_inference import HOHONET_CONFIG_FPATH
        depth_source = "official_hohonet"
        depth_sha256 = file_digest(args.hohonet_checkpoint)
        # Each floor gets its own cache keyed by the actual checkpoint and RGB bytes.
        rgb_digest = hashlib.sha256("".join(file_digest(im) for im in inputs.values()).encode()).hexdigest()
        depth_dir = target.parent / "depth" / depth_sha256 / rgb_digest / args.house
        depth_dir.mkdir(parents=True, exist_ok=True)
        cache_ready = depth_dir / (args.floor + ".complete")
        if not cache_ready.exists():
            # Stage all PNGs first. An interrupted inference cannot publish a partial floor.
            with tempfile.TemporaryDirectory(dir=depth_dir) as temp:
                inp = args.raw.resolve() / args.house / "panos" / (args.floor + "_*.jpg")
                # Apply these options while the official YACS configuration is
                # mutable. Strict checkpoint loading restores the entire backbone.
                subprocess.run([sys.executable, str(hoho / "infer_depth.py"),
                                "--cfg", str(hoho / HOHONET_CONFIG_FPATH),
                                "--pth", str(args.hohonet_checkpoint.resolve()), "--out", temp, "--inp", str(inp),
                                "model.kwargs.backbone_config.kwargs.pretrained", "False",
                                "cuda", str(torch.cuda.is_available())], cwd=hoho, check=True)
                for im in inputs.values():
                    name = im.stem + ".depth.png"
                    (Path(temp) / name).replace(depth_dir / name)
            cache_ready.touch()
    from salve.models.early_fusion import EarlyFusionCEResnet
    from salve.train_utils import get_val_test_transform
    cfg = SimpleNamespace(modalities=["ceiling_rgb_texture", "floor_rgb_texture"],
                          resize_h=234, resize_w=234, train_h=224, train_w=224)
    torch.set_num_threads(args.cpu_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.nn.DataParallel(EarlyFusionCEResnet(152, False, 2, cfg))
    model.load_state_dict(torch.load(args.verifier, map_location="cpu")["state_dict"], strict=True)
    model.to(device).eval()
    transform = get_val_test_transform(cfg)
    blob = args.candidates / "candidates" / f"{args.house}_{args.floor}.npz"
    with np.load(blob) as data:
        keys, poses, candidate_sig = data["keys"], data["poses"], str(data["signature"])
    depths = {i: depth_dir / (im.stem + ".depth.png") for i, im in inputs.items()}
    sources = [Path(__file__), root / "salve/utils/bev_rendering_utils.py", root / "salve/train_utils.py"]
    score_sig = hashlib.sha256(("|".join([candidate_sig, VERIFIER_MD5, depth_source, depth_sha256,
        *(file_digest(p) for p in sources), *(file_digest(im) for im in inputs.values())])).encode()).hexdigest()
    scores = np.full(len(keys), np.nan, dtype=np.float32)
    # 0 = pending, 1 = scored, 2 = renderer returned an empty surface.
    status = np.zeros(len(keys), dtype=np.uint8)
    if target.is_file():
        with np.load(target) as old:
            if str(old["score_signature"]) != score_sig:
                raise ValueError("Existing score file belongs to a different run")
            scores[:], status[:] = old["positive_probability"], old["status"]
    def save():
        tmp = target.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, positive_probability=scores, status=status, score_signature=score_sig,
                                candidate_signature=candidate_sig, depth_source=depth_source, depth_sha256=depth_sha256,
                                verifier_md5=VERIFIER_MD5, house=args.house, floor=args.floor)
        tmp.replace(target)

    pending = np.flatnonzero(status == 0)
    with torch.inference_mode(), open(os.devnull, "w") as devnull:
        for batch in range(0, len(pending), args.batch_size):
            ids, tensors = [], []
            for idx in pending[batch:batch + args.batch_size]:
                with contextlib.redirect_stdout(devnull):
                    images = render_inputs(args.house, args.floor, keys[idx], poses[idx], inputs, depths)
                if images is None:
                    status[idx] = 2
                else:
                    ids.append(idx)
                    tensors.append(transform(*images))
            if ids:
                x = [torch.stack(group).to(device) for group in zip(*tensors)]
                prob = model(*x, None, None).softmax(dim=1)[:, 1].cpu().numpy()
                if not np.isfinite(prob).all():
                    raise ValueError("Nonfinite verifier outputs")
                scores[ids] = prob
                status[ids] = 1
            save()
    save()
    print(json.dumps(dict(house=args.house, floor=args.floor, depth_source=depth_source,
                          candidates=len(keys), scored=int((status == 1).sum()), empty_bev=int((status == 2).sum()))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--salve", type=Path, default=Path("../salve"))
    p.add_argument("--raw", type=Path, default=Path("../zind/data"))
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--house", required=True)
    p.add_argument("--floor", required=True)
    p.add_argument("--verifier", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--cpu-threads", type=int, default=2)
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument("--hohonet-checkpoint", type=Path, help="Original MP3D HarDNet ep60.pth")
    sources.add_argument("--engineering-depths", type=Path, help="Precomputed depths for explicitly tagged engineering checks")
    args = p.parse_args()
    if args.cpu_threads < 1 or args.batch_size < 1:
        p.error("batch size and CPU threads must be positive")
    run(args)


if __name__ == "__main__":
    main()
