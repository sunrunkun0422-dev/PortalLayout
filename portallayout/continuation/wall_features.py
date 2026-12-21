"""Frozen image features sampled at common world points along each layout ray."""
import csv
from collections import defaultdict
from functools import lru_cache
import io
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from portallayout.continuation import inputs
from portallayout.evaluation.benchmark_portal import ZIND, frontend, stanford


GRID = np.r_[.05 + .10*np.arange(10), 1 + .25*np.arange(60), 16 + .5*np.arange(10)]
OFFSETS = dict(wide=np.linspace(-1., 1., 5), narrow=np.linspace(-.1, .1, 5))
OFFSETS["shift"] = OFFSETS["wide"]
PROJECTION_SEED = 20261220


@lru_cache(maxsize=3)
def _index(split):
    index = defaultdict(list)
    with (ZIND / "index/observations.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["split"] == split and r["posed"] == "1":
                uid = "/".join((r["house"], r["floor"], r["room"]))
                index[uid, r["pano"]].append((r["observation_id"], r["sha256"]))
    return index


@lru_cache(maxsize=16)
def _floor(split, floor):
    source = inputs.read(ZIND / "known_pose/all" / split / (floor + ".json"))
    return {r["observation_id"]: r for r in source["observations"]}


def zind_records(uid, split, sample):
    """Resolve legacy camera names using position too, including duplicate short IDs."""
    split = "val" if split in ("selection", "calibration") else split
    index = _index(split)
    views = _floor(split, uid.rsplit("/", 1)[0])
    records = []
    for pid, center, rays in zip(sample["view_ids"], sample["centers"], sample["rays"]):
        candidates = index[uid, str(pid).rsplit("/", 1)[-1]]
        matches = [(views[k], sha) for k, sha in candidates if k in views
                   and np.allclose(views[k]["center"], center, atol=1e-7, rtol=0)]
        if len(matches) != 1:
            raise ValueError(f"Could not align {uid}/{pid} with the original source poses")
        view, sha = matches[0]
        if not np.allclose(frontend.world_rays(len(rays), view["rotation"]), rays, atol=1e-7, rtol=0):
            raise ValueError(f"Different world bearings for {uid}/{pid}")
        records.append(dict(view, sha256=sha))
    return records


def stanford_records():
    """Published pairs, using the exact order and mirrored XY of the frozen baseline."""
    pairs = stanford.inputs()
    names = list(pairs)
    for start in range(0, len(names), 2):
        scenes = names[start:start+2]
        with np.load(stanford.OUT/"observations"/f"{start:03d}.npz", allow_pickle=False) as data:
            ids = [r["uid"] for scene in scenes for r in pairs[scene]]
            if ids != data["view_ids"].tolist():
                raise ValueError("Published camera order changed")
            for j, scene in enumerate(scenes):
                obs = {k: data[k][2*j:2*j+2] for k in ("view_ids", "centers", "rays")}
                records = pairs[scene]
                for i, r in enumerate(records):
                    if (not np.allclose(obs["centers"][i], stanford.MIRROR * r["center_xyz_m"][:2])
                            or stanford.ray_error(r, obs["rays"][i]) > .03):
                        raise ValueError("Misaligned Stanford camera " + r["uid"])
                yield scene, obs, records


def rooms(split, wanted=None):
    if split == "stanford":
        for uid, obs, records in stanford_records():
            if wanted is None or uid in wanted:
                yield uid, obs, records
        return
    _index("val" if split in ("selection", "calibration") else split)
    for uid in inputs.groups()[split]:
        if wanted is None or uid in wanted:
            obs = inputs.old.read_room(inputs.old.ROOT, uid, ("view_ids", "centers", "rays"))
            yield uid, obs, zind_records(uid, split, obs)


def decode(rec):
    if "archive" in rec:
        stream = stanford.load_image(rec)
    else:
        path = ZIND / rec["rgb_path"]
        raw = path.read_bytes()
        if stanford.sha(raw) != rec["sha256"]:
            raise ValueError("Changed RGB " + str(path))
        stream = io.BytesIO(raw)
    with Image.open(stream) as image:
        image = image.convert("RGB").resize((1024, 512), getattr(Image, "Resampling", Image).BICUBIC)
        return np.array(image, dtype=np.uint8)


def project(xyz, centers, rays, rotations=None):
    """ERP coordinates in [0,1]. First two dimensions are target and anchor cameras."""
    delta = xyz.unsqueeze(0) - centers[:, None, None, None, None, :]
    if rotations is None:
        dx, dy, dz = delta.unbind(-1)
        a, b = rays[:, 0], rays[:, 1]
        sign = (a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]).sign().view(-1, 1, 1, 1, 1)
        ax, ay = a.view(-1, 1, 1, 1, 1, 2).unbind(-1)
        lon = torch.atan2(ax*dy - ay*dx, ax*dx + ay*dy)
        u = .5/rays.size(1) + sign * lon / (2*math.pi)
        v = .5 - torch.atan2(dz, torch.hypot(dx, dy)) / math.pi
    else:
        # Undo the legacy X reflection before world-to-camera rotation. Relative Z
        # comes from the poses, never from a Stanford room's bounding box.
        native = delta * delta.new_tensor([-1., 1., 1.])
        camera = torch.bmm(native.flatten(1, -2), rotations.transpose(1, 2))
        x, y, z = camera.view_as(native).unbind(-1)
        u = .5 + torch.atan2(x, z) / (2*math.pi)
        v = .5 + torch.atan2(y, torch.hypot(x, z)) / math.pi
    return u.remainder(1.), v


def sample_erp(padded, u, v):
    """Maps use pixel centres with align_corners=False and one wrapped column on each side."""
    w = padded.size(-1)
    grid = torch.stack(((u * (w-2) + 1.) * (2./w) - 1., v*2. - 1.), -1)
    value = F.grid_sample(padded, grid.flatten(2, -2), mode="bilinear",
                          padding_mode="border", align_corners=False)
    return value.reshape(len(padded), padded.size(1), *u.shape[1:])


@lru_cache(maxsize=4)
def _projection(cin, cout, device):
    gen = torch.Generator().manual_seed(PROJECTION_SEED)
    matrix = torch.randint(2, (cout, cin, 1, 1), generator=gen).float() * 2 - 1
    return matrix.to(device) / math.sqrt(cout)


def encode(pyramid, width, channels):
    """Fixed channel-group column descriptor and optional signed sketch for the sweep."""
    x = pyramid.float()
    columns = x.mean(2).reshape(len(x), 32, -1, x.size(-1)).mean(2)
    # Periodic interpolation from the feature resolution to the ray centres.
    col = (torch.arange(width, device=x.device, dtype=x.dtype)+.5) * x.size(-1)/width - .5
    left = col.floor().long()
    visual = torch.lerp(columns[:, :, left % x.size(-1)],
                        columns[:, :, (left+1) % x.size(-1)], col - left)
    if 0 < channels < x.size(1):
        x = F.conv2d(x, _projection(x.size(1), channels, x.device))
    padded = torch.cat([x[..., -1:], x, x[..., :1]], dim=-1)
    return visual.transpose(1, 2).half(), padded


@torch.no_grad()
def correlate(pyramid, centers, rays, mode="wide", rotations=None, channels=64, chunk=16,
              grid=GRID):
    """Return visual[V,N,32] and cosine[V,N,D,V-1,5] in ascending neighbour order."""
    device = pyramid.device
    views, width = rays.shape[:2]
    visual, padded = encode(pyramid, width, channels)
    offsets = torch.as_tensor(OFFSETS[mode], device=device, dtype=torch.float32)
    heights = centers[:, None, None, 2:3] + offsets
    ids = torch.arange(views, device=device)
    others = ids.expand(views, views)[~torch.eye(views, device=device, dtype=torch.bool)].view(views, -1)
    shift = .25 * (~torch.eye(views, device=device, dtype=torch.bool)).float() if mode == "shift" else None
    blocks = []
    for depths in torch.as_tensor(grid, dtype=torch.float32, device=device).split(chunk):
        xy = centers[:, None, None, :2] + rays[:, :, None, :] * depths[:, None]
        z = heights.expand(views, width, len(depths), len(offsets))
        points = torch.cat((xy.unsqueeze(-2).expand(*z.shape, 2), z.unsqueeze(-1)), -1)
        u, v = project(points, centers, rays, rotations)
        if shift is not None:
            u = (u + shift[:, :, None, None, None]).remainder(1.)
        # Sample each world point once in every view, including its originating view.
        sampled = sample_erp(padded, u, v)
        sampled = F.normalize(sampled, dim=1)
        anchor = sampled.diagonal(dim1=0, dim2=2).movedim(-1, 1)
        scores = (sampled * anchor.unsqueeze(0)).sum(1)
        ordered = scores[others, ids[:, None]].permute(0, 2, 3, 1, 4)
        blocks.append(ordered.clamp(-1, 1).mul(127).round().to(torch.int8))
    return visual, torch.cat(blocks, dim=2)


@torch.inference_mode()
def features(model, rgb, obs, records, mode, device, channels):
    images = torch.from_numpy(np.stack(rgb)).to(device).permute(0, 3, 1, 2).float() / 255.
    pyramid = model(images.contiguous(), return_feature_pyramid=True)["feature_2d_pyramid"][1]
    rotations = None
    if "camera_rt_matrix" in records[0]:
        z = [r["center_xyz_m"][2] for r in records]
        rotation = np.array([r["camera_rt_matrix"] for r in records])[:, :3, :3]
        rotations = torch.as_tensor(rotation, device=device, dtype=torch.float32)
    else:
        z = [r["camera_height_m"] for r in records]
    centers = torch.as_tensor(np.column_stack((obs["centers"], z)), device=device, dtype=torch.float32)
    rays = torch.as_tensor(obs["rays"], device=device, dtype=torch.float32)
    visual, corr = correlate(pyramid, centers, rays, mode, rotations, channels)
    return dict(visual=visual.cpu().numpy(), corr=corr.cpu().numpy(), view_ids=obs["view_ids"])
