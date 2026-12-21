"""Frozen DINOv2 ViT-S/14 cubemap descriptors for the S2 wall sweep.

The fixed 518-pixel inference path supports the project's torch 1.12 runtime.
It consumes only Meta's public pretrained state dict, without any task head.
"""
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from portallayout.continuation import wall_features as wall


WEIGHTS = (Path(__file__).resolve().parents[3] /
           "PolyLayout/outputs/torch/hub/checkpoints/dinov2_vits14_pretrain.pth")
SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
SIDE = 518
PATCHES = 37


def load_backbone(device):
    if wall.inputs.digest(WEIGHTS) != SHA256:
        raise ValueError("Unexpected DINOv2 ViT-S/14 weights")
    return torch.load(WEIGHTS, map_location=device)


@torch.inference_mode()
def patch_tokens(weights, images):
    """ViT-S/14 last-layer patch tokens at the native 37×37 resolution."""
    def norm(x, name):
        return F.layer_norm(x, (384,), weights[name+".weight"], weights[name+".bias"], 1e-6)

    def linear(x, name):
        return F.linear(x, weights[name+".weight"], weights[name+".bias"])

    x = F.conv2d(images, weights["patch_embed.proj.weight"], weights["patch_embed.proj.bias"],
                 stride=14).flatten(2).transpose(1, 2)
    cls = weights["cls_token"].expand(len(x), -1, -1)
    x = torch.cat((cls, x), 1) + weights["pos_embed"]
    for i in range(12):
        key = f"blocks.{i}."
        qkv = linear(norm(x, key+"norm1"), key+"attn.qkv")
        q, k, v = qkv.reshape(len(x), x.size(1), 3, 6, 64).permute(2, 0, 3, 1, 4)
        if hasattr(F, "scaled_dot_product_attention"):
            context = F.scaled_dot_product_attention(q, k, v)
        else:
            # PyTorch 1.12 has no fused scaled dot-product attention.
            context = ((q / 8.) @ k.transpose(-1, -2)).softmax(-1) @ v
        attended = linear(context.transpose(1, 2).flatten(2), key+"attn.proj")
        x = x + attended * weights[key+"ls1.gamma"]
        hidden = F.gelu(linear(norm(x, key+"norm2"), key+"mlp.fc1"))
        x = x + linear(hidden, key+"mlp.fc2") * weights[key+"ls2.gamma"]
    return norm(x, "norm")[:, 1:]


@lru_cache(maxsize=4)
def _axes(device):
    # Camera coordinates (right, down, forward). Faces in ±X, ±Y, ±Z order.
    normal = torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
                           [0, 0, 1], [0, 0, -1]], device=device, dtype=torch.float32)
    right = torch.tensor([[0, 0, -1], [0, 0, 1], [1, 0, 0], [1, 0, 0],
                          [1, 0, 0], [-1, 0, 0]], device=device, dtype=torch.float32)
    return normal, right, torch.cross(normal, right, dim=-1)


@lru_cache(maxsize=4)
def face_uv(device, side=SIDE):
    """ERP pixel-centre coordinates of six 90-degree pinhole images."""
    normal, right, down = _axes(device)
    axis = (torch.arange(side, device=device) + .5) * (2./side) - 1.
    direction = (normal[:, None, None] +
                 right[:, None, None] * axis[None, None, :, None] +
                 down[:, None, None] * axis[None, :, None, None])
    x, y, z = direction.unbind(-1)
    u = (.5 + torch.atan2(x, z) / (2*math.pi)).remainder(1.)
    v = .5 + torch.atan2(y, torch.hypot(x, z)) / math.pi
    return u, v


def cube_grid(u, v, side):
    """Map ERP positions to a vertical stack of faces, clamping within each face."""
    normal, right, down = _axes(u.device)
    lon, lat = (u-.5) * (2*math.pi), (v-.5) * math.pi
    cos = lat.cos()
    direction = torch.stack((lon.sin()*cos, lat.sin(), lon.cos()*cos), -1)
    scale, axis = direction.abs().max(-1)
    sign = direction.gather(-1, axis[..., None]).squeeze(-1) < 0
    face = axis * 2 + sign.long()
    limit = 1. - 1./side
    x = ((right[face]*direction).sum(-1)/scale).clamp(-limit, limit)
    y = ((down[face]*direction).sum(-1)/scale).clamp(-limit, limit)
    return torch.stack((x, (2.*face + 1. + y)/len(normal) - 1.), -1)


def sample_cube(atlas, u, v):
    grid = cube_grid(u, v, atlas.size(-1))
    sampled = F.grid_sample(atlas, grid.flatten(2, -2), mode="bilinear",
                            padding_mode="border", align_corners=False)
    return sampled.reshape(len(atlas), atlas.size(1), *u.shape[1:])


def _atlas(x):
    # Each consecutive group of six images comes from a single panorama.
    return x.reshape(-1, 6, *x.shape[1:]).transpose(1, 2).flatten(2, 3)


@torch.inference_mode()
def extract(model, images):
    """One panorama (six faces) per transformer batch, last normalised patch tokens."""
    u, v = face_uv(images.device)
    mean = images.new_tensor([.485, .456, .406])[None, :, None, None]
    std = images.new_tensor([.229, .224, .225])[None, :, None, None]
    features = []
    for image in images.split(1):
        padded = torch.cat((image[..., -1:], image, image[..., :1]), -1)
        faces = wall.sample_erp(padded, u[None], v[None])[0].transpose(0, 1)
        with torch.autocast(images.device.type, enabled=images.is_cuda):
            patch = patch_tokens(model, (faces-mean)/std)
        features.append(patch.float().transpose(1, 2).reshape(6, 384, PATCHES, PATCHES))
    return torch.cat(features)


def descriptors(patch, width, channels):
    """As in the ERP comparison, pool channel groups and sample 64 vertical rows."""
    grouped = _atlas(patch.unflatten(1, (32, -1)).mean(2))
    u = (torch.arange(width, device=patch.device)+.5)/width
    v = (torch.arange(64, device=patch.device)+.5)/64
    shape = (len(grouped), 64, width)
    visual = sample_cube(grouped, u.expand(shape), v[:, None].expand(shape)).mean(2)
    if 0 < channels < patch.size(1):
        patch = F.conv2d(patch, wall._projection(patch.size(1), channels, patch.device))
    return visual.transpose(1, 2).half(), _atlas(patch)


@torch.inference_mode()
def correlate(patch, centers, rays, rotations=None, channels=64, chunk=16, grid=wall.GRID):
    """Quantised per-height cosine similarities in the same order as the ERP cache."""
    views, width = rays.shape[:2]
    device = rays.device
    visual, atlas = descriptors(patch, width, channels)
    offsets = torch.as_tensor(wall.OFFSETS["wide"], device=device, dtype=torch.float32)
    heights = centers[:, None, None, 2:3] + offsets
    ids = torch.arange(views, device=device)
    others = ids.expand(views, views)[~torch.eye(views, device=device, dtype=torch.bool)].view(views, -1)
    blocks = []
    for depths in torch.as_tensor(grid, device=device, dtype=torch.float32).split(chunk):
        xy = centers[:, None, None, :2] + rays[:, :, None] * depths[:, None]
        z = heights.expand(views, width, len(depths), len(offsets))
        points = torch.cat((xy.unsqueeze(-2).expand(*z.shape, 2), z.unsqueeze(-1)), -1)
        u, v = wall.project(points, centers, rays, rotations)
        sampled = F.normalize(sample_cube(atlas, u, v), dim=1)
        anchor = sampled.diagonal(dim1=0, dim2=2).movedim(-1, 1)
        scores = (sampled * anchor.unsqueeze(0)).sum(1)
        ordered = scores[others, ids[:, None]].permute(0, 2, 3, 1, 4)
        blocks.append(ordered.clamp(-1, 1).mul(127).round().to(torch.int8))
    return visual, torch.cat(blocks, dim=2)


@torch.inference_mode()
def features(model, rgb, obs, records, device):
    images = torch.from_numpy(np.stack(rgb)).to(device).permute(0, 3, 1, 2).float()/255.
    patch = extract(model, images)
    rotations = None
    if "camera_rt_matrix" in records[0]:
        z = [r["center_xyz_m"][2] for r in records]
        rotation = np.array([r["camera_rt_matrix"] for r in records])[:, :3, :3]
        rotations = torch.as_tensor(rotation, device=device, dtype=torch.float32)
    else:
        z = [r["camera_height_m"] for r in records]
    centers = torch.as_tensor(np.column_stack((obs["centers"], z)), device=device, dtype=torch.float32)
    rays = torch.as_tensor(obs["rays"], device=device, dtype=torch.float32)
    visual, corr = correlate(patch, centers, rays, rotations)
    return dict(visual=visual.cpu().numpy(), corr=corr.cpu().numpy(), view_ids=obs["view_ids"])
