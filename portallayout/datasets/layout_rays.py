"""Training-only ZInD crossing distances and auxiliary-view visibility proxies."""
import math

import numpy as np
import torch

from portallayout.continuation.inputs import old
from portallayout.continuity_evidence.records import data, room


def _crossings(sample, annotation):
    """Keep the frozen continuation mask and recover the first matched opening hit."""
    positive = sample["valid"] & (sample["continuation"] == 1)
    distances = np.full(positive.shape, np.nan, dtype=np.float32)
    for i, view in enumerate(sample["view_ids"]):
        mask = positive[i]
        if not mask.any():
            continue
        region = annotation["panos"][view]["region"]
        segments = [s["xy"] for s in annotation["graph"]["side_openings"]
                    if s["region"] == region and s["status"] == "matched"]
        hit = data._hits(sample["centers"][i], sample["rays"][i, mask], segments)
        if not np.all(hit + data.MARGIN_M < sample["gt"][i, mask]):
            raise ValueError(f"Crossing inconsistent with frozen ray labels: {annotation['uid']} {view}")
        distances[i, mask] = hit
    return distances


def prepare_crossings(uids):
    """Get metric crossing targets for the requested four-view training cache."""
    keys = ("centers", "rays", "view_ids", "gt", "valid", "continuation")
    return {uid: _crossings(old.read_room(old.ROOT, uid, keys), room(uid)) for uid in uids}


@torch.no_grad()
def view_states(obs, targets):
    """Label [batch, anchor, column, depth, neighbour] in increasing neighbour order.

    0 = boundary support, 1 = free space, 2 = behind a nearer boundary.
    -1 masks invalid labels or geometry. This is a floor-plan proxy only.
    """
    rays, centers, grid = (obs[k].float() for k in ("rays", "centers", "grid"))
    gt = targets["gt"].float()
    valid = targets["valid"].bool() & torch.isfinite(gt) & (gt > 0)
    batch, views, width = gt.shape
    anchor = torch.arange(views, device=rays.device)
    col = anchor[:-1]
    other = col + (col >= anchor[:, None]).long()
    baseline = centers[:, :, None] - centers[:, other]
    offset = baseline[:, :, None, None] + rays[..., None, None, :] * grid[:, None, None]
    rho = torch.linalg.vector_norm(offset, dim=-1)

    # Column zero is a pixel centre. Recover the signed ERP step after augmentation.
    a, b = rays[:, :, 0], rays[:, :, 1]
    handed = (a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]).sign()
    axis = a[:, other][:, :, None, None]
    sine = axis[..., 0]*offset[..., 1] - axis[..., 1]*offset[..., 0]
    angle = torch.atan2(sine, (axis*offset).sum(-1)) * handed[:, other][:, :, None, None]
    nearest = torch.round(angle * (width / (2*math.pi))).long() % width
    base = torch.arange(batch, device=rays.device)[:, None, None] * views + other
    index = base[:, :, None, None] * width + nearest
    delta = rho - gt.reshape(-1)[index]
    states = (delta < -data.MARGIN_M).long() + 2 * (delta > data.MARGIN_M).long()
    independent = torch.linalg.vector_norm(baseline, dim=-1) > 1e-4
    usable = (valid[..., None, None] & valid.reshape(-1)[index] &
              independent[:, :, None, None] & (rho > 1e-7))
    return states.masked_fill_(~usable, -1)
