"""Masked weak targets, piecewise differentiable metric boundaries and 5 cm IoU."""

import torch
from torch.nn import functional as F


def _mean(x, mask):
    return torch.where(mask, x, torch.zeros_like(x)).sum() / mask.sum().clamp_min(1)


def _classification(p, target):
    mask = target >= 0
    y = target.clamp_min(0)
    pos = y.sum()
    w = ((mask.sum() - pos) / pos.clamp_min(1)).clamp(1, 8)
    z = F.binary_cross_entropy(p.clamp(1.0e-6, 1.0 - 1.0e-6), y, reduction="none")
    return _mean(z * (1 + (w - 1) * y), mask)


def _opening(g, p, y):
    # A row with no confirmed positive may learn No Match only if every
    # alternative is explicitly negative. Unknowns never imply a null match.
    i = g["portal_pairs"].flatten()
    n = len(g["portals"])
    label = y.repeat_interleave(2)

    def count(m):
        return torch.zeros(n, dtype=torch.long, device=i.device).index_add(0, i, m.long())

    known = (count(label < 0) == 0) & (count(label >= 0) > 0)
    positive = count(label == 1)
    direction = p["portal_direction"].flatten()
    nll = -direction.new_zeros(n).index_add(0, i, direction.clamp_min(1.0e-7).log() * (label == 1))
    cost = torch.where(positive == 1, nll, -p["no_match"].clamp_min(1.0e-7).log())
    return _mean(cost, known & (positive <= 1)) + _classification(p["portal_score"], y)


def supervised(g, p, y, stage):
    def nll(error, sigma, mask):
        return _mean(0.5 * (error / sigma).square() + (sigma / 0.02).log(), mask)

    parts = {
        "wall": _classification(p["wall_prob"], y["wall_prob"]),
        "gap": nll(p["thickness"] - y["thickness"], p["wall_sigma"], y["thickness"] >= 0),
        "anchor": 0.5 * nll(y["reliability"], p["reliability"], y["reliability"] >= 0),
    }
    if stage >= 2:
        parts["opening"] = _opening(g, p, y["portal_prob"])
        parts["conflict"] = 0.5 * (
            _classification(p["conflict"], y["conflict"])
            + _mean((p["share"] - y["share"]).square(), y["share"] >= 0)
        )
    return parts


def _closest(points, ring):
    # Discrete nearest segment chosen off tape. Re-evaluate the distance on
    # that segment with gradients w.r.t. both endpoints and the query.
    a, b = ring, ring.roll(-1, 0)
    with torch.no_grad():
        u = b - a
        d = points[:, None] - a
        frac = ((d * u).sum(-1) / u.square().sum(-1).clamp_min(1.0e-10)).clamp(0, 1)
        idx = (d - frac[..., None] * u).square().sum(-1).argmin(1)
        crossing = (a[:, 1] > points[:, 1:]) != (b[:, 1] > points[:, 1:])
        above = (u[:, 0] * d[..., 1] - u[:, 1] * d[..., 0]) * u[:, 1] > 0
        inside = ((crossing & above).sum(1) % 2).bool()
    line = b[idx] - a[idx]
    offset = points - a[idx]
    t = ((offset * line).sum(-1) / line.square().sum(-1).clamp_min(1.0e-10)).clamp(0, 1)
    return (offset - t[:, None] * line).norm(dim=1), inside


def sample(ring):
    delta = ring.roll(-1, 0) - ring
    length = delta.norm(dim=-1)
    with torch.no_grad():
        c = length.cumsum(0)
        dist = (torch.arange(128, device=c.device, dtype=c.dtype) + 0.5) * c[-1] / 128
        k = torch.searchsorted(c, dist).clamp(max=len(ring) - 1)
        frac = 1.0 - (c[k] - dist) / length[k].clamp_min(1.0e-8)
    return ring[k] + frac[:, None] * delta[k]


def _occupancy(points, ring, soft):
    # Only evaluate points in the extended local bounding box. The union
    # includes fixed single-view polygons but no invented no-view prediction.
    if len(ring) < 3:
        return points.new_zeros(len(points))
    lower, upper = ring.detach().amin(0) - 0.20, ring.detach().amax(0) + 0.20
    ids = ((points >= lower) & (points <= upper)).all(1).nonzero().flatten()
    vals = []
    for batch in ids.split(max(1, 262144 // len(ring))):
        d, inside = _closest(points[batch], ring)
        vals.append(torch.sigmoid(torch.where(inside, d, -d) / 0.025) if soft else inside.to(d.dtype))
    return points.new_zeros(len(points)).index_copy(0, ids, torch.cat(vals))


def iou_loss(a, b):
    return 1.0 - (a * b).sum() / (a + b - a * b).sum().clamp_min(1.0e-6)


def geometry(g, xy, reference, inner, static):
    """Reference and static map room IDs to XY tensors. Static is single-view only."""
    if not len(xy):
        return xy.sum()
    pred = {k: xy[g["room"] == i] for i, k in enumerate(g["keys"])}
    rings = torch.cat(list(reference.values()) + list(static.values()) + [xy.detach()])
    lo, hi = rings.amin(0) - 0.2, rings.amax(0) + 0.2
    axes = [
        torch.arange(lo[i], hi[i], 0.05, device=xy.device, dtype=xy.dtype) + 0.025 for i in range(2)
    ]
    pts = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)
    union, gt = xy.new_zeros(len(pts)), xy.new_zeros(len(pts))
    boundaries, interior, rooms = [], [], []
    for k, ref in reference.items():
        b = _occupancy(pts, ref, False)
        gt = torch.maximum(gt, b)
        if k in static:
            union = torch.maximum(union, _occupancy(pts, static[k], False))
        if k not in pred:
            continue
        p = pred[k]
        boundaries.append(
            0.5 * (_closest(sample(p), ref)[0].mean() + _closest(sample(ref), p)[0].mean())
        )
        if k in inner:
            interior.append(_closest(inner[k], p)[0].clamp_max(1))
        a = _occupancy(pts, p, True)
        rooms.append(iou_loss(a, b))
        union = torch.maximum(union, a)
    inside = torch.cat(interior).mean() if interior else xy.sum() * 0
    return (
        20 * inside
        + 10 * torch.stack(boundaries).mean()
        + torch.stack(rooms).mean()
        + 0.5 * iou_loss(union, gt)
    )
