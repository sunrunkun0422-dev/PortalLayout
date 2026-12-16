"""Learn which radial observations continue past a local room boundary."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def _project(centers, rays, ranges):
    """Index other panoramas in O(B V² N) using the signed ERP angular step.

    Ranges are [room, source view, column, candidate]. Each returned tensor
    has one final axis for the other V-1 cameras. Indices address flattened
    [room, view, column] arrays. No room labels enter the projection.
    """
    batch, views, columns = rays.shape[:3]
    device = rays.device
    stations = torch.arange(views, device=device)
    other = (stations[:, None] + stations[1:]) % views
    points = centers[:, :, None, None] + rays.unsqueeze(-2) * ranges.unsqueeze(-1)
    offset = points.unsqueeze(-2) - centers[:, other][:, :, None, None]
    distance = torch.linalg.vector_norm(offset, dim=-1)
    initial = rays[:, :, 0]
    direction = torch.sign(initial[..., 0] * rays[:, :, 1, 1] - initial[..., 1] * rays[:, :, 1, 0])
    axis = initial[:, other][:, :, None, None]
    cosine = (axis * offset).sum(-1)
    sine = axis[..., 0] * offset[..., 1] - axis[..., 1] * offset[..., 0]
    angles = torch.atan2(sine, cosine) * direction[:, other][:, :, None, None]
    column = torch.round(angles * (columns / (2 * math.pi))).long() % columns
    base = torch.arange(batch, device=device)[:, None, None] * views + other
    index = base[:, :, None, None] * columns + column
    incidence = (rays[:, :, :, None, None] * offset).sum(-1) / distance.clamp_min(1e-4)
    return index, distance, incidence


def _gather(values, index):
    """Select projected columns without constructing a dense ray-pair matrix."""
    channels = values.shape[3:]
    flat = values.reshape(-1, *channels)
    return flat.index_select(0, index.flatten()).reshape(*index.shape, *channels)


def _mean(values, mask):
    """Average valid rays, nonempty views and nonempty rooms with equal weight."""
    counts = mask.sum(-1)
    per_view = values.masked_fill(~mask, 0.).sum(-1) / counts.clamp_min(1)
    views = (counts > 0).sum(-1)
    per_room = per_view.sum(-1) / views.clamp_min(1)
    return per_room.sum() / (views > 0).sum().clamp_min(1)


def _consistency(centers, rays, gt, valid, prediction):
    """Compare predicted ranges to the same surface from two different views.

    GT determines visibility in training only. Subtract the sampling error
    of the nearest ERP column so exact depths always have zero residual.
    """
    index, expected, _ = _project(centers, rays, gt.unsqueeze(-1))
    index, expected = index.squeeze(-2), expected.squeeze(-2)
    other_gt = _gather(gt, index)
    common = valid.unsqueeze(-1) & _gather(valid, index) & (expected > .05)
    common = common & ((other_gt - expected).abs() <= .10 + .01 * expected)
    views = centers.size(1)
    stations = torch.arange(views, device=centers.device)
    other = (stations[:, None] + stations[1:]) % views
    points = centers[:, :, None] + rays * prediction.unsqueeze(-1)
    offset = points.unsqueeze(-2) - centers[:, other][:, :, None]
    reprojected = torch.linalg.vector_norm(offset, dim=-1)
    residual = (reprojected - expected) - _gather(prediction - gt, index)
    errors = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.10, reduction="none")
    per_ray = errors.masked_fill(~common, 0.).sum(-1) / common.sum(-1).clamp_min(1)
    return _mean(per_ray, common.any(-1))


class _CircularBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(8, 128),
            nn.Conv1d(128, 128, 3, padding=dilation, dilation=dilation, padding_mode="circular"),
            nn.GELU(),
            nn.Conv1d(128, 128, 1),
        )

    def forward(self, features):
        return features + self.block(features)


class _ProjectedAttention(nn.Module):
    """Four heads attending to the near/far projections in the other views."""
    heads = 4
    width = 16

    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, self.heads * self.width))
        self.key_value = nn.Linear(32 + 8, 2 * self.heads * self.width)
        self.output = nn.Linear(self.heads * self.width, 128)
        self.mix = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))

    def forward(self, features, evidence, mask):
        q = self.query(features).unflatten(-1, (self.heads, self.width))
        kv = self.key_value(evidence).unflatten(-1, (2, self.heads, self.width))
        k, v = kv.unbind(-3)
        scores = (q.unsqueeze(-3) * k).sum(-1).float() / math.sqrt(self.width)
        # All candidates can be absent, e.g. with two cameras and view dropout.
        scores = scores.masked_fill(~mask.unsqueeze(-1), -1e4)
        weights = scores.softmax(-2).masked_fill(~mask.unsqueeze(-1), 0.)
        context = (weights.to(v.dtype).unsqueeze(-1) * v).sum(-3).flatten(-2)
        fused = features + self.output(context)
        return fused + self.mix(fused)


class ContinuationModel(nn.Module):
    """One shared ray model. The trainer supplies shifted targets for the shift arm."""

    def __init__(self, arm: str, visual_dim=0):
        super().__init__()
        if arm not in ("T1", "T2", "T3", "T4", "shift"):
            raise ValueError("Unknown continuation arm: " + arm)
        self.arm = arm
        self.full = arm in ("T4", "shift")
        self.visual_dim = visual_dim
        if visual_dim:
            self.visual = nn.Sequential(nn.LayerNorm(visual_dim), nn.Linear(visual_dim, 32))
        self.encoder = nn.Sequential(
            nn.Conv1d(5 + (32 if visual_dim else 0), 128, 1),
            _CircularBlock(1), _CircularBlock(2), _CircularBlock(4),
        )
        if arm != "T1":
            self.context = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 32))
            self.attention = nn.ModuleList([_ProjectedAttention(), _ProjectedAttention()])
        self.readout = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 3))
        # Start with a convex blend of the two ranges and a small correction.
        nn.init.normal_(self.readout[-1].weight, std=.002)
        nn.init.zeros_(self.readout[-1].bias)

    def _evidence(self, centers, rays, near, far, prob, features):
        ranges = torch.stack((near, far), -1)
        index, distance, incidence = _project(centers, rays, ranges)
        other_near, other_far, other_prob = _gather(torch.stack((near, far, prob), -1), index).unbind(-1)
        scale = .25 + distance * .1
        branch = torch.arange(2, dtype=near.dtype, device=near.device).view(1, 1, 1, 2, 1)
        geometry = torch.stack((
            (other_near - distance).div(scale).clamp(-8, 8),
            (other_far - distance).div(scale).clamp(-8, 8),
            distance.log1p(), other_near.log1p(), other_far.log1p(), other_prob,
            incidence, branch.expand_as(distance),
        ), -1)
        context = _gather(self.context(features), index)
        evidence = torch.cat((context, geometry.to(context.dtype)), dim=-1)
        mask = distance > .05
        if self.training:
            # Drop a whole auxiliary view for a source, consistently across the ERP.
            b, v = near.shape[:2]
            keep = torch.rand((b, v, 1, 1, v - 1), device=near.device) >= .20
            mask = mask & keep
        return evidence.flatten(3, 4), mask.flatten(3, 4)

    def forward(self, batch):
        near, far, prob = (batch[k].float() for k in ("near", "far", "prob"))
        b, v, n = near.shape
        if v < 2 or v > 4:
            raise ValueError("Expected two to four posed panoramas per room")
        delta = far - near
        inputs = torch.stack((near.log1p(), far.log1p(), prob, delta.tanh(),
                              (delta / near.clamp_min(.05)).clamp(-4, 4)), -1)
        if self.visual_dim:
            visual = self.visual(batch["visual"].float())
            inputs = torch.cat((inputs, visual), -1)
        encoded = self.encoder(inputs.flatten(0, 1).transpose(1, 2))
        features = encoded.transpose(1, 2).reshape(b, v, n, 128)
        if self.arm != "T1":
            evidence, mask = self._evidence(batch["centers"].float(), batch["rays"].float(),
                                            near, far, prob, features)
            for layer in self.attention:
                features = layer(features, evidence, mask)
        logits, correction, raw_scale = self.readout(features).float().unbind(-1)
        q = logits.sigmoid()
        residual = 2. * correction.tanh()
        depth = (near + q * delta + residual).clamp_min(.03)
        uncertainty = .02 + F.softplus(raw_scale)
        weight = .30 / (.30 + uncertainty) if self.full else torch.ones_like(depth)
        return dict(depth=depth, weight=weight, logits=logits, q=q, residual=residual,
                    uncertainty=uncertainty)

    def loss(self, batch, output):
        prediction = output["depth"].float()
        gt = batch["gt"].float()
        valid = batch["valid"].bool() & torch.isfinite(gt) & (gt > 0)
        gt = gt.masked_fill(~valid, 0.)
        depth = _mean(F.smooth_l1_loss(prediction, gt, beta=.10, reduction="none"), valid)
        zero = depth.new_zeros(())
        bce = consistency = free_space = nll = zero
        if self.arm != "T1":
            consistency = _consistency(batch["centers"].float(), batch["rays"].float(),
                                       gt, valid, prediction)
        if self.arm in ("T3", "T4", "shift"):
            labels = batch["continuation"]
            positive, negative = valid & (labels == 1), valid & (labels == 0)
            logits = output["logits"].float()
            pos = _mean(F.softplus(-logits), positive)
            neg = _mean(F.softplus(logits), negative)
            classes = positive.any().float() + negative.any().float()
            bce = (pos + neg) / classes.clamp_min(1)
        if self.full:
            error = prediction - gt
            free_space = _mean(F.relu(-error - .10), valid)
            scale = output["uncertainty"].float()
            nll = _mean(error.abs() / scale + (2. * scale).log(), valid)
        total = depth + .5 * bce + .2 * consistency + .1 * free_space + .1 * nll
        return dict(total=total, depth=depth, bce=bce, consistency=consistency,
                    free_space=free_space, nll=nll)
