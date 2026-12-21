"""Multi-view evidence on a metric wall grid, with optional portal crossing."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _project(centers, rays, ranges):
    """Ranges [B,V,N,D] to continuous columns in ascending other-camera order."""
    batch, views, width = rays.shape[:3]
    i = torch.arange(views, device=rays.device)
    j = i[:-1][None, :]
    other = j + (j >= i[:, None]).long()
    delta = centers[:, :, None] - centers[:, other]
    baseline = torch.linalg.vector_norm(delta, dim=-1)[:, :, None, None]
    offset = delta[:, :, None, None] + ranges[..., None, None] * rays[..., None, None, :]
    distance = torch.linalg.vector_norm(offset, dim=-1)
    first, second = rays[:, other, 0], rays[:, other, 1]
    sign = torch.sign(first[..., 0]*second[..., 1] - first[..., 1]*second[..., 0])
    axis = first[:, :, None, None]
    angle = torch.atan2(axis[..., 0]*offset[..., 1] - axis[..., 1]*offset[..., 0],
                        (axis*offset).sum(-1))
    column = angle * sign[:, :, None, None] * (width / (2 * math.pi))
    start = (torch.arange(batch, device=rays.device)[:, None, None] * views + other) * width
    incidence = (offset*rays[..., None, None, :]).sum(-1) / distance.clamp_min(1e-5)
    return start[:, :, None, None], column, distance, baseline, incidence


def _sample(data, start, column):
    width = data.size(2)
    left = column.floor()
    lo = left.long() % width
    flat = data.flatten(0, 2)
    a = flat[start + lo]
    b = flat[start + (lo + 1) % width]
    return torch.lerp(a, b, (column-left).unsqueeze(-1))


def _prefix(log_probability):
    """Log survival at the entry of each bin, including the final absorbing bin."""
    return F.pad(log_probability.cumsum(dim=-1), (1, 0))


def event_log_probs(raw, prior, ordered):
    """Return log stop mass, log first crossing mass and log no-cross probability.

    Last bin absorbs the residual. An ordered crossing in bin k can contribute
    to stopping only from k+1 onwards. The sum over possible earlier crossings
    is a prefix log-sum-exp, avoiding a quadratic transition matrix.
    """
    hazard = prior[..., :-1] - prior[..., 1:].flip(-1).logcumsumexp(-1).flip(-1)
    a, b, c, e = raw[..., :-1, :].unbind(-1)
    if not ordered:
        stop = b - a + hazard
        cross = e - c - 4.
        survive = _prefix(F.logsigmoid(-stop))
        stay = _prefix(F.logsigmoid(-cross))
        return (survive + F.pad(F.logsigmoid(stop), (0, 1)),
                stay[..., :-1] + F.logsigmoid(cross), stay[..., -1])

    initial = torch.stack((a, b - 4., c + hazard + math.log1p(math.exp(-4.))), dim=-1)
    keep, through, end = initial.log_softmax(-1).unbind(-1)
    unpassed = _prefix(keep)
    direct = unpassed + F.pad(end, (0, 1))
    cross = unpassed[..., :-1] + through
    after = e + hazard
    survival = F.logsigmoid(-after).cumsum(-1)
    passed = (cross - survival).logcumsumexp(-1) + survival
    via = passed + F.pad(F.logsigmoid(after[..., 1:]), (0, 1))
    stop = torch.cat((direct[..., :1], torch.logaddexp(direct[..., 1:], via)), dim=-1)
    return stop, cross, direct.logsumexp(-1)


def _average(error, mask):
    """Equal weight to valid rays in each camera, cameras in each room, then rooms."""
    counts = mask.sum(-1)
    per_view = error.masked_fill(~mask, 0.).sum(-1) / counts.clamp_min(1)
    cameras = (counts > 0).sum(-1)
    return (per_view.sum(-1) / cameras.clamp_min(1)).sum() / (cameras > 0).sum().clamp_min(1)


def _soft_nll(log_mass, grid, gt):
    x = gt.clamp(grid[0], grid[-1])
    hi = torch.searchsorted(grid, x.contiguous()).clamp(1, len(grid)-1)
    lo = hi-1
    weight = (x-grid[lo]) / (grid[hi]-grid[lo])
    left = log_mass.gather(-1, lo.unsqueeze(-1)).squeeze(-1)
    right = log_mass.gather(-1, hi.unsqueeze(-1)).squeeze(-1)
    return -torch.lerp(left, right, weight)


def _consistency(batch, gt, valid, pred):
    """Use the same nearest-column visibility and reprojection loss as the frozen T2."""
    centers, rays = batch["centers"].float(), batch["rays"].float()
    start, col, distance, baseline, _ = _project(centers, rays, gt[..., None])
    idx = (start + col.round().long() % rays.size(2)).squeeze(-2)
    distance = distance.squeeze(-2)
    visible = valid[..., None] & valid.flatten()[idx] & (distance > .05)
    visible &= baseline.squeeze(-2) > .0001
    visible &= (gt.flatten()[idx]-distance).abs() <= .10 + .01*distance
    i = torch.arange(centers.size(1), device=centers.device)
    j = i[:-1][None, :]
    other = j + (j >= i[:, None]).long()
    points = centers[:, :, None] + pred[..., None]*rays
    distance_pred = torch.linalg.vector_norm(points.unsqueeze(-2)-centers[:, other][:, :, None], dim=-1)
    error = distance_pred - distance - (pred-gt).flatten()[idx]
    loss = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.1, reduction="none")
    per_ray = loss.masked_fill(~visible, 0.).sum(-1) / visible.sum(-1).clamp_min(1)
    return _average(per_ray, visible.any(-1))


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(64, 64, 3, padding=(0, 1), bias=False),
                                  nn.BatchNorm2d(64), nn.GELU())

    def forward(self, x):
        # Azimuth wraps, metric depth does not.
        return x + self.conv(torch.cat((x[:, :, -1:], x, x[:, :, :1]), dim=2))


class LayoutTermination(nn.Module):
    """Fixed-width comparisons. The caller supplies wide, narrow or shifted correlations."""

    def __init__(self, arm):
        super().__init__()
        if arm not in ("Z1", "Z2", "Z3", "Z4", "Z5", "Z6", "shift", "narrow"):
            raise ValueError(arm)
        self.arm = arm
        self.use_states = arm in ("Z4", "Z5", "Z6")
        self.use_crossing = arm in ("Z5", "Z6")
        self.appearance = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 8))
        self.evidence = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU())
        self.state = nn.Linear(32, 3)
        self.state_embedding = nn.Linear(3, 32, bias=False)
        self.merge = nn.Linear(80, 64)
        self.encoder = nn.Sequential(_Block(), _Block(), _Block())
        self.readout = nn.Linear(64, 5)
        nn.init.normal_(self.readout.weight, std=.002)
        nn.init.zeros_(self.readout.bias)
        self.prior_scale = nn.Parameter(torch.tensor(1.5))

    def _context(self, obs, grid, near, far, prob):
        centers, rays = obs["centers"].float(), obs["rays"].float()
        start, col, rho, baseline, cosine = _project(centers, rays, grid)
        other = _sample(torch.stack((near, far, prob), -1), start, col)
        subnear, subfar, subprob = other.unbind(-1)
        scale = .25 + .1*rho
        geometry = torch.stack((((subnear-rho)/scale).clamp(-8, 8),
                                ((subfar-rho)/scale).clamp(-8, 8),
                                rho.log1p(), subnear.log1p(), subfar.log1p(), subprob,
                                baseline.log1p().expand_as(rho), cosine,
                                (1-cosine.square()).clamp_min(0.).sqrt(),
                                (subfar-subnear).tanh(), (rho-grid[..., None]).tanh()), -1)
        corr = (geometry.new_zeros((*rho.shape, 5)) if self.arm in ("Z1", "Z2")
                else obs["corr"].float())
        features = self.evidence(torch.cat((geometry, corr), -1))
        logits = None
        if self.use_states:
            logits = self.state(features).float()
            features = features + self.state_embedding(logits.softmax(-1))
        valid = (baseline > .0001) & (rho > .0001)
        weights = valid.to(features.dtype).unsqueeze(-1)
        denominator = weights.sum(-2).clamp_min(1)
        mean = (features*weights).sum(-2)/denominator
        var = ((features - mean.unsqueeze(-2)).square()*weights).sum(-2)/denominator
        return mean, var, logits, valid

    def forward(self, obs):
        near, far, prob = (obs[k].float() for k in ("near", "far", "prob"))
        grid = obs["grid"].float()
        depths = grid.expand(*near.shape, -1)
        mean, var, logits, supported = self._context(obs, depths, near, far, prob)
        visual = (near.new_zeros((*near.shape, 8)) if self.arm == "Z1"
                  else self.appearance(obs["visual"].float()))
        delta = far-near
        original = torch.stack((near.log1p(), far.log1p(), prob, delta.tanh(),
                                (delta/near.clamp_min(.05)).clamp(-4, 4)), -1)
        columns = torch.cat((original, visual), -1).unsqueeze(-2).expand(*depths.shape, -1)
        offset = (depths-far[..., None]) / (.18 + .05*far[..., None])
        local = torch.stack((depths.log1p(), ((depths-near[..., None])/.25).tanh(),
                             offset.tanh()), -1)
        x = self.merge(torch.cat((mean, var, columns.to(mean.dtype), local.to(mean.dtype)), -1))
        h = self.encoder(x.flatten(0, 1).permute(0, 3, 1, 2))
        raw = self.readout(h.permute(0, 2, 3, 1)).float().reshape(*depths.shape, 5)
        # Same learnable metric prior for direct and sequential probability heads.
        prior = -self.prior_scale * offset.square().log1p()
        if self.use_crossing:
            stop, cross, no_cross = event_log_probs(raw[..., :4], prior, self.arm == "Z6")
        else:
            stop = (prior + raw[..., 0]).log_softmax(-1)
            cross = no_cross = None
        mass = stop.exp()
        depth = (mass * (depths + raw[..., 4])).sum(-1).clamp_min(.03)
        return dict(depth=depth, stop_mass=mass, crossing_mass=None if cross is None else
                    F.pad(cross.exp(), (0, 1)), view_logits=logits, grid=grid, stop=stop,
                    cross=cross, no_cross=no_cross, supported=supported)

    def loss(self, out, targets):
        pred, grid = out["depth"], out["grid"]
        gt = targets["gt"].float()
        valid = targets["valid"].bool() & torch.isfinite(gt) & (gt > 0)
        gt = gt.masked_fill(~valid, 0.)
        depth = _average(F.smooth_l1_loss(pred, gt, beta=.1, reduction="none"), valid)
        consistency = _consistency(targets, gt, valid, pred)
        stop = _average(_soft_nll(out["stop"], grid, gt), valid)
        state = crossing = depth.new_zeros(())
        if self.use_states:
            labels = targets["states"].long()
            mask = (labels >= 0) & out["supported"] & valid[..., None, None]
            ce = F.cross_entropy(out["view_logits"].reshape(-1, 3), labels.flatten(),
                                 reduction="none", ignore_index=-1).reshape_as(labels)
            per_ray = (ce.masked_fill(~mask, 0.).sum((-1, -2)) /
                       mask.sum((-1, -2)).clamp_min(1))
            state = _average(per_ray, mask.any(-1).any(-1))
        if self.use_crossing:
            tag, target = targets["continuation"], targets["crossing"].float()
            pos = valid & (tag == 1) & torch.isfinite(target) & (target > 0)
            neg = valid & (tag == 0)
            positive = _soft_nll(out["cross"], grid[:-1], target.masked_fill(~pos, 0.))
            crossing = _average(torch.where(pos, positive, -out["no_cross"]), pos | neg)
        total = depth + .2*consistency + .2*stop + .1*state + .1*crossing
        return dict(total=total, depth=depth, consistency=consistency, stop=stop,
                    state=state, crossing=crossing)
