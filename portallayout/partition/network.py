"""A permutation-invariant, two-region BEV partitioner for posed panoramas.

Raster rows increase with world Y. Pixel (i, j) samples origin +
(j + .5, i + .5) / size * span. Only RGB predictions and poses enter forward.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def _drop_one(valid, probability):
    """Keep at least two stations. Do not use ground-truth group balance."""
    random = torch.rand(valid.shape, device=valid.device)
    index = random.masked_fill(~valid, -1.).argmax(-1)
    drop = (valid.sum(1) > 2) & (torch.rand_like(random[:, 0]) < probability)
    return valid & ~(F.one_hot(index, valid.shape[1]).bool() & drop[:, None])


def augment(batch):
    """Consistent D4 transforms, cyclic reindexing of ERP columns, camera dropout."""
    result = dict(batch)
    turns, reflect = torch.randint(4, (2,)).tolist()
    midpoint = batch["origin"] + batch["span"][:, None] * .5

    def transform(xy):
        for _ in range(turns):
            xy = torch.stack((xy[..., 1], -xy[..., 0]), dim=-1)
        if reflect % 2:
            xy = torch.stack((-xy[..., 0], xy[..., 1]), dim=-1)
        return xy

    for name in ("endpoints", "centers"):
        result[name] = transform(batch[name] - midpoint[:, None]) + midpoint[:, None]
    for name in ("region", "union"):
        target = torch.rot90(batch[name], turns, (-2, -1))
        result[name] = target.flip(-1) if reflect % 2 else target
    result["rays"] = transform(batch["rays"])
    b, v, n = batch["depth"].shape
    shift = torch.randint(n, (b, v, 1), device=midpoint.device)
    idx = (torch.arange(n, device=midpoint.device) + shift) % n
    for name in ("near", "far", "opening", "depth", "features", "rays"):
        if name in result:
            x = result[name]
            result[name] = x.gather(2, idx if x.ndim == 3 else idx[..., None].expand_as(x))
    result["valid"] = _drop_one(batch["valid"], .35)
    return result


def _block(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(8, outputs), nn.SiLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.GroupNorm(8, outputs), nn.SiLU(),
    )


def _sample(x, xy):
    return F.grid_sample(x.float(), 2 * xy.float()[:, None] - 1, align_corners=False
                         ).squeeze(2).transpose(1, 2)


def _masks_to_cut(logits, grid):
    """Ablation only. Fit a finite line to adjacent foreground cells."""
    fg = logits.max(1).values > 0
    one = logits[:, 0] > logits[:, 1]
    sides = torch.stack((fg & one, fg & ~one), 1).float()
    shared = (sides * F.max_pool2d(sides.flip(1), 3, 1, 1)).sum(1).flatten(1)
    weights = shared / shared.sum(1, keepdim=True).clamp_min(1.)
    center = (weights[..., None] * grid).sum(1)
    x, y = (grid - center[:, None]).unbind(-1)
    angle = .5 * torch.atan2((2 * x * y * weights).sum(1), ((x*x - y*y) * weights).sum(1))
    axis = torch.stack((angle.cos(), angle.sin()), -1)
    along = x * axis[:, 0:1] + y * axis[:, 1:2]
    radius = (3. * (along.square() * weights).sum(1)).sqrt()
    # No interface gives coincident endpoints and a rejected segment downstream.
    delta = radius[:, None] * axis
    return torch.stack((center - delta, center + delta), 1)


def _scores(camera, valid):
    """Independent assignment diagnostic, not a calibrated reconstruction score."""
    p = camera.softmax(-1)
    confidence = (p.max(-1).values * valid).sum(1) / valid.sum(1).clamp_min(1)
    # For n>=4 the events "zero or one station in side k" are disjoint.
    # Prefix and suffix products avoid division by zero for certain assignments.
    absent = torch.where(valid[..., None], 1. - p, torch.ones_like(p))
    one = torch.ones_like(absent[:, :1])
    left = torch.cat((one, absent[:, :-1].cumprod(1)), 1)
    right = torch.cat((absent[:, 1:].flip(1).cumprod(1).flip(1), one), 1)
    # Avoid the legacy NVRTC product reduction on Ada GPUs.
    too_few = left[:, -1] * absent[:, -1] + (left * (1. - absent) * right).sum(1)
    feasible = (1. - too_few.sum(1)).clamp(0., 1.) * (valid.sum(1) >= 4)
    return confidence, feasible


class PartitionNet(nn.Module):
    """Shared BEV decoder, unordered masks and endpoints, optional station head."""

    def __init__(self, visual=True, opening=True, boundary=True, camera=True):
        super().__init__()
        self.visual, self.opening = visual, opening
        self.boundary, self.camera = boundary, camera
        if visual:
            self.context = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 16), nn.SiLU())
        # Geometry votes at cell centres; per-column context pooled at wall hits.
        self.encoder = nn.ModuleList([_block(16 + 16 * int(visual), 32),
                                      _block(32, 64, 2), _block(64, 128, 2),
                                      _block(128, 256, 2)])
        # Share evidence across distant subregions before upsampling.
        self.spatial = nn.Sequential(
            nn.Conv2d(256, 128, 3, dilation=2, padding=2, bias=False),
            nn.GroupNorm(8, 128), nn.SiLU(),
            nn.Conv2d(128, 256, 3, dilation=4, padding=4, bias=False),
            nn.GroupNorm(8, 256), nn.SiLU(),
        )
        self.decoder = nn.ModuleList([_block(384, 128), _block(192, 64), _block(96, 32)])
        self.masks = nn.Conv2d(32, 2, 1)
        if boundary:
            self.cut = nn.Conv2d(32, 2, 1)
        if camera:
            self.assignment = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 2))
        axis = (torch.arange(128) + .5) / 128
        self.register_buffer("grid", torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1
                                                 ).flip(-1).reshape(-1, 2), persistent=False)

    def _project(self, batch, centers):
        """Render dense ray evidence and sparse visual context on the same grid."""
        b, v, n = batch["depth"].shape
        valid = batch["valid"]
        span = batch["span"].float().view(b, 1, 1)
        rays = batch["rays"].float().masked_fill(~valid[..., None, None], 0.)
        centers = centers.masked_fill(~valid[..., None], 0.)
        delta = self.grid - centers[:, :, None]
        # The first two ERP rays specify the yaw and the orientation after reflection.
        x, y = delta.unbind(-1)
        x0, y0 = rays[:, :, 0:1].unbind(-1)
        x1, y1 = rays[:, :, 1:2].unbind(-1)
        sign = (x0 * y1 - y0 * x1).sign()
        theta = torch.atan2(sign * (x0 * y - y0 * x), x0 * x + y0 * y)
        index = (theta * (n / (2 * math.pi))).round().long() % n
        distance = (x.square() + y.square()).sqrt() * span
        mask = valid[..., None]
        count = valid.sum(1, keepdim=True).float().clamp_min(1.)
        scale = (span * (1.5 / 128)).clamp_min(.075)

        def read(field):
            return batch[field].float().masked_fill(~mask, 0.).gather(2, index)

        def mean(field):
            return (field * mask).sum(1) / count

        def peak(field):
            return (field * mask).amax(1)

        close = (read("near") - distance) / scale
        outer = (read("far") - distance) / scale
        fused = (read("depth") - distance) / scale
        prob = read("opening") if self.opening else torch.zeros_like(fused)
        wall = torch.exp(-fused.abs())
        local = torch.exp(-close.abs())
        remote = torch.exp(-outer.abs())
        maps = [
            mean((fused > 0).float()), mean((close > 0).float()), mean((outer > 0).float()),
            mean((fused / 6).clamp(-1, 1)), mean(wall), peak(wall), peak(local), peak(remote),
            peak(prob * local), peak(prob * remote), mean(prob * (fused > 0)),
            peak(torch.exp(-distance / scale)), peak(torch.exp(-distance)),
            self.grid[:, 0].expand(b, -1), self.grid[:, 1].expand(b, -1),
            span[:, 0].log().expand(b, self.grid.shape[0]) / 3.,
        ]
        image = torch.stack(maps, 1)
        if self.visual:
            source = batch["features"].float().masked_fill(~mask[..., None], 0.)
            context = self.context(source).float().reshape(b, v * n, 16)
            sums = image.new_zeros((b, 128 * 128, 16))
            counts = image.new_zeros((b, 128 * 128, 1))
            for field in ("near", "depth"):
                depth = batch[field].float().masked_fill(~mask, 0.)
                ij = ((centers[:, :, None] + rays * (depth / span)[..., None]) * 128).floor().long()
                ok = (mask & ((ij >= 0) & (ij < 128)).all(-1)).reshape(b, -1, 1)
                k = (ij[..., 0] + ij[..., 1] * 128).reshape(b, -1, 1).clamp(0, 128**2 - 1)
                sums.scatter_add_(1, k.expand_as(context), context * ok)
                counts.scatter_add_(1, k, ok.float())
            image = torch.cat((image, (sums / counts.clamp_min(1.)).transpose(1, 2)), 1)
        return image.reshape(b, -1, 128, 128)

    def forward(self, batch):
        origin, span = batch["origin"].float()[:, None], batch["span"].float()[:, None, None]
        centers = ((batch["centers"].float() - origin) / span).masked_fill(
            ~batch["valid"][..., None], 0.)
        x = self._project(batch, centers)
        states = []
        for block in self.encoder:
            x = block(x)
            states.append(x)
        x = x + self.spatial(x)
        for block, skip in zip(self.decoder, reversed(states[:-1])):
            x = block(torch.cat((F.interpolate(x, scale_factor=2, mode="bilinear",
                                               align_corners=False), skip), 1))
        coarse = self.masks(x).float()
        region = F.interpolate(coarse, scale_factor=2, mode="bilinear", align_corners=False)
        camera = _sample(coarse, centers)
        if self.camera:
            camera = camera + self.assignment(_sample(x, centers)).float()
        camera = camera.masked_fill(~batch["valid"][..., None], 0.)
        if self.boundary:
            heatmap = self.cut(x).float()
            weights = heatmap.flatten(2).softmax(-1)
            normalized = (weights[..., None] * self.grid).sum(2)
        else:
            heatmap = torch.zeros_like(coarse)
            normalized = _masks_to_cut(coarse.detach(), self.grid)
        confidence, feasible = _scores(camera.detach(), batch["valid"])
        return dict(region=region, camera=camera, heatmap=heatmap,
                    endpoints=origin + span * normalized,
                    confidence=confidence, feasible=feasible)

    def _boundary_loss(self, batch, pred, rows):
        target = batch["endpoints"][rows].float()
        xy = (target - batch["origin"][rows, None]) / batch["span"][rows, None, None]
        squared = ((xy[:, :, None] - self.grid) * 128 / 1.5).square().sum(-1)
        logq = (-.5 * squared).log_softmax(-1)
        logp = pred["heatmap"][rows].flatten(2).log_softmax(-1)
        losses = []
        for order in ((0, 1), (1, 0)):
            kl = (logq.exp() * (logq - logp[:, order])).sum(-1).mean(-1)
            error = F.smooth_l1_loss(pred["endpoints"][rows][:, order], target,
                                     beta=.25, reduction="none").mean((1, 2))
            losses.append(.25 * kl + error)
        return torch.minimum(*losses)

    def _weak_consistency(self, batch, pred, rows):
        # Full-view teacher is detached. A dropped-view student must preserve
        # the unordered partition. No hidden cut or camera labels are read.
        subset = {k: batch[k][rows] for k in ("valid", "centers", "rays", "origin", "span",
                                              "depth", "near", "far", "opening", "features")
                  if k in batch}
        subset["valid"] = _drop_one(subset["valid"], 1.)
        student = self(subset)["region"].sigmoid()
        teacher = pred["region"][rows].detach().sigmoid()
        direct = (student - teacher).abs().mean((1, 2, 3))
        flipped = (student - teacher.flip(1)).abs().mean((1, 2, 3))
        return torch.minimum(direct, flipped)

    def loss(self, batch, prediction):
        """Minimize a single mask + camera permutation, independently reverse endpoints."""
        supervised = batch["supervised"].bool()
        weak = ~supervised
        logits = prediction["region"].float()
        valid = batch["valid"]
        prob = logits.sigmoid()
        agreement = (prob[:, 0] * prob[:, 1]).mean((1, 2))
        if self.camera:
            xy = ((batch["centers"] - batch["origin"][:, None]) /
                  batch["span"][:, None, None]).masked_fill(~valid[..., None], 0.)
            local = _sample(logits, xy).softmax(-1)
            diff = (local - prediction["camera"].softmax(-1)).square().sum(-1)
            agreement = agreement + (diff * valid).sum(1) / valid.sum(1).clamp_min(1)

        zero = logits.new_zeros(())
        mask_loss = camera_loss = boundary_loss = weak_loss = zero
        if supervised.any():
            masks = batch["region"][supervised].float()
            pred = logits[supervised]
            class_labels = batch["membership"][supervised].long()
            selected = valid[supervised] & (class_labels >= 0)
            cam = prediction["camera"][supervised].log_softmax(-1)
            alternatives = []
            for order in ((0, 1), (1, 0)):
                score = pred[:, order]
                dice = _dice(score.sigmoid(), masks).mean(1)
                bce = F.binary_cross_entropy_with_logits(score, masks, reduction="none")
                region = dice + bce.mean((1, 2, 3))
                camera = torch.zeros_like(region)
                if self.camera:
                    nll = -cam[:, :, order].gather(-1, class_labels.clamp_min(0)[..., None])[..., 0]
                    camera = (nll * selected).sum(1) / selected.sum(1).clamp_min(1)
                alternatives.append((region, camera))
            (r0, c0), (r1, c1) = alternatives
            first = r0 + .5 * c0 <= r1 + .5 * c1
            mask_loss = torch.where(first, r0, r1).mean()
            camera_loss = torch.where(first, c0, c1).mean()
            if self.boundary:
                boundary_loss = self._boundary_loss(batch, prediction, supervised).mean()

        if weak.any():
            union = batch["union"][weak].float()
            a, b = prob[weak].unbind(1)
            merged = a + b - a*b
            bce = -(union * merged.clamp_min(1e-6).log() +
                    (1. - union) * (1. - merged).clamp_min(1e-6).log())
            weak_loss = (_dice(merged, union) + bce.mean((1, 2))).mean()
            if self.training:
                weak_loss = weak_loss + .2 * self._weak_consistency(batch, prediction, weak).mean()

        strong = mask_loss + boundary_loss + .5 * camera_loss
        fraction = supervised.float().mean()
        total = fraction * strong + (1. - fraction) * weak_loss + .2 * agreement.mean()
        parts = dict(region=mask_loss, boundary=boundary_loss, camera=camera_loss,
                     consistency=agreement.mean(), weak=weak_loss, total=total)
        return total, {k: v.detach() for k, v in parts.items()}


def _dice(prob, mask):
    intersection = (prob * mask).sum((-2, -1))
    area = (prob + mask).sum((-2, -1))
    return 1. - (2 * intersection + 1.) / (area + 1.)
