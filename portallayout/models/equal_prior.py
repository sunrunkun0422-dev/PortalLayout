"""Matched marginal priors for independent and ordered portal supervision."""
import math

import torch
from torch.nn import functional as F

from portallayout.models.layout_termination import LayoutTermination, event_log_probs


LABEL_MODES = ("true", "none", "roll")


def independent_logit(initial_prior):
    """First-crossing hazard with the same marginal as the zero-logit ordered head.

    For bin i the ordered marginal is q (1-q)^i times probability of
    stopping AFTER i. Divide this mass by probability of never crossing
    through bin i to get the odds. The absorbing last bin cannot cross.
    """
    q = 1. / (1. + math.exp(4.))
    index = torch.arange(initial_prior.size(-1)-1, device=initial_prior.device)
    tail = initial_prior[..., 1:].flip(-1).logcumsumexp(-1).flip(-1)
    log_c = (tail - initial_prior.logsumexp(-1, keepdim=True) + math.log(q)
             + index.to(initial_prior.dtype)*math.log1p(-q))
    return log_c - torch.log1p(-log_c.exp().cumsum(-1))


class EqualPriorTermination(LayoutTermination):
    """Identical feature and output dimensions, initially matched event distributions."""

    def __init__(self, arm, labels):
        if arm not in ("Z5", "Z6") or labels not in LABEL_MODES:
            raise ValueError((arm, labels))
        super().__init__(arm)
        self.labels = labels
        # Preserve the same seeded residual regressor, including its random weights.
        with torch.no_grad():
            self.readout.weight[:4].zero_()
            self.readout.bias[:4].zero_()

    def forward(self, obs):
        if self.arm == "Z6":
            return super().forward(obs)
        # Same forward path as the frozen model. Inject the baseline into the
        # independent hazard before survival accumulation. It depends on input
        # distances only, so its loss cannot directly update the stop prior.
        near, far, prob = (obs[k].float() for k in ("near", "far", "prob"))
        grid = obs["grid"].float()
        depths = grid.expand(*near.shape, -1)
        mean, var, logits, supported = self._context(obs, depths, near, far, prob)
        visual = self.appearance(obs["visual"].float())
        delta = far - near
        original = torch.stack((near.log1p(), far.log1p(), prob, delta.tanh(),
                                (delta/near.clamp_min(.05)).clamp(-4, 4)), -1)
        columns = torch.cat((original, visual), -1).unsqueeze(-2).expand(*depths.shape, -1)
        offset = (depths-far[..., None]) / (.18 + .05*far[..., None])
        local = torch.stack((depths.log1p(), ((depths-near[..., None])/.25).tanh(),
                             offset.tanh()), -1)
        x = self.merge(torch.cat((mean, var, columns.to(mean.dtype), local.to(mean.dtype)), -1))
        h = self.encoder(x.flatten(0, 1).permute(0, 3, 1, 2))
        raw = self.readout(h.permute(0, 2, 3, 1)).float().reshape(*depths.shape, 5)
        log_shape = -offset.square().log1p()
        prior = self.prior_scale * log_shape
        # The parent independent logit is e - c - 4, cancel its fixed offset.
        adjusted = raw[..., 3] + F.pad(independent_logit(1.5 * log_shape) + 4., (0, 1))
        events = torch.cat((raw[..., :3], adjusted[..., None]), dim=-1)
        stop, cross, no_cross = event_log_probs(events, prior, False)
        mass = stop.exp()
        depth = (mass * (depths + raw[..., 4])).sum(-1).clamp_min(.03)
        return dict(depth=depth, stop_mass=mass, crossing_mass=F.pad(cross.exp(), (0, 1)),
                    view_logits=logits, grid=grid, stop=stop, cross=cross,
                    no_cross=no_cross, supported=supported)

    def loss(self, out, targets):
        if self.labels == "none":
            targets = dict(targets, continuation=torch.full_like(targets["continuation"], -1))
        elif self.labels == "roll":
            # Inverse-shift the prediction for this loss only. Equivalent to moving
            # the entire supervised tuple (tag, range, known/valid mask) by +64
            # columns without clipping the shifted set at destination invalid rays.
            out = dict(out, cross=out["cross"].roll(-64, dims=2),
                       no_cross=out["no_cross"].roll(-64, dims=2))
        return super().loss(out, targets)
