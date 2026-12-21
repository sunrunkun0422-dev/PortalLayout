"""Detection-only ablations of the explicit prior, preserving the learned geometry inputs."""
import torch
from torch import nn
from torch.nn import functional as F


class GeometryPriorAblation(nn.Module):
    def __init__(self, base, mode):
        super().__init__()
        if mode not in ('off', 'local'):
            raise ValueError('unknown depth prior ablation')
        self.base, self.mode = base, mode
        self.strength = base.prior_strength
        base.prior_strength = 0.
        if mode == 'local':
            self.gate = nn.Conv1d(2, 1, kernel_size=1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, features, enclosed, extended):
        valid = torch.isfinite(enclosed) & torch.isfinite(extended) & (enclosed.abs()>1e-6) & (extended.abs()>1e-6)
        safe = torch.ones_like(enclosed)
        out = self.base(features, torch.where(torch.isfinite(enclosed), enclosed, safe),
                        torch.where(torch.isfinite(extended), extended, safe))
        logits = out['opening_logits']
        if self.mode == 'local':
            rel = out['relative_delta']
            neighborhood = F.pad(torch.stack((rel * valid, valid.to(rel.dtype)), 1), (2,2), mode='circular')
            local = F.avg_pool1d(neighborhood, kernel_size=5, stride=1)
            weight = self.gate(local).sigmoid().squeeze(1) * valid
            # A local depth extension supplies positive evidence only where depth is usable.
            evidence = rel / (rel + self.base.prior_relative_scale)
            logits = logits + self.strength * weight * (evidence - .5)
        return dict(opening_logits=logits, opening_probability=logits.sigmoid())
