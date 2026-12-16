"""Exploratory resampling of rectangular fits using predicted rays only."""
import time

import numpy as np

from experiments.polylayout_four_view import radial
from .common import OBSERVATIONS
from .geometry import solve


def discrepancy(polygon, centers, rays, depths, weights):
    """Compare all full-resolution first returns, clipping outliers at one metre."""
    ring = np.asarray(polygon, dtype=float)
    segments = list(zip(ring, np.roll(ring, -1, axis=0)))
    ranges = np.stack([np.min([radial._segment_hits(c, r, np.asarray(s)) for s in segments], axis=0)
                       for c, r in zip(centers, rays)])
    return float(np.average(np.minimum(1., abs(ranges-depths)), weights=np.clip(weights, .1, 1.)))


def reconsider(sample, arm, depth, weight, initial):
    """Only revisit rectangles. Require 2 cm less full-resolution disagreement."""
    if initial["status"] != "ok" or len(initial["polygon"]) != 4:
        return initial
    start = time.monotonic()
    def cost(pred):
        return discrepancy(pred["polygon"], sample["centers"], sample["rays"], depth, weight)
    initial_cost = cost(initial)
    best, best_cost, choice = initial, initial_cost, None
    if initial_cost > .02:
        for stride, offset in ((2, 0), (2, 1), (4, 0), (4, 2)):
            cols = slice(offset, None, stride)
            obs = {k: sample[k] if k in ("centers", "ceiling") else sample[k][:, cols]
                   for k in OBSERVATIONS if k in sample}
            fit = solve(obs, arm, depth[:, cols], weight[:, cols])
            if fit["status"] != "ok" or len(fit["polygon"]) <= 4:
                continue
            value = cost(fit)
            if value < min(initial_cost - .02, best_cost):
                best, best_cost, choice = fit, value, (stride, offset)
    review = dict(original_discrepancy_m=initial_cost, discrepancy_m=best_cost, stride_offset=choice)
    return dict(best, diagnostics=dict(best["diagnostics"], review=review),
                seconds=initial["seconds"] + time.monotonic()-start)
