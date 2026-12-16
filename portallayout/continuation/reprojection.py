"""Post-fit diagnostics. No inferred depth is substituted for a missing polygon."""

from collections import defaultdict

import numpy as np
from experiments.polylayout_four_view import radial
from portallayout.continuation.inputs import load
from portallayout.continuation.scoring import ray_metrics


def first_hits(sample, ring):
    xy = np.asarray(ring, dtype=float)
    centers = np.asarray(sample["centers"], dtype=float)[:, None]
    rays = np.asarray(sample["rays"], dtype=float)
    return np.minimum.reduce(
        [radial._segment_hits(centers, rays, (a, b)) for a, b in zip(xy, np.roll(xy, -1, axis=0))]
    )


def score_outlines(protocol, runs):
    result = [defaultdict(dict) for _ in runs]
    for u in runs[0]:
        sample = load(u, protocol)
        cache = {}
        for out, run in zip(result, runs):
            for k, entry in run[u].items():
                if k == "audit":
                    continue
                polygons = entry["polygons"]
                if entry["iou2d"] is None or len(polygons) != 1:
                    continue
                key = np.asarray(polygons[0], dtype=float).tobytes()
                if key not in cache:
                    hits = first_hits(sample, polygons[0])
                    if not np.isfinite(hits[sample["valid"]]).all():
                        continue
                    cache[key] = ray_metrics(sample, hits)
                out[u][k] = cache[key]
    return result
