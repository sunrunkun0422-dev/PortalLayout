"""Prediction-only adapters. None of these functions load dataset annotations."""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from .circular import CircularInterval


STATUSES = frozenset(("ok", "no_candidates", "input_missing", "prediction_missing",
                      "conversion_failed", "inference_failed"))


def _candidate(candidate_id, interval, category, score, raw):
    if category not in ("door", "opening", "unknown"):
        raise ValueError("unsupported candidate category")
    if score is not None and not math.isfinite(float(score)):
        raise ValueError("candidate score must be finite or null")
    return {"candidate_id": str(candidate_id), **interval.as_dict(), "category": category,
            "score": None if score is None else float(score), "raw_coordinates": raw}


def probability_candidates(probability, threshold, min_width=2, max_candidates=None):
    """Convert A/B token probabilities to ranked inclusive circular components."""
    values = np.asarray(probability, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("probability must be a nonempty finite 1D array")
    if np.any((values < 0) | (values > 1)) or not 0 <= float(threshold) <= 1:
        raise ValueError("probability and threshold must be in [0, 1]")
    if type(min_width) is not int or min_width < 1:
        raise ValueError("min_width must be a positive integer")
    if max_candidates is not None and (type(max_candidates) is not int or max_candidates < 1):
        raise ValueError("max_candidates must be a positive integer or None")
    n = len(values)
    mask = values >= threshold
    if not mask.any():
        return [], []
    if mask.all():
        components = [(0, n - 1, list(range(n)))]
    else:
        starts = np.flatnonzero(mask & ~np.roll(mask, 1)).tolist()
        components = []
        for start in starts:
            indices = [start]
            while mask[(indices[-1] + 1) % n]:
                indices.append((indices[-1] + 1) % n)
            components.append((start, indices[-1], indices))
    ranked = sorted(components, key=lambda v: (-float(values[v[2]].mean()), -len(v[2]), v[0]))
    accepted, dropped = [], []
    for start, end, indices in ranked:
        score = float(values[indices].mean())
        interval = CircularInterval.from_tokens(start, end, n)
        item = _candidate("token_{}_{}".format(start, end), interval, "unknown", score,
                          {"token_start_inclusive": start, "token_end_inclusive": end,
                           "token_count": n, "threshold": float(threshold)})
        if len(indices) < min_width:
            dropped.append(dict(item, reason="below_min_width"))
        elif max_candidates is not None and len(accepted) >= max_candidates:
            dropped.append(dict(item, reason="candidate_cap"))
        else:
            accepted.append(item)
    return accepted, dropped


def _native_interval(start, end):
    start, end = float(start), float(end)
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (start, end)):
        raise ValueError("native normalized interval outside [0, 1]")
    if start == 0 and end == 1:
        return CircularInterval(0, 0, True)
    return CircularInterval(start % 1.0, end % 1.0)


def salve_candidates(payload: Mapping, merge_seam=True):
    """Read MHNet's W/D/O schema without invoking its GT-dependent loader.

    Preserve native intervals. The official loader joins the first left/right
    fragments of the same category within 1% of the image border.
    """
    prediction = payload["predictions"]
    width, height = prediction["image_width"], prediction["image_height"]
    if type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise ValueError("invalid SALVe image dimensions")
    features = prediction["wall_features"]
    candidates = []
    for category in ("door", "opening"):
        items = []
        for index, raw in enumerate(features[category]):
            if not isinstance(raw, (list, tuple)) or len(raw) != 2:
                raise ValueError("SALVe interval must contain two endpoints")
            interval = _native_interval(*raw)
            items.append(_candidate("{}_{}".format(category, index), interval, category, None,
                                    {"native_uv": list(raw), "image_width": width,
                                     "image_height": height, "native_index": index}))
        if merge_seam and len(items) > 1:
            left = [i for i, x in enumerate(items) if x["raw_coordinates"]["native_uv"][0] < 0.01]
            right = [i for i, x in enumerate(items) if x["raw_coordinates"]["native_uv"][1] > 0.99]
            if left and right:
                li, ri = left[0], right[0]
                if li == ri:
                    raise ValueError("ambiguous SALVe seam merge")
                l, r = items[li], items[ri]
                merged = _candidate("{}_seam_{}_{}".format(category, ri, li),
                    CircularInterval(r["u_start"], l["u_end"]), category, None,
                    {"fragments": [r["raw_coordinates"], l["raw_coordinates"]],
                     "seam_merge_rule": "official_first_within_0.01"})
                items = [item for i, item in enumerate(items) if i not in (li, ri)] + [merged]
        candidates.extend(items)
    return candidates


def dq_candidates(peaks, image_width=1024, image_height=512):
    """Decode per-peak DQ exports; unsupported/invalid widths raise an error."""
    result = []
    for index, peak in enumerate(peaks):
        start = float(peak["u"])
        width = float(peak["du"])
        score = float(peak["score"])
        if not all(math.isfinite(v) for v in (start, width, score)):
            raise ValueError("DQ output contains non-finite values")
        if not 0 <= start < 1 or not 0 < width <= 1 or not 0 <= score <= 1:
            raise ValueError("invalid DQ peak, width or sigmoid score")
        interval = CircularInterval(0.0, 0.0, True) if width == 1 else CircularInterval(start, (start + width) % 1)
        vertical = peak.get("vertical_endpoints")
        if vertical is None:
            vertical_status = "unavailable"
        else:
            try:
                v = [float(x) for x in vertical]
                vertical_status = ("valid" if len(v) == 4 and all(math.isfinite(x) for x in v) and
                                   0 <= v[0] <= v[1] <= 1 and 0 <= v[2] <= v[3] <= 1 else "invalid")
            except (TypeError, ValueError):
                vertical_status = "invalid"
        result.append(_candidate("door_{}".format(index), interval, "door", score,
            {"u": start, "du": width, "vertical_endpoints": vertical, "vertical_status": vertical_status,
             "raw_logit": peak.get("raw_logit"),
             "image_width": image_width, "image_height": image_height}))
    return result


def prediction_record(pano_id, house_id, floor_id, method, status, candidates=None, **metadata):
    if status not in STATUSES:
        raise ValueError("invalid prediction status")
    items = list(candidates or [])
    if status == "ok" and not items:
        raise ValueError("use no_candidates for a successful empty prediction")
    if status != "ok" and items:
        raise ValueError("non-ok records cannot carry candidates")
    ids = [x["candidate_id"] for x in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate candidate IDs")
    for item in items:
        CircularInterval.from_record(item)
    return {"schema_version": "opening-benchmark.prediction.v1", "pano_id": str(pano_id),
            "house_id": str(house_id), "floor_id": str(floor_id), "source_method": str(method),
            "status": status, "candidates": items, **metadata}
