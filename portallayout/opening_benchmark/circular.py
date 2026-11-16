"""Continuous half-open intervals on a unit circumference."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class CircularInterval:
    """An interval traversed rightwards from ``start`` to ``end``.

    Both endpoints are in [0, 1); a full circle is explicitly represented by
    ``full_circle=True``. Empty intervals are intentionally not representable.
    """
    start: float
    end: float
    full_circle: bool = False

    def __post_init__(self):
        a, b = float(self.start), float(self.end)
        if not math.isfinite(a) or not math.isfinite(b) or not (0 <= a < 1 and 0 <= b < 1):
            raise ValueError("interval endpoints must be finite and in [0, 1)")
        if self.full_circle:
            if a != b:
                raise ValueError("full-circle interval must use identical endpoints")
        elif a == b:
            raise ValueError("empty interval is not a candidate")
        object.__setattr__(self, "start", a)
        object.__setattr__(self, "end", b)

    @property
    def wraps(self) -> bool:
        return not self.full_circle and self.start > self.end

    @property
    def width(self) -> float:
        return 1.0 if self.full_circle else (self.end - self.start) % 1.0

    def pieces(self) -> List[Tuple[float, float]]:
        if self.full_circle:
            return [(0.0, 1.0)]
        if self.wraps:
            return [(self.start, 1.0), (0.0, self.end)]
        return [(self.start, self.end)]

    def as_dict(self):
        return {"u_start": self.start, "u_end": self.end,
                "wraps_seam": self.wraps, "full_circle": self.full_circle}

    @classmethod
    def from_record(cls, record):
        interval = cls(record["u_start"], record["u_end"], record.get("full_circle", False))
        if "wraps_seam" in record and record["wraps_seam"] != interval.wraps:
            raise ValueError("wraps_seam disagrees with interval endpoints")
        return interval

    @classmethod
    def from_tokens(cls, start: int, end: int, count: int):
        if type(count) is not int or count <= 0 or type(start) is not int or type(end) is not int:
            raise ValueError("token interval must use integer indices and positive count")
        if not (0 <= start < count and 0 <= end < count):
            raise ValueError("token index outside array")
        length = (end - start) % count + 1
        if length == count:
            return cls(0.0, 0.0, True)
        return cls(start / count, ((end + 1) % count) / count)


def overlap_length(a: CircularInterval, b: CircularInterval) -> float:
    return sum(max(0.0, min(a1, b1) - max(a0, b0))
               for a0, a1 in a.pieces() for b0, b1 in b.pieces())


def circular_iou(a: CircularInterval, b: CircularInterval) -> float:
    intersection = overlap_length(a, b)
    union = a.width + b.width - intersection
    return intersection / union if union else 0.0


def endpoint_error_degrees(a: CircularInterval, b: CircularInterval):
    if a.full_circle or b.full_circle:
        return None
    def distance(x, y):
        delta = abs(x - y)
        return min(delta, 1.0 - delta) * 360.0
    return {"left": distance(a.start, b.start), "right": distance(a.end, b.end)}
