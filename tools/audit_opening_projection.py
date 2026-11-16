#!/usr/bin/env python3
"""Compare exported ZInD angular endpoints to its official renderer offline."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True); parser.add_argument("--zind-code", required=True)
    parser.add_argument("--output", required=True); args = parser.parse_args()
    code = Path(args.zind_code).resolve()
    if Path(args.output).exists(): raise ValueError("refusing to overwrite projection audit")
    sys.path.insert(0, str(code))
    # Import in this standalone process so the official ``utils`` import does
    # not collide with PortalLayout's legacy compatibility package.
    # ZInD's legacy type annotations use np.float, removed in NumPy 1.24.
    had_alias = "float" in np.__dict__
    if not had_alias: setattr(np, "float", float)
    try:
        from transformations import TransformationSpherical
    finally:
        if not had_alias: delattr(np, "float")
    labels = [json.loads(line) for line in Path(args.labels).read_text(encoding="utf-8").splitlines() if line.strip()]
    error_u, error_v, checked = [], [], 0
    for label in labels:
        for item in label["instances"]:
            if item.get("local_endpoints") is None or item.get("vertical_extent") is None: continue
            points = np.asarray(item["local_endpoints"], dtype=float)
            z = float(item["vertical_extent"][1])
            xyz = np.column_stack((points, np.full(2, z)))
            official = TransformationSpherical.cartesian_to_pixel(xyz, 1024)
            u = (official[:, 0] / 1023.0) % 1
            expected = np.asarray([item["u_start"], item["u_end"]])
            dist = lambda x, y: np.minimum(np.abs(x-y), 1-np.abs(x-y))
            error_u.append(float(min(max(dist(u, expected)), max(dist(u, expected[::-1])))))
            computed_v = .5 - np.arctan2(z, np.linalg.norm(points, axis=1)) / math.pi
            error_v.append(float(np.max(np.abs(official[:, 1] / 511.0 - computed_v))))
            checked += 1
    max_u, max_v = max(error_u, default=None), max(error_v, default=None)
    status = "passed" if checked and max_u <= 1e-9 and max_v <= 1e-9 else "failed_or_no_instances"
    report = {"schema_version": "opening-benchmark.projection-audit.v1", "status": status,
        "instances_checked": checked, "max_circular_u_error": max_u, "max_v_error": max_v,
        "official_pixel_divisors": [1023, 511], "canonical_coordinate": "continuous_longitude_turns",
        "labels_sha256": sha256(args.labels), "official_transform_sha256": sha256(code / "transformations.py"),
        "import_compatibility": "temporary np.float=float for legacy type annotations" if not had_alias else "none",
        "scope": "geometric coordinate agreement only; visibility, annotation correctness and predictions not evaluated"}
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
