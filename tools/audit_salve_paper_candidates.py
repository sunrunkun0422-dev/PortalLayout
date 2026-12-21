"""Evaluate *already generated* neutral SALVe hypotheses against relative GT poses.

A candidate can agree with GT within the SALVe tolerances without being an
independently verified physical W/D/O correspondence.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from prepare_salve_paper_candidates import CLASSES, write_json


def candidate_labels(keys, poses, entries):
    # SALVe Sim2 acts as s*(R*x+t). Input ZInD translations are global camera
    # centres. Reflection of x changes the sign of the stored yaw.
    params = {}
    for p in entries:
        i = int(Path(p['image_path']).stem.rsplit('_', 1)[1])
        tr = p['floor_plan_transformation']
        tx, ty = tr['translation']
        params[i] = (-np.deg2rad(tr['rotation']), -tx, ty, tr['scale'])
    if not len(keys):
        return np.zeros(0, dtype=bool)
    ids, inverse = np.unique(keys[:, :2], return_inverse=True)
    a, b = np.array([params[i] for i in ids])[inverse.reshape(-1, 2)].transpose(1, 0, 2)
    dx, dy = (a[:, 1:3] - b[:, 1:3]).T
    c, s = np.cos(b[:, 0]), np.sin(b[:, 0])
    tx = (c * dx + s * dy) / a[:, 3]
    ty = (-s * dx + c * dy) / a[:, 3]
    estimated = np.arctan2(poses[:, 1], poses[:, 0])
    difference = (np.rad2deg(estimated - (a[:, 0] - b[:, 0])) + 180) % 360 - 180
    return (np.isclose(poses[:, 2], tx, atol=.35) & np.isclose(poses[:, 3], ty, atol=.35)
            & np.isclose(1., a[:, 3] / b[:, 3], atol=.35)
            & (abs(difference) <= np.where(keys[:, 2] == 2, 9., 7.)))


def confusion(truth, positive):
    return dict(tp=int((truth & positive).sum()), fn=int((truth & ~positive).sum()),
                fp=int((~truth & positive).sum()), tn=int((~truth & ~positive).sum()))


def pr(counts):
    tp, fp, fn, tn = [counts.get(k, 0) for k in ("tp", "fp", "fn", "tn")]
    return dict(**counts, precision=tp / (tp+fp) if tp+fp else None,
                recall=tp / (tp+fn) if tp+fn else None,
                macc=(tp/(tp+fn) + tn/(tn+fp))/2 if tp+fn and tn+fp else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", required=True, type=Path)
    p.add_argument("--raw", type=Path, default=Path("../zind/data"))
    p.add_argument("--scores", type=Path, help="Directory of {house}_{floor}.npz files, or one scored floor archive")
    p.add_argument("--check-fixture", type=Path, help="Check each predicted hypothesis against official fixture labels")
    args = p.parse_args()
    metrics, records, by_source = {}, [], {}
    single_score_key = None
    if args.scores and args.scores.is_file():
        with np.load(args.scores) as meta:
            single_score_key = str(meta["house"]), str(meta["floor"])
    for row in json.loads((args.candidates / "candidate_counts.json").read_text()):
        record = dict(house=row["house"], floor=row["floor"], candidates=row["candidates"], status=row["status"])
        records.append(record)
        if row["status"] != "ok":
            continue
        house, floor = row["house"], row["floor"]
        blob = f"{house}_{floor}.npz"
        with np.load(args.candidates / "candidates" / blob) as d:
            keys, poses, sig = d["keys"], d["poses"], str(d["signature"])
        groups = json.loads((args.raw / house / "zind_data.json").read_text())["merger"][floor]
        entries = [p for group in groups.values() for room in group.values() for p in room.values()]
        truth = candidate_labels(keys, poses, entries)
        record.update(pose_agreement=int(truth.sum()), pairs_with_agreement=len(set(map(tuple, keys[truth, :2]))),
                      pairs_with_candidates=row["pairs_with_candidates"])
        if args.check_fixture and (house, floor) == ("0000", "floor_01"):
            official = {f.stem for f in (args.check_fixture / "gt_alignment_approx").glob("*.json")}
            labelled = {f"{i1}_{i2}__{CLASSES[cl]}_{j}_{k}_{'rotated' if fl else 'identity'}"
                        for i1, i2, cl, j, k, fl in keys[truth]}
            if not official or official != labelled:
                raise ValueError(f"GT agreement differs on {len(official.symmetric_difference(labelled))} candidates")
            record["official_positive_labels_verified"] = len(official)
        score_file = args.scores / blob if args.scores and not single_score_key else None
        if (house, floor) == single_score_key:
            score_file = args.scores
        if score_file and score_file.is_file():
            with np.load(score_file) as d:
                prob, source = d["positive_probability"], str(d["depth_source"])
                if str(d["verifier_md5"]) != "9fcbb628bd5efffbdcc4ce55a9eb380d":
                    raise ValueError("Unexpected verifier")
                if str(d["candidate_signature"]) != sig or prob.shape != truth.shape:
                    raise ValueError("Scores do not identify the evaluated candidates")
            known = np.isfinite(prob)
            record.update(score_source=source, scored=int(known.sum()), unscored=int((~known).sum()))
            if np.any((prob[known] < 0) | (prob[known] > 1)):
                raise ValueError("Probabilities outside [0, 1]")
            for name, positive in (("argmax", prob > .5), ("threshold_0.93", prob >= .93)):
                counts = confusion(truth[known], positive[known])
                by_source.setdefault(source, {}).setdefault(name, Counter()).update(counts)
    for source, thresholds in by_source.items():
        metrics[source] = {k: pr(v) for k, v in thresholds.items()}
    out = args.candidates / "posthoc"
    write_json(out / "floors.json", records)
    write_json(out / "summary.json", dict(floors=len(records),
        candidates=sum(r["candidates"] or 0 for r in records), pose_agreement=sum(r.get("pose_agreement",0) for r in records),
        pairs_with_agreement=sum(r.get("pairs_with_agreement",0) for r in records),
        pairs_with_candidates=sum(r.get("pairs_with_candidates",0) for r in records), verifier=metrics,
        labels="post-hoc official relative pose tolerances; no GT exact candidate injected"))


if __name__ == "__main__":
    main()
