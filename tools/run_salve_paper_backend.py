"""Evaluate a single frozen SALVe candidate floor with complete 587-tour verifier scores.

The score NPZ is row-aligned with the candidate NPZ. The candidate signature binds
the score vector to its exact input. The largest component is reconstructed before
any ground truth is loaded for pose alignment and occupancy evaluation.
"""
import argparse
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np

from eval_salve_oracle_floor import rasterize
from prepare_salve_paper_candidates import CLASSES, write_json


THRESHOLD = 0.93
VERIFIER_MD5 = "9fcbb628bd5efffbdcc4ce55a9eb380d"


def load_scores(path, signature, n, building, floor):
    with np.load(path, allow_pickle=False) as data:
        for name, expected in (("house", building), ("floor", floor)):
            if name in data and str(data[name]) != expected:
                raise ValueError("score metadata references another floor")
        if str(data["candidate_signature"]) != signature:
            raise ValueError("candidate signature mismatch")
        if str(data["verifier_md5"]) != VERIFIER_MD5:
            raise ValueError("expected official 587-tour dual-texture verifier")
        provenance = {k: str(data[k]) for k in ("verifier_md5", "depth_source", "depth_sha256")}
        if provenance["depth_source"] not in ("official_hohonet", "engineering_check"):
            raise ValueError("unknown depth provenance")
        digest = provenance["depth_sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("missing SHA-256 provenance")
        scores = data["positive_probability"]
        if scores.shape != (n,) or not np.isfinite(scores).all():
            raise ValueError("every hypothesis requires exactly one finite probability")
        if "status" in data and (data["status"].shape != (n,) or not (data["status"] == 1).all()):
            raise ValueError("score file contains incomplete rendering/verification")
        if ((scores < 0) | (scores > 1)).any():
            raise ValueError("invalid probability")
    return scores, provenance


def predicted_nodes(building, selected, paths, raw_root, predictions):
    from salve.common.sim2 import Sim2
    from salve.dataset.mhnet_prediction import MHNetPanoStructurePrediction

    angles = json.loads((predictions / "vanishing_angle" / (building + ".json")).read_text())
    # Upstream conversion copies poses and room labels into data objects, although
    # AA only reads the local predicted geometry. Supply identity poses and no labels.
    stub = SimpleNamespace(nodes={}, get_camera_height_m=lambda i: 1.)
    nodes = {}
    for i in sorted(selected):
        image = raw_root / building / paths[i]
        prediction = predictions / "horizon_net" / building / (image.stem + ".json")
        model = MHNetPanoStructurePrediction.from_json_fpath(prediction, image)
        stub.nodes[i] = SimpleNamespace(global_Sim2_local=Sim2(np.eye(2), np.zeros(2), 1.0), label="")
        nodes[i] = model.convert_to_pano_data(model.image_height, model.image_width, i, stub,
                                             str(image), angles[image.stem])
    return SimpleNamespace(nodes=nodes)


def reconstruct(keys, poses, scores, paths, building, floor, raw, predictions):
    from salve.algorithms.pose2_slam import execute_planar_slam
    from salve.algorithms.spanning_tree import greedily_construct_st_Sim2
    from salve.common.edgewdopair import EdgeWDOPair
    from salve.common.sim2 import Sim2
    from salve.utils.axis_alignment_utils import align_pairs_by_vanishing_angle

    graph = nx.Graph()
    graph.add_nodes_from(sorted(paths))
    accepted = np.flatnonzero(scores >= THRESHOLD)
    best = {}
    for idx in accepted:
        pair = tuple(int(x) for x in keys[idx, :2])
        if pair not in best or scores[idx] > scores[best[pair]]:
            best[pair] = idx
    graph.add_edges_from(best)
    components = sorted((sorted(c) for c in nx.connected_components(graph)), key=lambda c: (-len(c), c))
    detail = dict(components=components, accepted_hypotheses=len(accepted), accepted_unique_edges=sorted(best),
                  accepted_unique_edge_count=len(best),
                  candidate_count=len(keys), panorama_count=len(paths), threshold=THRESHOLD)
    if not best:
        return [], detail
    selected = set(components[0])
    inferred = predicted_nodes(building, selected, paths, raw, predictions)

    def relative_pose(idx):
        c, s, tx, ty = poses[idx].astype(float)
        return Sim2(np.array([[c, -s], [s, c]]), np.array([tx, ty]), 1.)

    winners, wdos, measurements = {}, {}, []
    for (i1, i2), idx in best.items():
        if i1 in selected:
            kind, j, k = keys[idx, 2:5]
            winners[i1, i2] = relative_pose(idx)
            wdos[i1, i2] = EdgeWDOPair(i1, i2, CLASSES[kind], int(j), int(k))
    for idx in accepted:
        i1, i2 = map(int, keys[idx, :2])
        if i1 in selected:
            measurements.append(SimpleNamespace(i1=i1, i2=i2, i2Si1=relative_pose(idx)))
    # Mirror upstream: winner per pair for initialization and as the AA pivot,
    # then every retained hypothesis for that pair enters native robust PGO.
    align_pairs_by_vanishing_angle(winners, inferred, wdos)
    init = greedily_construct_st_Sim2(winners, verbose=False)
    poses_out = execute_planar_slam(measurements, None, None, building, floor, init, None,
                                    True, wdos, inferred, optimize_poses_only=True, verbose=False)
    if {i for i, p in enumerate(poses_out) if p is not None} != selected:
        raise RuntimeError("optimized pose coverage disagrees with largest connected component")
    return poses_out, detail


def occupancy(fused, gt_vertices, scale):
    pred, gt, low = rasterize(fused, gt_vertices, scale)
    overlap = int((pred & gt).sum())
    union = int((pred | gt).sum())
    if not union:
        raise ValueError("empty ground truth and prediction")
    return overlap / union, dict(pred=pred, gt=gt, origin_m=low * 0.1, meters_per_pixel=0.1)


def evaluate(poses, building, floor, raw_root, predictions, paths, seed):
    from salve.common.posegraph2d import PoseGraph2d, get_gt_pose_graph
    from shapely.geometry import GeometryCollection, Polygon
    from eval_salve_oracle_floor import fuse_predicted_contours

    gt = get_gt_pose_graph(building, floor, str(raw_root))
    if set(gt.nodes) != set(paths):
        raise ValueError("GT and manifest panorama IDs disagree")
    # Upstream RANSAC uses np.random.choice; freeze it immediately before alignment.
    np.random.seed(seed)
    estimated = PoseGraph2d.from_wSi_list(poses, gt)
    aligned, _ = estimated.align_by_Sim3_to_ref_pose_graph(gt)
    rot, trans, _, _ = aligned.measure_aligned_abs_pose_error(gt)
    scale = gt.scale_meters_per_coordinate
    gt_vertices = [v.room_vertices_global_2d for v in gt.nodes.values()]
    transforms, records = {}, {}
    for i, node in aligned.nodes.items():
        pose = node.global_Sim2_local
        center = pose.transform_from(np.zeros((1, 2)))[0]
        transforms[Path(paths[i]).stem] = (center, pose.theta_deg, pose.scale)
        records[i] = {"R": pose.rotation.tolist(), "t": pose.translation.tolist(), "s": float(pose.scale)}
    metrics = dict(rotation_deg=float(rot), translation_m=float(trans * scale),
                   aligned_poses=records, meters_per_coordinate=scale, alignment_seed=seed, pose_status="ok")
    masks = {}
    try:
        control = GeometryCollection([Polygon(v.room_vertices_global_2d) for v in aligned.nodes.values()])
        metrics["gt_layout_iou"], masks["gt_layout"] = occupancy(control, gt_vertices, scale)
        metrics["gt_layout_status"] = "ok"
    except Exception as exc:
        metrics.update(gt_layout_iou=None, gt_layout_status="evaluation_failed", gt_layout_error=str(exc))
    try:
        fused, groups, skipped = fuse_predicted_contours(building, predictions, transforms)
        metrics["predicted_layout_iou"], masks["predicted_layout"] = occupancy(fused, gt_vertices, scale)
        metrics.update(predicted_layout_status="ok", estimated_room_groups=[sorted(g) for g in groups],
                       missing_predicted_corners=list(skipped))
    except Exception as exc:
        metrics.update(predicted_layout_iou=None, predicted_layout_status="evaluation_failed",
                       predicted_layout_error=str(exc))
    return metrics, masks


def run(args, row):
    with np.load(args.candidates, allow_pickle=False) as blob:
        keys, poses, signature = blob["keys"], blob["poses"], str(blob["signature"])
    if keys.ndim != 2 or keys.shape[1] != 6 or poses.shape != (len(keys), 4) or not np.isfinite(poses).all():
        raise ValueError("malformed candidate geometry")
    if (not np.issubdtype(keys.dtype, np.integer) or (keys[:, 0] >= keys[:, 1]).any()
            or ((keys[:, 2] < 0) | (keys[:, 2] >= len(CLASSES))).any() or (keys[:, 3:5] < 0).any()
            or not np.isin(keys[:, 5], [0, 1]).all()
            or not np.allclose(np.linalg.norm(poses[:, :2], axis=1), 1., atol=1e-5)):
        raise ValueError("invalid panorama ordering, W/D/O indices, orientation flag, or SE(2) rotation")
    paths = {int(Path(p).stem.rsplit("_", 1)[1]): p for p in row["images"]}
    if len(paths) != len(row["images"]) or not set(keys[:, :2].ravel()) <= set(paths):
        raise ValueError("candidate or manifest panorama ID mismatch")
    if not args.scores.is_file():
        return dict(status="missing_scores", candidate_count=len(keys), scored_count=0, panorama_count=len(paths)), {}
    scores, source = load_scores(args.scores, signature, len(keys), args.building, args.floor)
    world, details = reconstruct(keys, poses, scores, paths, args.building, args.floor, args.raw_root,
                                 args.predictions_root)
    details.update(source, candidate_signature=signature, scored_count=len(scores),
                   localized_count=sum(p is not None for p in world))
    details["localization_pct"] = 100 * details["localized_count"] / len(paths)
    if not world:
        details.update(status="no_edges" if len(keys) else "no_candidates", rotation_deg=None,
                       translation_m=None, gt_layout_iou=0., predicted_layout_iou=0.)
        return details, {}
    try:
        metrics, masks = evaluate(world, args.building, args.floor, args.raw_root, args.predictions_root, paths, args.seed)
    except Exception as exc:
        return dict(details, status="partial", pose_status="evaluation_failed", error=str(exc),
                    rotation_deg=None, translation_m=None, gt_layout_iou=None, predicted_layout_iou=None), {}
    status = "ok" if metrics["gt_layout_status"] == metrics["predicted_layout_status"] == "ok" else "partial"
    return dict(details, **metrics, status=status), masks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "candidates", "scores", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--building", required=True)
    p.add_argument("--floor", required=True)
    p.add_argument("--raw-root", type=Path, default=Path("../zind/data"))
    p.add_argument("--salve-root", type=Path, default=Path("../salve"))
    p.add_argument("--predictions-root", type=Path, default=Path("../salve/data/ZInD_HorizonNet_predictions"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    sys.path.insert(0, str(args.salve_root.resolve()))
    logging.disable(logging.INFO)  # Native RANSAC logs four messages for each of its 1000 samples.
    args.output.mkdir(parents=True, exist_ok=True)
    ident = f"{args.building}_{args.floor}"
    try:
        row, = [r for r in json.loads(args.manifest.read_text()) if (r["house"], r["floor"]) == (args.building, args.floor)]
        if args.candidates.stem != ident:
            raise ValueError("candidate filename must identify its manifest floor")
        details, masks = run(args, row)
        for kind, mask in masks.items():
            path = args.output / (ident + "_" + kind + ".npz")
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **mask)
            tmp.replace(path)
            details[kind + "_mask"] = path.name
    except Exception as exc:
        import traceback
        details = dict(status="evaluation_failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    details.update(building=args.building, floor=args.floor)
    write_json(args.output / (ident + ".json"), details)
    print(ident, details["status"], details.get("error", ""), flush=True)
    return int(details["status"] in ("partial", "evaluation_failed", "missing_scores"))


if __name__ == "__main__":
    sys.exit(main())
