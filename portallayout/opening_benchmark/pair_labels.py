"""Offline pair review and conservative candidate assignment supervision."""
from __future__ import annotations

import numpy as np

from portallayout.datasets.zind_pair_mining import relative_zind_transform
from .circular import CircularInterval, overlap_length
from .matcher import validate_pair_input
from .metrics import instance_assignment, unresolved_target
from .semantics import closed_door, target_instance, unknown_target, visible_confirmed


def pair_review_template(pair_inputs, labels):
    views = {x["pano_id"]: x for x in labels}
    if len(views) != len(labels): raise ValueError("duplicate label image")
    result = []
    for pair in pair_inputs:
        validate_pair_input(pair)
        a, b = views[pair["pano_a"]], views[pair["pano_b"]]
        if a["house_id"] != pair["house_id"] or b["house_id"] != pair["house_id"]:
            raise ValueError("pair/label house mismatch")
        same_complete = a["complete_room_id"] == b["complete_room_id"]
        same_partial = a["partial_room_id"] == b["partial_room_id"]
        scope = "same_partial" if same_complete and same_partial else "same_complete_different_partial" if same_complete else "cross_complete_room"
        choices = lambda label: [{"instance_id": i["instance_id"], "category": i["category"],
                                  "visibility": i["visibility"], "review_status": i["review_status"],
                                  "door_state": i.get("door_state", "unknown") if i["category"] == "door" else None}
                                 for i in label["instances"] if i["category"] in ("door", "opening")]
        result.append({"schema_version": "opening-benchmark.pair-label.v1", "pair_id": pair["pair_id"],
            "pano_a": pair["pano_a"], "pano_b": pair["pano_b"], "house_id": pair["house_id"],
            "floor_id": pair["floor_id"], "relation_scope": scope, "label": "unknown",
            "review_status": "unreviewed", "correspondence_complete": False, "correspondences": [],
            "instance_choices_a": choices(a), "instance_choices_b": choices(b)})
        pa, pb = a.get("offline_pose_source", {}), b.get("offline_pose_source", {})
        if (isinstance(pa.get("floor_plan_transformation"), dict) and isinstance(pb.get("floor_plan_transformation"), dict) and
                pa.get("camera_height") == 1 and pb.get("camera_height") == 1):
            try:
                transform = relative_zind_transform(pa["floor_plan_transformation"], pb["floor_plan_transformation"])
                reflection = np.diag([-1., 1., 1.])
                converted = reflection @ transform @ reflection
                if not np.isfinite(converted).all(): raise ValueError("nonfinite pose")
                result[-1]["T_B_to_A_gt"] = converted.tolist()
                result[-1]["pose_coordinate_spec"] = {"frame": "bi_panorama_local_xz", "units": "camera_height_normalized", "direction": "B_to_A"}
                result[-1]["pose_source"] = "zind_local_to_floor_converted_offline"
            except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
                result[-1]["pose_source"] = "unavailable"
    return result


def apply_pair_review(template, review, labels):
    if review.get("pair_id") != template["pair_id"]:
        raise ValueError("pair review identity mismatch")
    if not str(review.get("reviewer", "")).strip() or not str(review.get("reviewed_at", "")).strip():
        raise ValueError("pair reviewer and timestamp are required")
    kind = review.get("label")
    if kind not in ("positive", "negative", "unknown") or type(review.get("correspondence_complete")) is not bool:
        raise ValueError("pair label and completeness must be explicit")
    correspondences = review.get("correspondences")
    if not isinstance(correspondences, list): raise ValueError("pair correspondences must be a list")
    if kind == "positive" and not correspondences: raise ValueError("positive pair needs correspondences")
    if kind == "negative" and correspondences: raise ValueError("negative pair cannot have correspondences")
    if kind != "unknown" and not review["correspondence_complete"]:
        raise ValueError("known pair requires a complete correspondence set")
    left = {i["instance_id"]: i for i in labels[template["pano_a"]]["instances"]}
    right = {i["instance_id"]: i for i in labels[template["pano_b"]]["instances"]}
    if kind == "negative":
        for uid, entries in ((template["pano_a"], left), (template["pano_b"], right)):
            if labels[uid].get("annotation_complete") != "confirmed":
                raise ValueError("negative pair requires both image inventories to be reviewed complete")
            if any(unresolved_target(i) for i in entries.values()):
                raise ValueError("negative pair cannot contain unknown target instances")
    a_ids, b_ids = [], []
    for c in correspondences:
        if c.get("instance_a") not in left or c.get("instance_b") not in right:
            raise ValueError("pair correspondence references nonexistent instance")
        a, b = left[c["instance_a"]], right[c["instance_b"]]
        if (a["review_status"] != "confirmed" or b["review_status"] != "confirmed" or
                a["visibility"] != "visible" or b["visibility"] != "visible"):
            raise ValueError("correspondence endpoints require confirmed visible instances")
        if c.get("category") not in ("door", "opening") or a["category"] != c["category"] or b["category"] != c["category"]:
            raise ValueError("pair correspondence category mismatch")
        a_ids.append(c["instance_a"]); b_ids.append(c["instance_b"])
    if len(set(a_ids)) != len(a_ids) or len(set(b_ids)) != len(b_ids):
        raise ValueError("ambiguous one-to-many physical correspondence")
    result = {k: v for k, v in template.items() if k not in ("instance_choices_a", "instance_choices_b")}
    result.update(label=kind, correspondence_complete=review["correspondence_complete"],
                  correspondences=correspondences, review_status="confirmed" if kind != "unknown" else "unknown",
                  reviewer=review["reviewer"], reviewed_at=review["reviewed_at"], note=str(review.get("note", "")))
    return result


def assignment_targets(pair, label_a, label_b, prediction_a, prediction_b, threshold=.5):
    """GT is used here offline only. Missing correct candidates remain unknown."""
    if pair.get("review_status") != "confirmed" or pair.get("correspondence_complete") is not True:
        raise ValueError("pair must have a reviewed complete correspondence set")
    if pair.get("label") not in ("positive", "negative"):
        raise ValueError("unknown pairs have no assignment targets")
    if (pair["pano_a"] != label_a["pano_id"] or pair["pano_b"] != label_b["pano_id"] or
            prediction_a["pano_id"] != pair["pano_a"] or prediction_b["pano_id"] != pair["pano_b"]):
        raise ValueError("pair, label and prediction identities disagree")
    if any(p["status"] not in ("ok", "no_candidates") for p in (prediction_a, prediction_b)):
        raise ValueError("candidate source unavailable")
    instances_a = [x for x in label_a["instances"] if target_instance(x)]
    instances_b = [x for x in label_b["instances"] if target_instance(x)]
    pred_a, pred_b = prediction_a["candidates"], prediction_b["candidates"]
    ma = instance_assignment(instances_a, pred_a, threshold)
    mb = instance_assignment(instances_b, pred_b, threshold)
    def maps(matches, preds):
        index = {p["candidate_id"]: i for i, p in enumerate(preds)}
        return ({m["instance_id"]: index[m["candidate_id"]] for m in matches},
                {index[m["candidate_id"]]: m["instance_id"] for m in matches})
    g2a, a2g = maps(ma, pred_a); g2b, b2g = maps(mb, pred_b)
    corrs = pair.get("correspondences", [])
    if (pair["label"] == "positive" and not corrs) or (pair["label"] == "negative" and corrs):
        raise ValueError("pair label and correspondence set disagree")
    valid_a = {x["instance_id"]: x for x in label_a["instances"] if visible_confirmed(x)}
    valid_b = {x["instance_id"]: x for x in label_b["instances"] if visible_confirmed(x)}
    for corr in corrs:
        a, b, category = valid_a.get(corr["instance_a"]), valid_b.get(corr["instance_b"]), corr.get("category")
        if a is None or b is None or category not in ("door", "opening") or a["category"] != category or b["category"] != category:
            raise ValueError("pair correspondence is not a reviewed visible same-category instance")
    if pair["label"] == "negative":
        for label in (label_a, label_b):
            if label.get("annotation_complete") != "confirmed" or any(unresolved_target(x) for x in label["instances"]):
                raise ValueError("negative pair requires complete, non-unknown target inventories")
    structural_ab = {x["instance_a"]: x["instance_b"] for x in corrs}
    structural_ba = {x["instance_b"]: x["instance_a"] for x in corrs}
    if len(structural_ab) != len(corrs) or len(structural_ba) != len(corrs):
        raise ValueError("ambiguous pair correspondence")
    eligible = [x for x in corrs if target_instance(valid_a[x["instance_a"]]) and target_instance(valid_b[x["instance_b"]])]
    ab = {x["instance_a"]: x["instance_b"] for x in eligible}
    ba = {x["instance_b"]: x["instance_a"] for x in eligible}
    excluded_a = set(structural_ab) - set(ab)
    excluded_b = set(structural_ba) - set(ba)
    def side(label, predictions, index_to_gt, other_map, links, excluded):
        targets = []
        unknown = [x for x in label["instances"] if unknown_target(x) or closed_door(x)]
        for index, pred in enumerate(predictions):
            gt_id = index_to_gt.get(index)
            if gt_id is not None:
                if gt_id in excluded: targets.append(-2)
                elif gt_id not in links: targets.append(-1)
                else: targets.append(other_map.get(links[gt_id], -2))
            elif label.get("annotation_complete") == "confirmed" and not any(
                    overlap_length(CircularInterval.from_record(pred), CircularInterval.from_record(x)) > 0 for x in unknown):
                targets.append(-1)
            else:
                targets.append(-2)
        return targets
    return side(label_a, pred_a, a2g, g2b, ab, excluded_a), side(label_b, pred_b, b2g, g2a, ba, excluded_b)
