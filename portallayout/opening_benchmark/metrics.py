"""Offline instance and pair metrics with explicit unknowns and denominators."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .circular import CircularInterval, circular_iou, endpoint_error_degrees, overlap_length
from .semantics import DOOR_POLICIES, closed_door, door_state, target_instance, unknown_target, visible_confirmed


AVAILABLE = frozenset(("ok", "no_candidates"))
TARGETS = frozenset(("door", "opening"))


def ratio(numerator, denominator):
    return None if denominator == 0 else float(numerator) / denominator


def instance_assignment(ground_truth, predictions, threshold=0.5):
    """Maximize valid matching cardinality, then sum IoU; deterministic ties."""
    if not 0 < float(threshold) <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    gt = sorted(ground_truth, key=lambda x: x["instance_id"])
    pred = sorted(predictions, key=lambda x: x["candidate_id"])
    if len({x["instance_id"] for x in gt}) != len(gt) or len({x["candidate_id"] for x in pred}) != len(pred):
        raise ValueError("duplicate instance or candidate ID")
    if not gt or not pred:
        return []
    ious = np.asarray([[circular_iou(CircularInterval.from_record(g), CircularInterval.from_record(p))
                        for p in pred] for g in gt], dtype=np.float64)
    valid = ious >= float(threshold)
    # One additional match dominates every possible total IoU improvement.
    weights = valid * (1.0 + ious / (min(len(gt), len(pred)) + 1.0))
    gi, pi = linear_sum_assignment(-weights)
    matches = []
    for g, p in zip(gi.tolist(), pi.tolist()):
        if valid[g, p]:
            a, b = gt[g], pred[p]
            matches.append({"instance_id": a["instance_id"], "candidate_id": b["candidate_id"],
                "gt_category": a["category"], "pred_category": b.get("category", "unknown"),
                "iou": float(ious[g, p]), "endpoint_error_degrees": endpoint_error_degrees(
                    CircularInterval.from_record(a), CircularInterval.from_record(b))})
    return matches


def _confirmed(instance):
    return visible_confirmed(instance)


def unresolved_target(instance, door_policy="open_only"):
    """An uncertain category or visibility cannot establish a negative pair."""
    return instance.get("category") in ("door", "opening", "unknown") and unknown_target(instance, door_policy)


def evaluate_image(label, prediction, categories=("door", "opening"), threshold=0.5, door_policy="open_only"):
    """Score a reviewed view without turning missing/uncertain regions into FP.

    All confirmed door/opening instances are assigned jointly even when the
    requested metric is stratified by one class. Other confirmed target types
    are ignored for the restricted metric. A source failure is not an empty
    detection and remains unavailable.
    """
    categories = frozenset(categories)
    if not categories or not categories <= TARGETS or door_policy not in DOOR_POLICIES:
        raise ValueError("categories must select door and/or opening")
    if label["pano_id"] != prediction["pano_id"]:
        raise ValueError("prediction and label refer to different panoramas")
    status = prediction["status"]
    base = {"pano_id": label["pano_id"], "house_id": label["house_id"], "status": status,
            "annotation_complete": label.get("annotation_complete", "unknown")}
    if status not in AVAILABLE:
        return dict(base, available=False, tp=None, fp=None, fn=None, matches=[], ignored=[],
                    candidate_count=None, fp_evaluable=False)
    candidates = prediction.get("candidates", [])
    if (status == "ok") != bool(candidates):
        raise ValueError("prediction status and candidate list disagree")
    instances = label.get("instances", [])
    target_gt = [x for x in instances if x.get("category") in TARGETS and target_instance(x, door_policy)]
    ignored_gt = [x for x in instances if unknown_target(x, door_policy)]
    closed_gt = [x for x in instances if closed_door(x)] if door_policy == "open_only" else []
    matches = instance_assignment(target_gt, candidates, threshold)
    gt_by_id = {x["instance_id"]: x for x in target_gt}
    matched_pred = {m["candidate_id"] for m in matches}
    wanted_matches = [m for m in matches if m["gt_category"] in categories]
    ignored = [{"candidate_id": m["candidate_id"], "reason": "confirmed_other_target_class"}
               for m in matches if m["gt_category"] not in categories]
    false_positive, incomplete, closed_fp = [], [], []
    for candidate in candidates:
        if candidate["candidate_id"] in matched_pred:
            continue
        interval = CircularInterval.from_record(candidate)
        if any(overlap_length(interval, CircularInterval.from_record(other)) > 0 for other in ignored_gt):
            ignored.append({"candidate_id": candidate["candidate_id"], "reason": "unknown_region"})
        elif label.get("annotation_complete") != "confirmed":
            incomplete.append(candidate["candidate_id"])
            ignored.append({"candidate_id": candidate["candidate_id"], "reason": "incomplete_annotation"})
        else:
            false_positive.append(candidate["candidate_id"])
            if any(circular_iou(interval, CircularInterval.from_record(x)) >= threshold for x in closed_gt):
                closed_fp.append(candidate["candidate_id"])
    target_count = sum(g["category"] in categories for g in target_gt)
    # Counts are valid over the evaluable regions. A fully unknown inventory
    # has no usable precision denominator; never treat absence as a negative.
    tp, fn = len(wanted_matches), target_count - len(wanted_matches)
    return dict(base, available=True, tp=tp, fp=len(false_positive), fn=fn,
                target_count=target_count, candidate_count=len(candidates), matches=matches,
                ignored=ignored, false_positive_ids=false_positive,
                closed_door_false_positive_ids=closed_fp,
                fp_evaluable=label.get("annotation_complete") == "confirmed",
                incomplete_candidate_count=len(incomplete),
                gt_width={k: CircularInterval.from_record(v).width for k, v in gt_by_id.items()},
                gt_attributes={k: {"category": v["category"], "width_turns": CircularInterval.from_record(v).width,
                    "wraps_seam": CircularInterval.from_record(v).wraps, "occlusion": v.get("occlusion", "unknown"),
                    "distance_proxy_camera_height": v.get("distance_proxy_camera_height")}
                    for k, v in gt_by_id.items()})


def summarize_images(labels, predictions, categories=("door", "opening"), threshold=0.5, door_policy="open_only"):
    methods = {p.get("source_method") for p in predictions}
    if len(methods) > 1:
        raise ValueError("one evaluation must contain only one source method")
    if methods == {"D"} and "opening" in categories:
        return {"status": "not_evaluated", "reason": "DQ original is door-only",
                "source_method": "D", "door_state_policy": door_policy, "categories": sorted(categories), "image_count": len(labels),
                "available_count": sum(p.get("status") in AVAILABLE for p in predictions),
                "recall": None, "precision": None, "f1": None, "per_image": []}
    pred_map = {p["pano_id"]: p for p in predictions}
    if len(pred_map) != len(predictions) or len({x["pano_id"] for x in labels}) != len(labels):
        raise ValueError("duplicate image identity")
    rows = []
    for label in labels:
        prediction = pred_map.get(label["pano_id"], {"pano_id": label["pano_id"],
            "status": "prediction_missing", "candidates": []})
        rows.append(evaluate_image(label, prediction, categories, threshold, door_policy))
    usable = [r for r in rows if r["available"]]
    available_ids = {r["pano_id"] for r in usable}
    def door_counts(selected):
        return dict(Counter(door_state(i) for x in selected for i in x.get("instances", [])
                            if i.get("category") == "door" and visible_confirmed(i)))
    tp, fp, fn = (sum(r[k] for r in usable) for k in ("tp", "fp", "fn"))
    complete = [r for r in usable if r["fp_evaluable"]]
    complete_tp, complete_fp, complete_fn = (sum(r[k] for r in complete) for k in ("tp", "fp", "fn"))
    recall = ratio(tp, tp + fn)
    precision = ratio(complete_tp, complete_tp + complete_fp)
    complete_recall = ratio(complete_tp, complete_tp + complete_fn)
    f1 = (None if precision is None or complete_recall is None or precision + complete_recall == 0
          else 2 * precision * complete_recall / (precision + complete_recall))
    if complete_tp == 0 and (complete_tp + complete_fp) and (complete_tp + complete_fn):
        f1 = 0.0
    endpoint = [m["endpoint_error_degrees"] for r in usable for m in r["matches"]
                if m["gt_category"] in categories and m["endpoint_error_degrees"] is not None]
    strata = defaultdict(lambda: [0, 0, set()])
    for row in usable:
        hit_ids = {m["instance_id"] for m in row["matches"] if m["gt_category"] in categories}
        for uid, attr in row["gt_attributes"].items():
            if attr["category"] not in categories: continue
            degrees = 360 * attr["width_turns"]
            distance = attr["distance_proxy_camera_height"]
            groups = ["width:<5.625deg" if degrees < 5.625 else "width:5.625-15deg" if degrees < 15 else "width:>=15deg",
                      "seam:" + ("crosses" if attr["wraps_seam"] else "does_not_cross"),
                      "occlusion:" + attr["occlusion"],
                      "distance_proxy:" + ("unknown" if distance is None else "<1.5" if distance < 1.5 else "1.5-3" if distance < 3 else ">=3")]
            for group in groups:
                strata[group][0] += int(uid in hit_ids); strata[group][1] += 1; strata[group][2].add(row["house_id"])
    return {"source_method": next(iter(methods), None), "door_state_policy": door_policy, "threshold_iou": float(threshold), "categories": sorted(categories),
            "image_count": len(rows), "available_count": len(usable),
            "status_counts": dict(Counter(r["status"] for r in rows)),
            "fully_reviewed_available_images": len(complete),
            "unknown_inventory_images": len(usable) - len(complete),
            "confirmed_visible_door_state_counts_manifest": door_counts(labels),
            "confirmed_visible_door_state_counts_available": door_counts([x for x in labels if x["pano_id"] in available_ids]),
            "tp": tp, "fp": fp, "fn": fn, "recall": recall, "precision": precision, "f1": f1,
            "precision_and_f1_denominator_scope": "fully_reviewed_available_images_only",
            "fully_reviewed_tp": complete_tp, "fully_reviewed_fp": complete_fp,
            "fully_reviewed_fn": complete_fn, "fully_reviewed_recall": complete_recall,
            "closed_door_false_positive_count": sum(len(r["closed_door_false_positive_ids"]) for r in usable),
            "candidate_per_available_image": ratio(sum(r["candidate_count"] for r in usable), len(usable)),
            "fp_per_fully_reviewed_image": ratio(sum(r["fp"] for r in complete), len(complete)),
            "unknown_or_incomplete_candidate_count": sum(len(r["ignored"]) for r in usable),
            "endpoint_errors_degrees": {"matched_instances": len(endpoint),
                "left_median": float(np.median([x["left"] for x in endpoint])) if endpoint else None,
                "right_median": float(np.median([x["right"] for x in endpoint])) if endpoint else None},
            "strata": {k: {"matched": v[0], "target_instances": v[1], "houses": len(v[2]),
                           "recall": ratio(v[0], v[1]),
                           "status": "exploratory_insufficient_support" if len(v[2]) < 10 or v[1] < 30 else "descriptive"}
                       for k, v in sorted(strata.items())},
            "distance_proxy_note": "ZInD local midpoint distance normalized by camera height, not meters",
            "per_image": rows}


def select_budget_workpoint(rows, budget, metric):
    """Select validation recall under candidate or FP/image budget."""
    if metric not in ("candidate_per_available_image", "fp_per_fully_reviewed_image"):
        raise ValueError("unsupported budget metric")
    if not math.isfinite(float(budget)) or budget < 0:
        raise ValueError("budget must be finite and nonnegative")
    usable = [r for r in rows if r.get(metric) is not None and r.get("recall") is not None]
    feasible = [r for r in usable if r[metric] <= budget + 1e-12]
    if not feasible:
        closest = min(usable, key=lambda r: (abs(r[metric] - budget), -r["recall"], r["threshold"])) if usable else None
        return {"status": "no_feasible_workpoint", "budget": float(budget), "closest": closest}
    best = min(feasible, key=lambda r: (-r["recall"], r[metric], r["threshold"]))
    return {"status": "selected", "budget": float(budget), "selected": best}


def union_candidates(predictions, dedup_iou=None):
    """Unranked union with stable source priority and optional score-free dedup."""
    if dedup_iou is not None and not 0 < float(dedup_iou) <= 1:
        raise ValueError("dedup IoU must be in (0, 1]")
    if not predictions or any(x["status"] not in AVAILABLE for x in predictions):
        raise ValueError("union requires available predictions from every source")
    if len({x["pano_id"] for x in predictions}) != 1:
        raise ValueError("union inputs must describe the same panorama")
    kept, dropped = [], []
    for prediction in predictions:
        source = prediction["source_method"]
        for original in prediction["candidates"]:
            candidate = dict(original, candidate_id=source + ":" + original["candidate_id"],
                             original_candidate_id=original["candidate_id"], source_method=source)
            duplicate = None
            if dedup_iou is not None:
                for earlier in kept:
                    if circular_iou(CircularInterval.from_record(candidate),
                                    CircularInterval.from_record(earlier)) >= dedup_iou:
                        duplicate = earlier["candidate_id"]
                        break
            if duplicate is None:
                kept.append(candidate)
            else:
                dropped.append({"candidate": candidate, "reason": "score_free_iou_dedup",
                                "kept_candidate_id": duplicate})
    return kept, dropped


def candidate_complementarity(labels, prediction_groups, threshold=.5, dedup_iou=None):
    """Offline door-only overlap and A+C/A+D union on the four-source cohort."""
    if set(prediction_groups) != {"A", "B", "C", "D"}:
        raise ValueError("complementarity requires A, B, C and D")
    maps = {}
    for method, predictions in prediction_groups.items():
        maps[method] = {x["pano_id"]: x for x in predictions}
        if len(maps[method]) != len(predictions) or any(x["source_method"] != method for x in predictions):
            raise ValueError("duplicate or incorrectly identified source predictions")
    counts, union = Counter(), {"A+C": Counter(), "A+D": Counter()}
    rows = []
    for label in labels:
        uid = label["pano_id"]
        source = {method: maps[method].get(uid) for method in maps}
        if any(x is None or x["status"] not in AVAILABLE for x in source.values()):
            counts["unavailable_images"] += 1
            rows.append({"pano_id": uid, "status": "source_unavailable"}); continue
        scores = {m: evaluate_image(label, p, categories=("door",), threshold=threshold)
                  for m, p in source.items()}
        hits = {m: {x["instance_id"] for x in r["matches"] if x["gt_category"] == "door"}
                for m, r in scores.items()}
        gt = {x["instance_id"] for x in label["instances"] if x.get("category") == "door" and target_instance(x)}
        counts["available_images"] += 1; counts["door_instances"] += len(gt)
        for uid_gt in gt:
            present = {m for m in maps if uid_gt in hits[m]}
            for method in ("A", "C", "D"):
                if present == {method}: counts[method + "_only"] += 1
            if not present: counts["four_methods_missed"] += 1
        union_rows = {}
        for other in ("C", "D"):
            name = "A+" + other
            merged, dropped = union_candidates([source["A"], source[other]], dedup_iou)
            pred = {"pano_id": uid, "status": "ok" if merged else "no_candidates", "candidates": merged}
            result = evaluate_image(label, pred, categories=("door",), threshold=threshold)
            union_hits = {x["instance_id"] for x in result["matches"] if x["gt_category"] == "door"}
            union[name]["additional_hit_instances"] += len(union_hits - hits["A"])
            union[name]["lost_hit_instances"] += len(hits["A"] - union_hits)
            union[name]["candidate_count"] += len(merged)
            union[name]["dropped_candidates"] += len(dropped)
            if result["fp_evaluable"] and scores["A"]["fp_evaluable"]:
                union[name]["fp_delta_fully_reviewed"] += result["fp"] - scores["A"]["fp"]
                union[name]["fp_evaluable_images"] += 1
            union_rows[name] = {"additional_hits": sorted(union_hits-hits["A"]),
                                "lost_hits": sorted(hits["A"]-union_hits),
                                "dropped_candidates": dropped}
        rows.append({"pano_id": uid, "status": "ok", "door_gt": sorted(gt),
                     "matched_by_method": {m: sorted(x) for m, x in hits.items()}, "unions": union_rows})
    return {"status": "offline_ground_truth_analysis", "category": "door", "door_state_policy": "open_only",
            "iou_threshold": float(threshold), "dedup_iou": dedup_iou,
            "counts": dict(counts), "unions": {k: dict(v) for k, v in union.items()}, "per_image": rows}


def evaluate_pairs(pair_labels, view_labels, view_predictions, decisions, categories=("door",), threshold=0.5):
    """Evaluate reviewed complete correspondence sets and frozen matcher output.

    ``pair_labels`` is offline-only. Decisions contain candidate IDs and never
    require GT. Unavailable frontend records are coverage failures, not empty
    outputs; successful empty candidate sets stay in the positive denominator.
    """
    categories = frozenset(categories)
    if not categories or not categories <= TARGETS:
        raise ValueError("invalid pair categories")
    methods = {x.get("source_method") for x in view_predictions}
    if len(methods) > 1:
        raise ValueError("one pair evaluation must contain one source method")
    if methods == {"D"} and "opening" in categories:
        return {"status": "not_evaluated", "reason": "DQ original is door-only",
                "source_method": "D", "door_state_policy": "open_only", "categories": sorted(categories), "manifest_pairs": len(pair_labels), "per_pair": []}
    labels = {x["pano_id"]: x for x in view_labels}
    predictions = {x["pano_id"]: x for x in view_predictions}
    results = {x["pair_id"]: x for x in decisions}
    if len(labels) != len(view_labels) or len(predictions) != len(view_predictions) or len(results) != len(decisions):
        raise ValueError("duplicate image or pair ID")
    if len({x["pair_id"] for x in pair_labels}) != len(pair_labels):
        raise ValueError("duplicate ground-truth pair")
    rows = []
    for pair in pair_labels:
        uid = pair["pair_id"]
        aid, bid = pair["pano_a"], pair["pano_b"]
        if aid == bid or aid not in labels or bid not in labels:
            raise ValueError("pair refers to invalid image labels")
        truth = pair.get("label", "unknown")
        if truth not in ("positive", "negative", "unknown"):
            raise ValueError("invalid pair label")
        row = {"pair_id": uid, "house_id": pair["house_id"], "relation_scope": pair.get("relation_scope", "unknown"),
               "label": truth, "status": "unknown", "eligible": False}
        if (truth == "unknown" or pair.get("review_status") != "confirmed" or
                pair.get("correspondence_complete") is not True):
            row["status"] = "unknown_or_unreviewed"; rows.append(row); continue
        corrs = pair.get("correspondences", [])
        if truth == "negative" and corrs:
            raise ValueError("negative pair must not have shared correspondences")
        if truth == "positive" and not corrs:
            row["status"] = "unknown_or_unreviewed"; rows.append(row); continue
        if truth == "negative" and any(labels[uid].get("annotation_complete") != "confirmed" or any(
                unresolved_target(x) for x in labels[uid]["instances"]) for uid in (aid, bid)):
            row["status"] = "unknown_or_unreviewed"; rows.append(row); continue
        inst_a = {x["instance_id"]: x for x in labels[aid]["instances"]}
        inst_b = {x["instance_id"]: x for x in labels[bid]["instances"]}
        target = [c for c in corrs if c.get("category") in categories and
                  c.get("instance_a") in inst_a and c.get("instance_b") in inst_b and
                  target_instance(inst_a[c["instance_a"]]) and target_instance(inst_b[c["instance_b"]])]
        if truth == "positive" and not target:
            unresolved = any(c.get("category") in categories and c.get("instance_a") in inst_a and c.get("instance_b") in inst_b and
                             (unknown_target(inst_a[c["instance_a"]]) or unknown_target(inst_b[c["instance_b"]])) for c in corrs)
            row["status"] = "door_state_or_visibility_unverified" if unresolved else "not_applicable_target_category"
            rows.append(row); continue
        p_a, p_b = predictions.get(aid), predictions.get(bid)
        if p_a is None or p_b is None or p_a["status"] not in AVAILABLE or p_b["status"] not in AVAILABLE:
            row["status"] = "frontend_unavailable"; rows.append(row); continue
        side_a = evaluate_image(labels[aid], p_a, categories=("door", "opening"), threshold=threshold)
        side_b = evaluate_image(labels[bid], p_b, categories=("door", "opening"), threshold=threshold)
        map_a = {m["instance_id"]: m["candidate_id"] for m in side_a["matches"]}
        map_b = {m["instance_id"]: m["candidate_id"] for m in side_b["matches"]}
        def structural_map(label, prediction, target_map):
            known_closed = [x for x in label["instances"] if closed_door(x)]
            available = [x for x in prediction["candidates"] if x["candidate_id"] not in set(target_map.values())]
            extra = instance_assignment(known_closed, available, threshold)
            return {**target_map, **{m["instance_id"]: m["candidate_id"] for m in extra}}
        structural_a = structural_map(labels[aid], p_a, map_a)
        structural_b = structural_map(labels[bid], p_b, map_b)
        valid_a = {x["instance_id"] for x in labels[aid]["instances"] if _confirmed(x)}
        valid_b = {x["instance_id"] for x in labels[bid]["instances"] if _confirmed(x)}
        if any(c["instance_a"] not in valid_a or c["instance_b"] not in valid_b for c in target):
            row["status"] = "correspondence_visibility_unverified"; rows.append(row); continue
        cats_a = {x["instance_id"]: x["category"] for x in labels[aid]["instances"]}
        cats_b = {x["instance_id"]: x["category"] for x in labels[bid]["instances"]}
        if any(cats_a[c["instance_a"]] != c["category"] or cats_b[c["instance_b"]] != c["category"] for c in target):
            raise ValueError("pair correspondence category mismatch")
        if len({c["instance_a"] for c in corrs}) != len(corrs) or len({c["instance_b"] for c in corrs}) != len(corrs):
            raise ValueError("ambiguous pair correspondences must remain unknown")
        row["eligible"] = True
        row["side_a_hit"] = bool(any(c["instance_a"] in map_a for c in target))
        row["side_b_hit"] = bool(any(c["instance_b"] in map_b for c in target))
        row["both_same_hit"] = bool(any(c["instance_a"] in map_a and c["instance_b"] in map_b for c in target))
        decision = results.get(uid, {"status": "unreported"})
        decision_status = decision.get("status")
        if decision_status not in ("accepted", "no_match", "no_candidates", "inference_failed", "unreported"):
            raise ValueError("invalid matcher decision status")
        row["decision"] = decision_status
        row["no_candidates"] = p_a["status"] == "no_candidates" or p_b["status"] == "no_candidates"
        if decision_status == "accepted":
            candidate_a, candidate_b = decision.get("candidate_a"), decision.get("candidate_b")
            if candidate_a not in {x["candidate_id"] for x in p_a["candidates"]} or candidate_b not in {x["candidate_id"] for x in p_b["candidates"]}:
                raise ValueError("matcher accepted a nonexistent candidate")
            selected_gt = {(ga, gb) for ga, ca in map_a.items() for gb, cb in map_b.items()
                           if ca == candidate_a and cb == candidate_b}
            actual = {(c["instance_a"], c["instance_b"]) for c in target}
            other = {(c["instance_a"], c["instance_b"]) for c in corrs if c.get("category") not in categories}
            row["correct"] = bool(selected_gt & actual)
            row["other_valid_category"] = bool(selected_gt & other)
            structural_selected = {(ga, gb) for ga, ca in structural_a.items() for gb, cb in structural_b.items()
                                   if ca == candidate_a and cb == candidate_b}
            other_closed = {(c["instance_a"], c["instance_b"]) for c in corrs if c.get("category") == "door" and
                            c.get("instance_a") in inst_a and c.get("instance_b") in inst_b and
                            (closed_door(inst_a[c["instance_a"]]) or closed_door(inst_b[c["instance_b"]]))}
            row["other_closed_door"] = bool(structural_selected & other_closed)
            ignored_a = {x["candidate_id"] for x in side_a["ignored"] if x["reason"] in ("unknown_region", "incomplete_annotation")}
            ignored_b = {x["candidate_id"] for x in side_b["ignored"] if x["reason"] in ("unknown_region", "incomplete_annotation")}
            indeterminate = truth == "positive" and (candidate_a in ignored_a or candidate_b in ignored_b)
            row["status"] = ("correct" if row["correct"] else "other_valid_category" if row["other_valid_category"]
                             else "other_closed_door" if row["other_closed_door"]
                             else "indeterminate_selected" if indeterminate else "accepted_not_target")
        else:
            row.update(correct=False, other_valid_category=False, other_closed_door=False, status=decision_status)
        rows.append(row)
    eligible = [r for r in rows if r["eligible"]]
    positives = [r for r in eligible if r["label"] == "positive"]
    negatives = [r for r in eligible if r["label"] == "negative"]
    hit = [r for r in positives if r["both_same_hit"]]
    correct = sum(r["correct"] for r in positives)
    scopes = {}
    for scope in sorted({r["relation_scope"] for r in rows}):
        group = [r for r in eligible if r["relation_scope"] == scope]
        pos = [r for r in group if r["label"] == "positive"]
        neg = [r for r in group if r["label"] == "negative"]
        matched = [r for r in pos if r["both_same_hit"]]
        scopes[scope] = {"positive_pairs": len(pos), "negative_pairs": len(neg),
            "pair_candidate_recall": ratio(len(matched), len(pos)),
            "conditional_top1": ratio(sum(r["correct"] for r in matched), len(matched)),
            "positive_top1": ratio(sum(r["correct"] for r in pos), len(pos)),
            "negative_false_acceptance": ratio(sum(r["decision"] == "accepted" for r in neg), len(neg)),
            "negative_rejection": ratio(sum(r["decision"] in ("no_match", "no_candidates") for r in neg), len(neg))}
    return {"source_method": next(iter(methods), None), "door_state_policy": "open_only", "categories": sorted(categories), "iou_threshold": float(threshold),
            "manifest_pairs": len(rows), "eligible_pairs": len(eligible),
            "status_counts": dict(Counter(r["status"] for r in rows)),
            "positive_pairs": len(positives), "negative_pairs": len(negatives),
            "single_side_recall": ratio(sum(r["side_a_hit"] + r["side_b_hit"] for r in positives), 2 * len(positives)),
            "pair_candidate_recall": ratio(len(hit), len(positives)),
            "conditional_top1": ratio(sum(r["correct"] for r in hit), len(hit)),
            "positive_top1": ratio(correct, len(positives)),
            "negative_false_acceptance": ratio(sum(r["decision"] == "accepted" for r in negatives), len(negatives)),
            "negative_rejection": ratio(sum(r["decision"] in ("no_match", "no_candidates") for r in negatives), len(negatives)),
            "other_valid_category": sum(r["other_valid_category"] for r in positives),
            "other_closed_door": sum(r["other_closed_door"] for r in positives),
            "no_candidates": sum(r["no_candidates"] for r in eligible), "per_scope": scopes, "per_pair": rows}


def evaluate_pose(pair_labels, decisions):
    """Offline errors for already-selected B-to-A transforms in the same frame."""
    by_pair = {x["pair_id"]: x for x in decisions}
    if len(by_pair) != len(decisions): raise ValueError("duplicate pose decision")
    expected_spec = {"frame": "bi_panorama_local_xz", "units": "camera_height_normalized", "direction": "B_to_A"}
    rows = []
    def matrix(value):
        result = np.asarray(value, dtype=float)
        if result.shape != (3, 3) or not np.isfinite(result).all() or not np.allclose(result[2], [0, 0, 1]):
            raise ValueError("invalid 2D pose matrix")
        linear = result[:2, :2]
        scale2 = np.linalg.det(linear)
        if scale2 <= 0 or not np.allclose(linear.T @ linear, np.eye(2) * scale2, atol=1e-4, rtol=1e-4):
            raise ValueError("pose must be an orientation-preserving similarity")
        return result
    for truth in pair_labels:
        if truth.get("label") != "positive" or truth.get("review_status") != "confirmed": continue
        row = {"pair_id": truth["pair_id"], "house_id": truth["house_id"], "status": "gt_unavailable"}
        gt_value = truth.get("T_B_to_A_gt")
        if gt_value is None:
            rows.append(row); continue
        if truth.get("pose_coordinate_spec") != expected_spec:
            raise ValueError("GT pose coordinate contract must be explicit and match prediction")
        gt = matrix(gt_value)
        decision = by_pair.get(truth["pair_id"], {})
        if decision.get("pose_status") != "valid" or decision.get("T_B_to_A") is None:
            row["status"] = "prediction_unavailable"; rows.append(row); continue
        if decision.get("pose_coordinate_spec") != expected_spec:
            raise ValueError("predicted pose coordinate contract mismatch")
        estimate = matrix(decision["T_B_to_A"])
        angle = lambda t: math.atan2(t[1, 0], t[0, 0])
        delta = (angle(estimate) - angle(gt) + math.pi) % (2*math.pi) - math.pi
        row.update(status="evaluated", rotation_error_degrees=abs(math.degrees(delta)),
                   translation_error_camera_heights=float(np.linalg.norm(estimate[:2, 2]-gt[:2, 2])))
        rows.append(row)
    available = [r for r in rows if r["status"] == "evaluated"]
    eligible = [r for r in rows if r["status"] != "gt_unavailable"]
    return {"scope": "offline_structural_positive_pairs_all_door_states_not_open_door_main_metric",
            "coordinate_spec": expected_spec, "positive_pairs": len(rows), "gt_available_pairs": len(eligible),
            "pose_evaluated_pairs": len(available), "pose_coverage": ratio(len(available), len(eligible)),
            "rotation_median_degrees": float(np.median([r["rotation_error_degrees"] for r in available])) if available else None,
            "translation_median_camera_heights": float(np.median([r["translation_error_camera_heights"] for r in available])) if available else None,
            "status_counts": dict(Counter(r["status"] for r in rows)), "per_pair": rows}


def bootstrap_recall_difference(rows_a, rows_b, iterations=2000, seed=123):
    """House-cluster paired bootstrap, comparing per-image TP/FN counts."""
    a = {r["pano_id"]: r for r in rows_a}
    b = {r["pano_id"]: r for r in rows_b}
    if len(a) != len(rows_a) or len(b) != len(rows_b) or set(a) != set(b):
        raise ValueError("paired bootstrap requires identical unique image IDs")
    houses = defaultdict(lambda: [0, 0, 0, 0])
    for key in sorted(a):
        x, y = a[key], b[key]
        if not x["available"] or not y["available"]:
            continue
        if x["house_id"] != y["house_id"] or x["tp"] + x["fn"] != y["tp"] + y["fn"]:
            raise ValueError("paired samples have inconsistent house or GT denominator")
        z = houses[x["house_id"]]
        z[0] += x["tp"]; z[1] += x["fn"]; z[2] += y["tp"]; z[3] += y["fn"]
    values = np.asarray([houses[k] for k in sorted(houses)], dtype=np.int64)
    total = int((values[:, 0] + values[:, 1]).sum()) if len(values) else 0
    if len(values) < 10 or total < 30:
        return {"status": "insufficient_support", "house_count": len(values), "target_count": total}
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(iterations):
        sums = values[rng.integers(0, len(values), size=len(values))].sum(axis=0)
        if sums[0] + sums[1] and sums[2] + sums[3]:
            diffs.append(sums[0] / (sums[0] + sums[1]) - sums[2] / (sums[2] + sums[3]))
    if not diffs:
        return {"status": "no_valid_resamples", "house_count": len(values), "target_count": total}
    return {"status": "ok", "house_count": len(values), "target_count": total,
            "iterations": iterations, "valid_iterations": len(diffs), "seed": seed,
            "ci95": [float(x) for x in np.percentile(diffs, [2.5, 97.5])]}


def bootstrap_pair_differences(rows_a, rows_b, iterations=2000, seed=123):
    """House-paired bootstrap for pair-level rates and their actual denominators."""
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    a, b = ({x["pair_id"]: x for x in rows} for rows in (rows_a, rows_b))
    if len(a) != len(rows_a) or len(b) != len(rows_b) or set(a) != set(b):
        raise ValueError("paired bootstrap requires identical unique pair IDs")
    houses = defaultdict(lambda: np.zeros((2, 8), dtype=np.int64))
    support_houses = {key: set() for key in ("positive", "negative", "hit_a", "hit_b")}
    for pair_id in sorted(a):
        x, y = a[pair_id], b[pair_id]
        if any(x.get(k) != y.get(k) for k in ("house_id", "label", "eligible", "relation_scope")):
            raise ValueError("paired reports differ in pair identity or eligibility")
        if not x["eligible"]: continue
        house, label = x["house_id"], x["label"]
        if label not in ("positive", "negative"): raise ValueError("eligible pair label is not known")
        support_houses[label].add(house)
        for index, row in enumerate((x, y)):
            values = houses[house][index]
            if label == "positive":
                values[0] += 1
                values[1] += int(row["side_a_hit"]) + int(row["side_b_hit"])
                values[2] += int(row["both_same_hit"])
                values[3] += int(row["both_same_hit"] and row["correct"])
                values[4] += int(row["correct"])
                if row["both_same_hit"]: support_houses["hit_a" if index == 0 else "hit_b"].add(house)
            else:
                values[5] += 1
                values[6] += int(row["decision"] == "accepted")
                values[7] += int(row["decision"] in ("no_match", "no_candidates"))
    values = np.asarray([houses[k] for k in sorted(houses)], dtype=np.int64).reshape((-1, 2, 8))
    total = values.sum(axis=0)
    rates = {
        "single_side_recall": (1, 0, 2, "positive"),
        "pair_candidate_recall": (2, 0, 1, "positive"),
        "conditional_top1": (3, 2, 1, "hit"),
        "positive_top1": (4, 0, 1, "positive"),
        "negative_false_acceptance": (6, 5, 1, "negative"),
        "negative_rejection": (7, 5, 1, "negative"),
    }
    rng = np.random.default_rng(seed)
    draws = {key: [] for key in rates}
    if len(values):
        for _ in range(iterations):
            sums = values[rng.integers(0, len(values), size=len(values))].sum(axis=0)
            for key, (numerator, denominator, factor, _) in rates.items():
                if sums[0, denominator] and sums[1, denominator]:
                    draws[key].append(float(sums[0, numerator] / (factor * sums[0, denominator]) -
                                            sums[1, numerator] / (factor * sums[1, denominator])))
    results = {}
    for key, (numerator, denominator, factor, role) in rates.items():
        denom_a, denom_b = int(total[0, denominator]), int(total[1, denominator])
        houses_a = len(support_houses["hit_a" if role == "hit" else role])
        houses_b = len(support_houses["hit_b" if role == "hit" else role])
        difference = (None if not denom_a or not denom_b else float(
            total[0, numerator] / (factor * denom_a) - total[1, numerator] / (factor * denom_b)))
        supported = min(denom_a, denom_b) >= 30 and min(houses_a, houses_b) >= 10
        status = "insufficient_support" if not supported else "ok" if draws[key] else "no_valid_resamples"
        results[key] = {"status": status, "difference": difference,
            "denominators": [denom_a, denom_b], "houses": [houses_a, houses_b],
            "valid_iterations": len(draws[key]),
            "ci95": [float(x) for x in np.percentile(draws[key], [2.5, 97.5])] if status == "ok" else None}
    return {"house_count": len(values), "iterations": iterations, "seed": seed,
            "difference_direction": "first_minus_second", "metrics": results}
