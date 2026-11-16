"""Validation-only operating point scans without rerunning model inference."""
from __future__ import annotations

from .adapters import prediction_record, probability_candidates
from .metrics import evaluate_pairs, summarize_images
from portallayout.utils.room_feature_cache import fingerprint


def validate_budget_inputs(rows, salve):
    """Require an actual C fixed point and matching A/B/D calibration cohort."""
    methods = {row.get("source_method") for row in rows}
    if salve.get("source_method") != "C" or len(methods) != 1 or not methods <= {"A", "B", "D"}:
        raise ValueError("budget selection requires SALVe C and one A, B or D sweep")
    if salve.get("role") != "calibration" or not salve.get("protocol_sha256") or any(
            row.get("role") != "calibration" or row.get("protocol_sha256") != salve["protocol_sha256"] for row in rows):
        raise ValueError("budget selection requires the same frozen calibration protocol")
    comparable = ("image_count", "available_count", "fully_reviewed_available_images", "labels_sha256",
                  "cohort_fingerprint", "coverage_fingerprint", "categories", "door_state_policy", "threshold_iou",
                  "evaluation_code_sha256", "semantics_code_sha256")
    if any(salve.get(key) is None or row.get(key) != salve[key] for row in rows for key in comparable):
        raise ValueError("calibration coverage, categories, IoU or reviewed denominators differ")


def sweep_validation(labels, predictions, thresholds, categories=("door",), min_width=2, max_candidates=None):
    methods = {p.get("source_method") for p in predictions}
    if len(methods) != 1 or next(iter(methods), None) not in ("A", "B", "D"):
        raise ValueError("threshold sweep requires a single A, B or D source")
    method = next(iter(methods))
    rows = []
    for raw_threshold in thresholds:
        threshold = float(raw_threshold)
        if not 0 <= threshold <= 1: raise ValueError("threshold outside [0,1]")
        current = []
        for p in predictions:
            base = (p["pano_id"], p["house_id"], p["floor_id"], method)
            if p["status"] not in ("ok", "no_candidates"):
                current.append(prediction_record(*base, p["status"], error=p.get("error"))); continue
            if method in ("A", "B"):
                if "probability" not in p: raise ValueError("A/B sweep requires saved token probability")
                candidates, dropped = probability_candidates(p["probability"], threshold, min_width, max_candidates)
            else:
                base_threshold = p.get("threshold")
                if base_threshold is None or threshold < float(base_threshold):
                    raise ValueError("DQ sweep threshold cannot fall below exported peak threshold")
                candidates = [x for x in p["candidates"] if x.get("score") is not None and x["score"] >= threshold]
                candidates.sort(key=lambda x: (-x["score"], x["candidate_id"]))
                dropped = []
                if max_candidates is not None:
                    dropped = candidates[max_candidates:]
                    candidates = candidates[:max_candidates]
            current.append(prediction_record(*base, "ok" if candidates else "no_candidates", candidates,
                                             threshold=threshold, dropped_candidates=dropped))
        report = summarize_images(labels, current, categories=categories, threshold=.5)
        available = [r["pano_id"] for r in report["per_image"] if r["available"]]
        reviewed = [r["pano_id"] for r in report["per_image"] if r["available"] and r["fp_evaluable"]]
        rows.append({"threshold": threshold, "source_method": method,
                     "cohort_fingerprint": fingerprint(sorted(x["pano_id"] for x in labels)),
                     "coverage_fingerprint": fingerprint([sorted(available), sorted(reviewed)]),
                     **{k: v for k, v in report.items() if k != "per_image"}})
    return rows


def calibrate_common_matcher(pair_labels, view_labels, prediction_groups, decision_groups, protocol,
                             thresholds, max_far=.01, min_precision=.95, min_cross_recall=.1,
                             min_positive=30, min_negative=30, min_houses=10):
    """Choose one common matcher threshold from reviewed calibration houses.

    The requested decision files must be exported with matcher threshold 0;
    this is a separate shared matcher score, never a native SALVe score.
    """
    if set(prediction_groups) != {"A", "B", "C", "D"} or set(decision_groups) != set(prediction_groups):
        raise ValueError("common matcher calibration requires all four sources")
    if any(x["house_id"] not in set(protocol["calibration"]) for x in pair_labels):
        raise ValueError("matcher calibration may use only calibration houses")
    if not 0 <= max_far <= 1 or not 0 <= min_precision <= 1 or not 0 <= min_cross_recall <= 1:
        raise ValueError("invalid calibration constraints")
    reports, decisions = {}, {}
    for method in sorted(prediction_groups):
        if any(x.get("source_method") != method for x in prediction_groups[method]):
            raise ValueError("matcher calibration candidate sources do not match their declared method")
        records = decision_groups[method]
        if any(float(x.get("threshold", -1)) != 0 for x in records):
            raise ValueError("matcher calibration requires decision exports at threshold 0")
        decisions[method] = {x["pair_id"]: x for x in records}
        reports[method] = evaluate_pairs(pair_labels, view_labels, prediction_groups[method], records, ("door",), .5)
    eligible = [{x["pair_id"] for x in report["per_pair"] if x["eligible"]} for report in reports.values()]
    if any(s != eligible[0] for s in eligible[1:]):
        return {"status": "coverage_mismatch", "selected_threshold": None,
                "eligible_pair_counts": {m: r["eligible_pairs"] for m, r in reports.items()}}
    groups = {method: [row for row in report["per_pair"] if row["eligible"]] for method, report in reports.items()}
    support = {}
    for method, rows in groups.items():
        support[method] = {"positive": sum(r["label"] == "positive" for r in rows),
            "negative": sum(r["label"] == "negative" for r in rows),
            "cross_positive": sum(r["label"] == "positive" and r["relation_scope"] == "cross_complete_room" for r in rows),
            "houses": len({r["house_id"] for r in rows})}
    if any(x["positive"] < min_positive or x["negative"] < min_negative or x["houses"] < min_houses or not x["cross_positive"] for x in support.values()):
        return {"status": "insufficient_support", "selected_threshold": None, "support": support}
    scanned = []
    for t in thresholds:
        threshold = float(t)
        if not 0 <= threshold <= 1: raise ValueError("matcher threshold outside [0,1]")
        by_method = {}
        for method, rows in groups.items():
            counts = {"correct": 0, "wrong": 0, "indeterminate": 0, "other_category": 0,
                      "negative_accepted": 0, "cross_correct": 0}
            for row in rows:
                decision = decisions[method].get(row["pair_id"], {})
                score = decision.get("best_mutual_confidence")
                accepted = row.get("decision") == "accepted" and score is not None and float(score) >= threshold
                if not accepted: continue
                if row["label"] == "negative": counts["negative_accepted"] += 1
                elif row["status"] == "correct":
                    counts["correct"] += 1
                    if row["relation_scope"] == "cross_complete_room": counts["cross_correct"] += 1
                elif row["status"] == "other_valid_category": counts["other_category"] += 1
                elif row["status"] == "indeterminate_selected": counts["indeterminate"] += 1
                else: counts["wrong"] += 1
            s = support[method]
            denom = counts["correct"] + counts["wrong"] + counts["negative_accepted"]
            by_method[method] = {**counts, "far": counts["negative_accepted"] / s["negative"],
                "precision": counts["correct"] / denom if denom else None,
                "recall": counts["correct"] / s["positive"],
                "cross_recall": counts["cross_correct"] / s["cross_positive"]}
        feasible = all(x["far"] <= max_far and x["precision"] is not None and x["precision"] >= min_precision and
                       x["cross_recall"] >= min_cross_recall for x in by_method.values())
        scanned.append({"threshold": threshold, "feasible": feasible, "methods": by_method,
                        "mean_recall": sum(x["recall"] for x in by_method.values()) / len(by_method)})
    feasible = [x for x in scanned if x["feasible"]]
    selected = max(feasible, key=lambda x: (x["mean_recall"], x["threshold"])) if feasible else None
    return {"status": "selected" if selected else "calibration_infeasible",
            "selected_threshold": selected["threshold"] if selected else None,
            "support": support, "constraints": {"max_far": max_far, "min_precision": min_precision,
            "min_cross_recall": min_cross_recall, "min_positive": min_positive,
            "min_negative": min_negative, "min_houses": min_houses},
            "score_semantics": "shared_matcher_mutual_confidence_not_native_salve_score", "workpoints": scanned}
