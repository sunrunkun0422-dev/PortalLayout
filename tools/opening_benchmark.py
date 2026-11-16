#!/usr/bin/env python3
"""Prepare, adapt, train and evaluate the auditable opening comparison."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from portallayout.datasets.zind_floor_dataset import safe_path
from portallayout.opening_benchmark.adapters import prediction_record, salve_candidates
from portallayout.opening_benchmark.circular import CircularInterval
from portallayout.opening_benchmark.data import (apply_review, house_protocol, iter_house_panos,
    public_input, record_reviewed_open_assumption, select_development, stable_order, validate_public_input)
from portallayout.opening_benchmark.io import read_json, read_jsonl, write_jsonl
from portallayout.opening_benchmark.metrics import (candidate_complementarity, evaluate_pairs, evaluate_pose,
    bootstrap_pair_differences, bootstrap_recall_difference, select_budget_workpoint, summarize_images, union_candidates)
from portallayout.utils.room_feature_cache import content_hash, fingerprint, write_json_atomic


def new_dir(path):
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise ValueError("output directory must be new or empty: " + str(path))
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_house_labels(raw_root, houses):
    labels, missing, hashes = [], [], {}
    for house in sorted(set(map(str, houses))):
        path = safe_path(raw_root, house + "/zind_data.json")
        if not path.is_file():
            missing.append(house); continue
        hashes[house] = content_hash(path)
        labels.extend(iter_house_panos(house, read_json(path)))
    return labels, missing, hashes


def prepare_dev(args):
    cohort = read_json(args.cohort)
    expected, manifest_hashes = set(), {}
    for item in cohort["cohort"]:
        path = Path(args.manifest_dir) / (item["floor_uid"] + ".json")
        manifest_hashes[item["floor_uid"]] = content_hash(path)
        manifest = read_json(path)
        for row in manifest["observations"]:
            path_str = row["rgb"]["relative_path"]
            if path_str in expected:
                raise ValueError("duplicate image in cohort")
            expected.add(path_str)
    labels, missing, source_hashes = get_house_labels(args.raw_root, [x["house_id"] for x in cohort["cohort"]])
    if missing:
        raise ValueError("missing raw houses: " + ", ".join(missing))
    candidates = [x for x in labels if x["pano_id"] in expected]
    if len(candidates) != len(expected) or len({x["pano_id"] for x in candidates}) != len(expected):
        raise ValueError("cannot join cohort and raw annotation by unique full image path")
    sample = select_development(candidates, count=args.count, min_houses=args.min_houses,
                                max_per_house=args.max_per_house, seed=args.seed)
    out = new_dir(args.output)
    inputs = [public_input(x) for x in sample]
    write_jsonl(out / "inputs.jsonl", inputs)
    write_jsonl(out / "labels.unreviewed.jsonl", sample)
    from portallayout.opening_benchmark.matcher import make_public_pairs
    from portallayout.opening_benchmark.pair_labels import pair_review_template
    pairs = make_public_pairs(inputs)
    write_jsonl(out / "pairs.inputs.jsonl", pairs)
    write_jsonl(out / "pair_review_template.jsonl", pair_review_template(pairs, sample))
    from portallayout.opening_benchmark.review import make_review_package
    review = make_review_package(sample, args.raw_root, out / "review")
    labels_count = Counter(i["category"] for x in sample for i in x["instances"])
    summary = {"schema_version": "opening-benchmark.development.v1", "status": "prepared_not_reviewed",
        "seed": args.seed, "selected_images": len(sample), "selected_houses": len({x["house_id"] for x in sample}),
        "source_cohort_images": len(candidates), "source_cohort_sha256": content_hash(args.cohort),
        "source_floor_manifests_fingerprint": fingerprint(manifest_hashes),
        "source_annotation_sha256": {x["house_id"]: source_hashes[x["house_id"]] for x in sample},
        "raw_annotation_instances_unreviewed": dict(labels_count), "review": review,
        "public_image_pairs": len(pairs), "pair_relations": "unreviewed_unknown",
        "artifacts_sha256": {name: content_hash(out / name) for name in
            ("inputs.jsonl", "labels.unreviewed.jsonl", "pairs.inputs.jsonl", "pair_review_template.jsonl")},
        "unreviewed_empty_is_confirmed_negative": False, "formal_performance_evaluated": False}
    write_json_atomic(out / "summary.json", summary)
    return summary


def prepare_protocol(args):
    partition = read_json(args.partition)
    audit = read_json(args.exposure_audit) if args.exposure_audit else {}
    complete = audit.get("complete") is True
    if complete and (not audit.get("evidence") or not isinstance(audit.get("exposed_houses"), list)):
        raise ValueError("completed exposure audit requires evidence and exposed_houses")
    result = house_protocol(partition, audit.get("exposed_houses", []), complete, args.seed)
    result["partition_sha256"] = content_hash(args.partition)
    result["exposure_audit_sha256"] = content_hash(args.exposure_audit) if args.exposure_audit else None
    result["exposure_audit_is_declaration"] = bool(args.exposure_audit)
    if Path(args.output).exists(): raise ValueError("refusing to overwrite protocol")
    write_json_atomic(args.output, result)
    return {"test_freshness_status": result["test_freshness_status"],
            "role_house_counts": {k: len(result[k]) for k in ("fit", "selection", "calibration", "test_candidate")}}


def audit_dev_coverage(args):
    """Report unreviewed annotation proxies, never count them as confirmed negatives."""
    if args.additional_fit_houses < 1: raise ValueError("additional fit house count must be positive")
    cohort = read_json(args.cohort)["cohort"]
    cohort_houses = {x["house_id"] for x in cohort}
    protocol = read_json(args.protocol)
    candidates = set(protocol["fit"]) - cohort_houses
    extra = sorted(candidates, key=lambda x: (stable_order(args.seed, x), x))[:args.additional_fit_houses]
    first, missing_first, hashes_first = get_house_labels(args.raw_root, cohort_houses)
    second, missing_second, hashes_second = get_house_labels(args.raw_root, extra)
    sample = read_jsonl(args.sample_labels)
    def empty(rows):
        return sum(not any(i["category"] in ("door", "opening") for i in x["instances"]) for x in rows)
    targets = [i for x in sample for i in x["instances"] if i["category"] in ("door", "opening")]
    result = {"schema_version": "opening-benchmark.dev-coverage.v1", "status": "raw_label_proxy_only",
        "sampling_seed": args.seed, "development_sample": {"houses": len({x["house_id"] for x in sample}),
            "images": len(sample), "raw_no_door_or_opening": empty(sample),
            "raw_seam_target_instances": sum(i["wraps_seam"] for i in targets),
            "raw_target_instances_under_5_625_degrees": sum(CircularInterval.from_record(i).width * 360 < 5.625 for i in targets),
            "labels_sha256": content_hash(args.sample_labels)},
        "r01_all_raw_views": {"houses_requested": len(cohort_houses), "missing_houses": missing_first,
            "images": len(first), "raw_no_door_or_opening": empty(first),
            "source_annotation_hashes_fingerprint": fingerprint(hashes_first), "cohort_sha256": content_hash(args.cohort)},
        "additional_fit_houses": {"houses_requested": len(extra), "house_ids": extra,
            "missing_houses": missing_second, "images": len(second), "raw_no_door_or_opening": empty(second),
            "source_annotation_hashes_fingerprint": fingerprint(hashes_second),
            "selection": "first {} non-R01 fit houses by stable hash seed {}".format(args.additional_fit_houses, args.seed),
            "protocol_sha256": content_hash(args.protocol)},
        "limitation": "Counts only raw annotations. They do not establish visibility, confirmed negatives, prevalence outside these houses, or detector performance."}
    if Path(args.output).exists(): raise ValueError("refusing to overwrite coverage report")
    write_json_atomic(args.output, result)
    return {k: {x: y for x, y in result[k].items() if x not in ("house_ids",)}
            for k in ("development_sample", "r01_all_raw_views", "additional_fit_houses")}


def audit_historical_test(args):
    """Conservatively list known previous test access; never claim a complete audit."""
    rows, partition, report = read_jsonl(args.manifest), read_json(args.partition), read_json(args.report)
    if any(x.get("split") != "test" for x in rows) or report.get("dataset", {}).get("split") != "test":
        raise ValueError("historical sources must describe the test split")
    houses = {str(x["house_id"]) for x in rows}
    official = set(map(str, partition["test"]))
    images = {x["view_"+side]["image_path"] for x in rows for side in ("A", "B")}
    if report["dataset"].get("manifestPairCount") != len(rows) or report["dataset"].get("evaluatedUniqueViewCount") != len(images):
        raise ValueError("historical report does not cover the declared pair/image manifest")
    if houses - official:
        raise ValueError("historical test manifest has houses outside current official test split")
    result = {"schema_version": "opening-benchmark.exposure-audit.v1", "complete": False,
        "exposed_houses": sorted(houses), "exposure_kind": "conservative_prior_evaluation_access_not_training_proof",
        "counts": {"historical_pairs": len(rows), "historical_unique_images": len(images),
                   "historical_test_houses": len(houses), "official_test_houses": len(official),
                   "remaining_candidate_houses": len(official - houses)},
        "evidence": [{"path": str(Path(p).resolve()), "sha256": content_hash(p)}
                     for p in (args.manifest, args.partition, args.report)],
        "limitation": "other previous data access and all checkpoint pretraining exposure remain unaudited"}
    if Path(args.output).exists(): raise ValueError("refusing to overwrite exposure audit")
    write_json_atomic(args.output, result)
    return {"complete": False, **result["counts"], "exposure_kind": result["exposure_kind"]}


def export_labels(args):
    protocol = read_json(args.protocol)
    out = new_dir(args.output)
    reports = {}
    for role in args.roles:
        labels, missing, hashes = get_house_labels(args.raw_root, protocol[role])
        ids = [x["pano_id"] for x in labels]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate full image identities require explicit resolution")
        write_jsonl(out / (role + ".inputs.jsonl"), [public_input(x) for x in labels])
        write_jsonl(out / (role + ".labels.unreviewed.jsonl"), labels)
        reports[role] = {"houses_requested": len(protocol[role]), "missing_houses": missing,
                         "images": len(labels), "source_annotation_sha256": hashes}
    result = {"schema_version": "opening-benchmark.label-export.v1", "status": "unreviewed",
              "protocol_sha256": content_hash(args.protocol), "roles": reports,
              "empty_annotations_are_confirmed_negatives": False}
    write_json_atomic(out / "summary.json", result)
    return {"status": result["status"], "roles": {k: {"images": v["images"], "missing_houses": len(v["missing_houses"])} for k, v in reports.items()}}


def import_reviews(args):
    labels, reviews = read_jsonl(args.labels), read_jsonl(args.reviews)
    lookup = {r["pano_id"]: r for r in reviews}
    if len(lookup) != len(reviews) or set(lookup) - {x["pano_id"] for x in labels}:
        raise ValueError("duplicate or unknown review identity")
    result = [apply_review(label, lookup[label["pano_id"]]) if label["pano_id"] in lookup else label for label in labels]
    write_jsonl(args.output, result)
    return {"images": len(result), "reviewed": sum(x["review_status"] == "reviewed" for x in result),
            "fully_reviewed": sum(x["annotation_complete"] == "confirmed" for x in result)}


def prepare_door_state_review(args):
    """Preserve existing reviews; annotate only explicitly clarified closed doors."""
    import copy
    from portallayout.opening_benchmark.review import make_review_package
    from portallayout.opening_benchmark.semantics import door_state
    labels, evidence = read_jsonl(args.labels), read_jsonl(args.closed_clarifications)
    by_pano = {x["pano_id"]: x for x in labels}
    if len(by_pano) != len(labels): raise ValueError("duplicate panorama identity")
    closed = {(x["pano_id"], x["instance_id"]): x for x in evidence}
    if len(closed) != len(evidence): raise ValueError("duplicate closed-door clarification")
    result, found = [], set()
    for label in labels:
        copied = copy.deepcopy(label)
        for item in copied.get("instances", []):
            if item.get("category") != "door": continue
            key = (copied["pano_id"], item["instance_id"])
            state = door_state(item)
            if key in closed:
                if item.get("review_status") != "confirmed" or item.get("visibility") != "visible" or state not in ("unknown", "closed"):
                    raise ValueError("closed-door clarification conflicts with existing label")
                if closed[key].get("reviewer_clarification") != "门是闭合的":
                    raise ValueError("closed-door clarification lacks the explicit reviewer statement")
                item["door_state"] = "closed"
                item["door_state_source"] = "reviewer_explicit_closed_door_clarification"
                found.add(key)
            else:
                item["door_state"] = state
                item.setdefault("door_state_source", "not_reviewed" if state == "unknown" else "existing_review")
        result.append(copied)
    if found != set(closed): raise ValueError("closed-door clarification references missing labels")
    reviewed = [x for x in result if x.get("review_status") == "reviewed"]
    out = new_dir(args.output)
    write_jsonl(out / "labels.open_state.jsonl", result)
    write_jsonl(out / "state_review.inputs.jsonl", reviewed)
    package = make_review_package(reviewed, args.raw_root, out / "review")
    counts = Counter(item["door_state"] for x in reviewed for item in x["instances"]
                     if item.get("category") == "door" and item.get("review_status") == "confirmed" and item.get("visibility") == "visible")
    summary = {"schema_version": "opening-benchmark.door-state-preparation.v1", "status": "state_review_needed",
        "door_target_policy": "open_only", "closed_door_policy": "known_non_target_false_positive_when_evaluable",
        "partial_and_unknown_policy": "ignored_not_positive_or_false_positive",
        "reviewed_images": len(reviewed), "unreviewed_images": len(result)-len(reviewed),
        "confirmed_visible_door_state_counts": dict(counts), "known_closed_clarifications": len(found),
        "source_labels_sha256": content_hash(args.labels), "source_clarifications_sha256": content_hash(args.closed_clarifications),
        "labels_sha256": content_hash(out / "labels.open_state.jsonl"),
        "review_inputs_sha256": content_hash(out / "state_review.inputs.jsonl"), "review": package,
        "note": "No other door state inferred; image completeness refers to inventory, not open-state completeness."}
    write_json_atomic(out / "summary.json", summary)
    return summary


def record_open_statement(args):
    """Keep a batch statement explicit; never touch unreviewed images or known closed doors."""
    import datetime
    labels = read_jsonl(args.labels)
    recorded_at = args.recorded_at or datetime.datetime.now(datetime.timezone.utc).isoformat()
    result, changes = record_reviewed_open_assumption(labels, args.reviewer, args.statement, recorded_at)
    out = new_dir(args.output)
    write_jsonl(out / "labels.batch_statement.jsonl", result)
    write_jsonl(out / "door_state_changes.jsonl", changes)
    summary = {"schema_version":"opening-benchmark.door-batch-statement.v1",
        "status":"development_batch_statement_not_independent_per_instance_state_audit",
        "reviewer":args.reviewer, "recorded_at_utc":recorded_at, "user_statement":args.statement,
        "interpretation":"previously confirmed visible doors treated as open; known states and unreviewed items unchanged",
        "door_state_source":"reviewer_batch_statement", "changed_instance_count":len(changes),
        "source_labels_sha256":content_hash(args.labels), "labels_sha256":content_hash(out / "labels.batch_statement.jsonl"),
        "changes_sha256":content_hash(out / "door_state_changes.jsonl"),
        "limitations":["batch user confirmation, not new instance-by-instance state review",
                       "no state assumed for unreviewed or unconfirmed instances"],
        "no_training_or_performance_evaluation":True}
    write_json_atomic(out / "summary.json", summary)
    return summary


def salve_export(args):
    inputs = [validate_public_input(x) for x in read_jsonl(args.inputs)]
    records = []
    for view in inputs:
        base = (view["pano_id"], view["house_id"], view["floor_id"], "C")
        rgb = safe_path(args.raw_root, view["image_relative_path"])
        if not rgb.is_file():
            records.append(prediction_record(*base, "input_missing")); continue
        name = Path(view["image_relative_path"]).stem + ".json"
        path = safe_path(args.prediction_root, view["house_id"] + "/" + name)
        if not path.is_file():
            records.append(prediction_record(*base, "prediction_missing")); continue
        try:
            result = salve_candidates(read_json(path))
            records.append(prediction_record(*base, "ok" if result else "no_candidates", result,
                prediction_sha256=content_hash(path), score_semantics="unavailable",
                conversion="mhnet_normalized_official_seam_merge"))
        except (ValueError, TypeError, KeyError, OSError) as exc:
            records.append(prediction_record(*base, "conversion_failed", error=str(exc)))
    write_jsonl(args.output, records)
    return {"images": len(records), "status_counts": dict(Counter(x["status"] for x in records))}


def freeze_common(args):
    """Freeze by file existence only, before observing any predictions."""
    views = [validate_public_input(x) for x in read_jsonl(args.inputs)]
    result, excluded = [], Counter()
    for view in views:
        rgb = safe_path(args.raw_root, view["image_relative_path"])
        pred = safe_path(args.salve_root, view["house_id"] + "/" + Path(view["image_relative_path"]).stem + ".json")
        if not rgb.is_file(): excluded["input_missing"] += 1
        elif not pred.is_file(): excluded["salve_file_missing"] += 1
        else: result.append(view)
    write_jsonl(args.output, result)
    return {"manifest_images": len(views), "common_file_eligible": len(result), "excluded": dict(excluded),
            "filter": "RGB and SALVe filename existence only; no model outcomes"}


def evaluate(args):
    labels, preds = read_jsonl(args.labels), read_jsonl(args.predictions)
    if args.common_inputs:
        ids = {validate_public_input(x)["pano_id"] for x in read_jsonl(args.common_inputs)}
        labels = [x for x in labels if x["pano_id"] in ids]
        if {x["pano_id"] for x in labels} != ids:
            raise ValueError("common input IDs and label manifest differ")
    categories = ("door", "opening") if args.categories == "combined" else (args.categories,)
    report = summarize_images(labels, preds, categories=categories, threshold=args.iou, door_policy=args.door_policy)
    report["labels_sha256"] = content_hash(args.labels)
    report["predictions_sha256"] = content_hash(args.predictions)
    report["common_inputs_sha256"] = content_hash(args.common_inputs) if args.common_inputs else None
    report["evaluation_code_sha256"] = content_hash(ROOT / "portallayout/opening_benchmark/metrics.py")
    report["semantics_code_sha256"] = content_hash(ROOT / "portallayout/opening_benchmark/semantics.py")
    report["cohort_fingerprint"] = fingerprint(sorted(x["pano_id"] for x in labels))
    available = [r["pano_id"] for r in report["per_image"] if r["available"]]
    reviewed = [r["pano_id"] for r in report["per_image"] if r["available"] and r["fp_evaluable"]]
    report["coverage_fingerprint"] = fingerprint([sorted(available), sorted(reviewed)])
    if bool(args.protocol) != bool(args.role):
        raise ValueError("protocol and role must be provided together")
    if args.protocol:
        protocol = read_json(args.protocol)
        if any(x["house_id"] not in set(protocol[args.role]) for x in labels):
            raise ValueError("evaluation labels outside declared role")
        report.update(role=args.role, protocol_sha256=content_hash(args.protocol))
    if Path(args.output).exists(): raise ValueError("refusing to overwrite evaluation")
    write_json_atomic(args.output, report)
    return {k: v for k, v in report.items() if k != "per_image"}


def pair_evaluate(args):
    report = evaluate_pairs(read_jsonl(args.pairs), read_jsonl(args.labels), read_jsonl(args.predictions),
        read_jsonl(args.decisions), categories=("door", "opening") if args.categories == "combined" else (args.categories,), threshold=args.iou)
    report.update(pair_labels_sha256=content_hash(args.pairs), labels_sha256=content_hash(args.labels),
                  predictions_sha256=content_hash(args.predictions), decisions_sha256=content_hash(args.decisions),
                  evaluation_code_sha256=content_hash(ROOT / "portallayout/opening_benchmark/metrics.py"),
                  semantics_code_sha256=content_hash(ROOT / "portallayout/opening_benchmark/semantics.py"),
                  pair_cohort_fingerprint=fingerprint(sorted(x["pair_id"] for x in report["per_pair"])),
                  pair_coverage_fingerprint=fingerprint(sorted(x["pair_id"] for x in report["per_pair"] if x["eligible"])))
    if Path(args.output).exists(): raise ValueError("refusing to overwrite evaluation")
    write_json_atomic(args.output, report)
    return {k: v for k, v in report.items() if k != "per_pair"}


def merge(args):
    a, b = read_jsonl(args.first), read_jsonl(args.second)
    lookup = {x["pano_id"]: x for x in b}
    if len(lookup) != len(b) or len({x["pano_id"] for x in a}) != len(a):
        raise ValueError("duplicate prediction identity")
    rows = []
    for x in a:
        base = (x["pano_id"], x["house_id"], x["floor_id"], x["source_method"] + "+" + args.second_method)
        y = lookup.get(x["pano_id"])
        if y is None or x["status"] not in ("ok", "no_candidates") or y["status"] not in ("ok", "no_candidates"):
            rows.append(prediction_record(*base, "prediction_missing", source_statuses=[x["status"], None if y is None else y["status"]])); continue
        if y["source_method"] != args.second_method or x["house_id"] != y["house_id"] or x["floor_id"] != y["floor_id"]:
            raise ValueError("union source or image identity mismatch")
        candidates, dropped = union_candidates([x, y], args.dedup_iou)
        rows.append(prediction_record(*base, "ok" if candidates else "no_candidates", candidates,
                                     dedup_iou=args.dedup_iou, dropped_candidates=dropped))
    write_jsonl(args.output, rows)
    return {"images": len(rows), "status_counts": dict(Counter(x["status"] for x in rows)),
            "dropped_candidates": sum(len(x.get("dropped_candidates", [])) for x in rows)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare-dev"); p.set_defaults(func=prepare_dev)
    for name in ("cohort", "manifest-dir", "raw-root", "output"): p.add_argument("--"+name, required=True)
    p.add_argument("--count", type=int, default=32); p.add_argument("--min-houses", type=int, default=8)
    p.add_argument("--max-per-house", type=int, default=4); p.add_argument("--seed", type=int, default=123)
    p = sub.add_parser("protocol"); p.set_defaults(func=prepare_protocol)
    p.add_argument("--partition", required=True); p.add_argument("--exposure-audit"); p.add_argument("--output", required=True); p.add_argument("--seed", type=int, default=123)
    p = sub.add_parser("audit-dev-coverage"); p.set_defaults(func=audit_dev_coverage)
    for name in ("cohort", "sample-labels", "protocol", "raw-root", "output"): p.add_argument("--"+name, required=True)
    p.add_argument("--additional-fit-houses", type=int, default=100); p.add_argument("--seed", type=int, default=123)
    p = sub.add_parser("audit-historical-test"); p.set_defaults(func=audit_historical_test)
    for name in ("manifest", "partition", "report", "output"): p.add_argument("--"+name, required=True)
    p = sub.add_parser("prepare-layout-training")
    for name in ("protocol", "raw-root", "simplicity-file", "base-config", "resnet-weights", "output"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--seed", type=int, default=123); p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=2)
    def layout_setup_command(a):
        from portallayout.opening_benchmark.layout_setup import prepare_layout_training
        result = prepare_layout_training(read_json(a.protocol), a.raw_root, a.simplicity_file, a.base_config,
            a.resnet_weights, a.output, a.seed, a.batch_size, a.num_workers)
        return {"status": result["status"], "fit_houses": len(result["fit_houses"]),
                "selection_houses": len(result["selection_houses"]), "training_started": False}
    p.set_defaults(func=layout_setup_command)
    p = sub.add_parser("layout-provenance")
    for name in ("setup-report", "checkpoint", "output"): p.add_argument("--"+name, required=True)
    def layout_provenance_command(a):
        from portallayout.opening_benchmark.layout_setup import layout_provenance
        return layout_provenance(a.setup_report, a.checkpoint, a.output)
    p.set_defaults(func=layout_provenance_command)
    p = sub.add_parser("export-labels"); p.set_defaults(func=export_labels)
    for name in ("protocol", "raw-root", "output"): p.add_argument("--"+name, required=True)
    p.add_argument("--roles", nargs="+", choices=("fit", "selection", "calibration", "test_candidate"), required=True)
    p = sub.add_parser("combine-inputs")
    p.add_argument("--inputs", nargs="+", required=True); p.add_argument("--output", required=True)
    def combine_command(a):
        rows = [validate_public_input(row) for path in a.inputs for row in read_jsonl(path)]
        if len({x["pano_id"] for x in rows}) != len(rows): raise ValueError("duplicate panorama in input manifests")
        write_jsonl(a.output, rows)
        return {"images": len(rows), "input_sha256": [content_hash(p) for p in a.inputs], "ground_truth_read": False}
    p.set_defaults(func=combine_command)
    p = sub.add_parser("import-reviews"); p.set_defaults(func=import_reviews)
    for name in ("labels", "reviews", "output"): p.add_argument("--"+name, required=True)
    p = sub.add_parser("prepare-door-state-review"); p.set_defaults(func=prepare_door_state_review)
    for name in ("labels", "closed-clarifications", "raw-root", "output"): p.add_argument("--"+name, required=True)
    p = sub.add_parser("record-reviewed-open-assumption"); p.set_defaults(func=record_open_statement)
    for name in ("labels", "reviewer", "statement", "output"): p.add_argument("--"+name, required=True)
    p.add_argument("--recorded-at")
    p = sub.add_parser("review-package")
    for name in ("labels", "raw-root", "output"): p.add_argument("--"+name, required=True)
    def review_package_command(a):
        from portallayout.opening_benchmark.review import make_review_package
        return make_review_package(read_jsonl(a.labels), a.raw_root, new_dir(a.output))
    p.set_defaults(func=review_package_command)
    p = sub.add_parser("salve"); p.set_defaults(func=salve_export)
    for name in ("inputs", "prediction-root", "raw-root", "output"): p.add_argument("--"+name, required=True)
    p = sub.add_parser("freeze-common"); p.set_defaults(func=freeze_common)
    for name in ("inputs", "salve-root", "raw-root", "output"): p.add_argument("--"+name, required=True)
    p = sub.add_parser("evaluate"); p.set_defaults(func=evaluate)
    for name in ("labels", "predictions", "output"): p.add_argument("--"+name, required=True)
    p.add_argument("--common-inputs"); p.add_argument("--categories", choices=("door", "opening", "combined"), default="door"); p.add_argument("--iou", type=float, default=.5)
    p.add_argument("--door-policy", choices=("open_only", "all"), default="open_only", help="all is a separate detection diagnostic")
    p.add_argument("--protocol"); p.add_argument("--role", choices=("fit", "selection", "calibration", "test_candidate"))
    p = sub.add_parser("evaluate-pairs"); p.set_defaults(func=pair_evaluate)
    for name in ("pairs", "labels", "predictions", "decisions", "output"): p.add_argument("--"+name, required=True)
    p.add_argument("--categories", choices=("door", "opening", "combined"), default="door"); p.add_argument("--iou", type=float, default=.5)
    p = sub.add_parser("evaluate-pose")
    for name in ("pairs", "decisions", "output"): p.add_argument("--"+name, required=True)
    def pose_command(a):
        result = evaluate_pose(read_jsonl(a.pairs), read_jsonl(a.decisions))
        if Path(a.output).exists(): raise ValueError("refusing to overwrite pose evaluation")
        write_json_atomic(a.output, result)
        return {k: v for k, v in result.items() if k != "per_pair"}
    p.set_defaults(func=pose_command)
    p = sub.add_parser("union"); p.set_defaults(func=merge)
    for name in ("first", "second", "second-method", "output"): p.add_argument("--"+name, required=True)
    p.add_argument("--dedup-iou", type=float)
    p = sub.add_parser("cache-features")
    for name in ("inputs", "raw-root", "config", "checkpoint", "output"): p.add_argument("--"+name, required=True)
    p.add_argument("--device", default="cpu")
    def cache_features(a):
        from portallayout.opening_benchmark.features import export_frozen_features
        index = export_frozen_features(read_jsonl(a.inputs), a.raw_root, a.config, a.checkpoint, a.output, a.device)
        return {"status_counts": dict(Counter(x["status"] for x in index["items"])), "contract_fingerprint": index["contract_fingerprint"]}
    p.set_defaults(func=cache_features)
    p = sub.add_parser("train-head")
    for name in ("train-labels", "val-labels", "cache-index", "protocol", "provenance", "output"): p.add_argument("--"+name, required=True)
    p.add_argument("--model", choices=("A", "B"), required=True); p.add_argument("--seed", type=int, default=123)
    p.add_argument("--epochs", type=int, default=25); p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=.001); p.add_argument("--device", default="cpu")
    p.add_argument("--diagnostic-allow-unverified", action="store_true")
    p.add_argument("--raw-zind", action="store_true")
    p.add_argument("--initial-head")
    p.add_argument("--early-stop-patience", type=int)
    p.add_argument("--min-epochs", type=int, default=1)
    p.add_argument("--resume", action="store_true", help="resume the same contract from the last completed epoch")
    def train(a):
        from portallayout.opening_benchmark.training import train_head
        artifacts = {key: content_hash(getattr(a, key)) for key in ("train_labels", "val_labels", "cache_index", "protocol", "provenance")}
        artifacts["training_code"] = content_hash(ROOT / "portallayout/opening_benchmark/training.py")
        artifacts["model_code"] = content_hash(ROOT / "portallayout/opening_benchmark/model.py")
        artifacts["semantics_code"] = content_hash(ROOT / "portallayout/opening_benchmark/semantics.py")
        artifacts["resume_code"] = content_hash(ROOT / "portallayout/opening_benchmark/resume.py")
        if a.initial_head: artifacts["initial_head"] = content_hash(a.initial_head)
        return train_head(read_jsonl(a.train_labels), read_jsonl(a.val_labels), read_json(a.cache_index),
            Path(a.cache_index).resolve().parent, read_json(a.protocol), read_json(a.provenance), a.output, a.model,
            seed=a.seed, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, device=a.device,
            diagnostic_allow_unverified=a.diagnostic_allow_unverified, artifact_hashes=artifacts, resume=a.resume,
            raw_zind=a.raw_zind, initial_head_path=a.initial_head,
            early_stop_patience=a.early_stop_patience, min_epochs=a.min_epochs)
    p.set_defaults(func=train)
    p = sub.add_parser("predict-head")
    for name in ("inputs", "cache-index", "checkpoint", "output"): p.add_argument("--"+name, required=True)
    p.add_argument("--threshold", type=float, required=True); p.add_argument("--min-width", type=int, default=2)
    p.add_argument("--max-candidates", type=int); p.add_argument("--device", default="cpu")
    def predict(a):
        from portallayout.opening_benchmark.features import predict_from_cache
        rows = predict_from_cache(read_jsonl(a.inputs), read_json(a.cache_index), Path(a.cache_index).resolve().parent,
            a.checkpoint, a.threshold, a.min_width, a.max_candidates, a.device)
        write_jsonl(a.output, rows)
        return {"images": len(rows), "status_counts": dict(Counter(x["status"] for x in rows))}
    p.set_defaults(func=predict)
    p = sub.add_parser("train-dq")
    for name in ("train-labels", "val-labels", "protocol", "raw-root", "upstream-model", "output"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--seed", type=int, default=123); p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=1); p.add_argument("--lr", type=float, default=.00035)
    p.add_argument("--radius", type=int, default=29); p.add_argument("--device", default="cpu")
    p.add_argument("--channel-order", choices=("BGR", "RGB"), default="BGR")
    p.add_argument("--imagenet-state"); p.add_argument("--provenance")
    p.add_argument("--diagnostic-allow-unverified", action="store_true")
    p.add_argument("--raw-zind", action="store_true", help="train on raw ZInD doors without human review or state assumptions")
    p.add_argument("--early-stop-patience", type=int, default=None)
    p.add_argument("--min-epochs", type=int, default=1)
    p.add_argument("--resume", action="store_true", help="resume the same contract from the last completed epoch")
    def train_dq_command(a):
        from portallayout.opening_benchmark.dq_training import train_dq
        artifacts = {key: content_hash(getattr(a, key)) for key in ("train_labels", "val_labels", "protocol", "upstream_model")}
        artifacts["training_code"] = content_hash(ROOT / "portallayout/opening_benchmark/dq_training.py")
        artifacts["loss_code"] = content_hash(ROOT / "portallayout/opening_benchmark/dq.py")
        artifacts["semantics_code"] = content_hash(ROOT / "portallayout/opening_benchmark/semantics.py")
        artifacts["resume_code"] = content_hash(ROOT / "portallayout/opening_benchmark/resume.py")
        if a.provenance: artifacts["provenance"] = content_hash(a.provenance)
        return train_dq(read_jsonl(a.train_labels), read_jsonl(a.val_labels), read_json(a.protocol), a.raw_root,
            a.upstream_model, a.output, seed=a.seed, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
            radius=a.radius, device=a.device, channel_order=a.channel_order, imagenet_state_path=a.imagenet_state,
            provenance=read_json(a.provenance) if a.provenance else None,
            diagnostic_allow_unverified=a.diagnostic_allow_unverified, artifact_hashes=artifacts, resume=a.resume, raw_zind=a.raw_zind,
            early_stop_patience=a.early_stop_patience, min_epochs=a.min_epochs)
    p.set_defaults(func=train_dq_command)
    p = sub.add_parser("predict-dq")
    for name in ("inputs", "raw-root", "upstream-model", "checkpoint", "output"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--threshold", type=float, required=True); p.add_argument("--radius", type=int, default=29)
    p.add_argument("--device", default="cpu")
    def predict_dq_command(a):
        from portallayout.opening_benchmark.dq_training import predict_dq
        rows = predict_dq(read_jsonl(a.inputs), a.raw_root, a.upstream_model, a.checkpoint, a.threshold, a.radius, a.device)
        write_jsonl(a.output, rows)
        return {"images": len(rows), "status_counts": dict(Counter(x["status"] for x in rows))}
    p.set_defaults(func=predict_dq_command)
    p = sub.add_parser("preflight-dq")
    p.add_argument("--upstream-model", required=True); p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    def preflight_dq_command(a):
        from portallayout.opening_benchmark.dq_training import preflight_dq
        return preflight_dq(a.upstream_model, a.output, a.device)
    p.set_defaults(func=preflight_dq_command)
    p = sub.add_parser("make-pairs")
    p.add_argument("--inputs", required=True); p.add_argument("--output", required=True)
    def make_pairs_command(a):
        from portallayout.opening_benchmark.matcher import make_public_pairs
        pairs = make_public_pairs(read_jsonl(a.inputs))
        write_jsonl(a.output, pairs)
        return {"pairs": len(pairs), "ground_truth_read": False}
    p.set_defaults(func=make_pairs_command)
    p = sub.add_parser("pair-review-template")
    for name in ("pairs", "labels", "output"): p.add_argument("--"+name, required=True)
    def pair_template_command(a):
        from portallayout.opening_benchmark.pair_labels import pair_review_template
        rows = pair_review_template(read_jsonl(a.pairs), read_jsonl(a.labels))
        write_jsonl(a.output, rows)
        return {"pairs": len(rows), "status": "unreviewed"}
    p.set_defaults(func=pair_template_command)
    p = sub.add_parser("pair-review-package")
    for name in ("pairs", "labels", "raw-root", "output"): p.add_argument("--"+name, required=True)
    def pair_package_command(a):
        from portallayout.opening_benchmark.pair_review import make_pair_review_package
        out = new_dir(a.output)
        return make_pair_review_package(read_jsonl(a.pairs), read_jsonl(a.labels), a.raw_root, out)
    p.set_defaults(func=pair_package_command)
    p = sub.add_parser("import-pair-reviews")
    for name in ("template", "labels", "reviews", "output"): p.add_argument("--"+name, required=True)
    def import_pair_command(a):
        from portallayout.opening_benchmark.pair_labels import apply_pair_review
        templates, labels, reviews = read_jsonl(a.template), read_jsonl(a.labels), read_jsonl(a.reviews)
        views = {x["pano_id"]: x for x in labels}; lookup = {x["pair_id"]: x for x in reviews}
        if len(views) != len(labels) or len(lookup) != len(reviews) or set(lookup) - {x["pair_id"] for x in templates}:
            raise ValueError("duplicate or unknown review identities")
        rows = [apply_pair_review(x, lookup[x["pair_id"]], views) if x["pair_id"] in lookup else x for x in templates]
        write_jsonl(a.output, rows)
        return {"pairs": len(rows), "label_counts": dict(Counter(x["label"] for x in rows)),
                "confirmed": sum(x["review_status"] == "confirmed" for x in rows)}
    p.set_defaults(func=import_pair_command)
    p = sub.add_parser("match-pairs")
    for name in ("pairs", "predictions", "auxiliary-predictions", "cache-index", "checkpoint", "output"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--threshold", type=float, required=True); p.add_argument("--device", default="cpu")
    p.add_argument("--diagnostic-allow-unverified", action="store_true")
    p.add_argument("--calibration", help="selected validation-only common matcher calibration")
    def match_pairs_command(a):
        from portallayout.opening_benchmark.matcher import match_external_pairs
        rows = match_external_pairs(read_jsonl(a.pairs), read_jsonl(a.predictions), read_jsonl(a.auxiliary_predictions),
            read_json(a.cache_index), Path(a.cache_index).resolve().parent, a.checkpoint, a.threshold, a.device,
            a.diagnostic_allow_unverified, read_json(a.calibration) if a.calibration else None,
            content_hash(a.calibration) if a.calibration else None)
        write_jsonl(a.output, rows)
        return {"pairs": len(rows), "status_counts": dict(Counter(x["status"] for x in rows)), "ground_truth_read": False}
    p.set_defaults(func=match_pairs_command)
    p = sub.add_parser("train-matcher")
    for name in ("pairs", "labels", "auxiliary-predictions", "cache-index", "protocol", "auxiliary-checkpoint", "output"):
        p.add_argument("--"+name, required=True)
    for method in ("a", "b", "c", "d"):
        p.add_argument("--predictions-"+method, required=True)
    p.add_argument("--steps", type=int, default=200); p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", default="cpu"); p.add_argument("--diagnostic-allow-unverified", action="store_true")
    p.add_argument("--resume", action="store_true"); p.add_argument("--checkpoint-interval", type=int, default=25)
    def train_matcher_command(a):
        from portallayout.opening_benchmark.matcher_training import train_common_matcher
        groups = {method.upper(): read_jsonl(getattr(a, "predictions_"+method)) for method in ("a", "b", "c", "d")}
        keys = ("pairs", "labels", "auxiliary_predictions", "cache_index", "protocol", "auxiliary_checkpoint",
                "predictions_a", "predictions_b", "predictions_c", "predictions_d")
        artifacts = {key: content_hash(getattr(a, key)) for key in keys}
        artifacts["training_code"] = content_hash(ROOT / "portallayout/opening_benchmark/matcher_training.py")
        artifacts["resume_code"] = content_hash(ROOT / "portallayout/opening_benchmark/resume.py")
        artifacts["adapter_code"] = content_hash(ROOT / "portallayout/opening_benchmark/matcher.py")
        artifacts["semantics_code"] = content_hash(ROOT / "portallayout/opening_benchmark/semantics.py")
        artifacts["pair_labels_code"] = content_hash(ROOT / "portallayout/opening_benchmark/pair_labels.py")
        return train_common_matcher(read_jsonl(a.pairs), read_jsonl(a.labels), groups, read_jsonl(a.auxiliary_predictions),
            read_json(a.cache_index), Path(a.cache_index).resolve().parent, read_json(a.protocol),
            a.auxiliary_checkpoint, a.output, steps=a.steps, seed=a.seed, device=a.device,
            diagnostic_allow_unverified=a.diagnostic_allow_unverified, artifact_hashes=artifacts,
            resume=a.resume, checkpoint_interval=a.checkpoint_interval)
    p.set_defaults(func=train_matcher_command)
    p = sub.add_parser("calibrate-matcher")
    for name in ("pairs", "labels", "protocol", "output"): p.add_argument("--"+name, required=True)
    for method in ("a", "b", "c", "d"):
        p.add_argument("--predictions-"+method, required=True); p.add_argument("--decisions-"+method, required=True)
    p.add_argument("--max-far", type=float, default=.01); p.add_argument("--min-precision", type=float, default=.95)
    p.add_argument("--min-cross-recall", type=float, default=.1)
    p.add_argument("--min-positive", type=int, default=30); p.add_argument("--min-negative", type=int, default=30)
    p.add_argument("--min-houses", type=int, default=10)
    def calibrate_matcher_command(a):
        from portallayout.opening_benchmark.calibration import calibrate_common_matcher
        predictions = {m.upper(): read_jsonl(getattr(a, "predictions_"+m)) for m in ("a", "b", "c", "d")}
        decisions = {m.upper(): read_jsonl(getattr(a, "decisions_"+m)) for m in ("a", "b", "c", "d")}
        protocol = read_json(a.protocol)
        result = calibrate_common_matcher(read_jsonl(a.pairs), read_jsonl(a.labels), predictions, decisions,
            protocol, [i/100 for i in range(101)], a.max_far, a.min_precision, a.min_cross_recall,
            a.min_positive, a.min_negative, a.min_houses)
        if Path(a.output).exists(): raise ValueError("refusing to overwrite matcher calibration")
        result["protocol_sha256"] = content_hash(a.protocol)
        result["door_state_policy"] = "open_only"
        result["evaluation_code_sha256"] = content_hash(ROOT / "portallayout/opening_benchmark/metrics.py")
        result["semantics_code_sha256"] = content_hash(ROOT / "portallayout/opening_benchmark/semantics.py")
        checkpoints = {x.get("checkpoint_sha256") for rows in decisions.values() for x in rows}
        result["matcher_checkpoint_sha256"] = next(iter(checkpoints)) if len(checkpoints) == 1 else None
        result["matcher_inference_roles"] = sorted({x.get("inference_role", "unknown") for rows in decisions.values() for x in rows})
        result["protocol_test_freshness_status"] = protocol.get("test_freshness_status", "unknown")
        result["calibration_input_sha256"] = {key: content_hash(getattr(a, key)) for key in
            ("pairs", "labels", "predictions_a", "predictions_b", "predictions_c", "predictions_d",
             "decisions_a", "decisions_b", "decisions_c", "decisions_d")}
        write_json_atomic(a.output, result)
        return {k: v for k, v in result.items() if k != "workpoints"}
    p.set_defaults(func=calibrate_matcher_command)
    p = sub.add_parser("complementarity")
    p.add_argument("--labels", required=True); p.add_argument("--output", required=True)
    for method in ("a", "b", "c", "d"): p.add_argument("--predictions-"+method, required=True)
    p.add_argument("--iou", type=float, default=.5); p.add_argument("--dedup-iou", type=float)
    def complement_command(a):
        groups = {method.upper(): read_jsonl(getattr(a, "predictions_"+method)) for method in ("a", "b", "c", "d")}
        report = candidate_complementarity(read_jsonl(a.labels), groups, a.iou, a.dedup_iou)
        if Path(a.output).exists(): raise ValueError("refusing to overwrite complementarity analysis")
        write_json_atomic(a.output, report)
        return {k: v for k, v in report.items() if k != "per_image"}
    p.set_defaults(func=complement_command)
    p = sub.add_parser("sweep-validation")
    for name in ("labels", "predictions", "protocol", "output"): p.add_argument("--"+name, required=True)
    p.add_argument("--thresholds", nargs="+", type=float, required=True)
    p.add_argument("--common-inputs")
    p.add_argument("--min-width", type=int, default=2); p.add_argument("--max-candidates", type=int)
    def sweep_command(a):
        from portallayout.opening_benchmark.calibration import sweep_validation
        labels, protocol = read_jsonl(a.labels), read_json(a.protocol)
        if a.common_inputs:
            ids = {validate_public_input(x)["pano_id"] for x in read_jsonl(a.common_inputs)}
            labels = [x for x in labels if x["pano_id"] in ids]
            if {x["pano_id"] for x in labels} != ids: raise ValueError("common inputs and calibration labels differ")
        if any(x["house_id"] not in set(protocol["calibration"]) for x in labels):
            raise ValueError("threshold sweep may only use calibration houses")
        rows = sweep_validation(labels, read_jsonl(a.predictions), a.thresholds,
                                min_width=a.min_width, max_candidates=a.max_candidates)
        provenance = {"role": "calibration", "protocol_sha256": content_hash(a.protocol), "labels_sha256": content_hash(a.labels),
            "predictions_sha256": content_hash(a.predictions), "evaluation_code_sha256": content_hash(ROOT / "portallayout/opening_benchmark/metrics.py"),
            "semantics_code_sha256": content_hash(ROOT / "portallayout/opening_benchmark/semantics.py"),
            "sweep_code_sha256": content_hash(ROOT / "portallayout/opening_benchmark/calibration.py")}
        for row in rows: row.update(provenance)
        write_jsonl(a.output, rows)
        return {"thresholds": len(rows), "role": "calibration", "source_method": rows[0]["source_method"] if rows else None}
    p.set_defaults(func=sweep_command)
    p = sub.add_parser("select-budget")
    p.add_argument("--validation-rows", required=True); p.add_argument("--salve-summary", required=True)
    p.add_argument("--output", required=True)
    def budget_command(a):
        from portallayout.opening_benchmark.calibration import validate_budget_inputs
        rows, salve = read_jsonl(a.validation_rows), read_json(a.salve_summary)
        validate_budget_inputs(rows, salve)
        result = {"status": "validation_only", "salve_summary_sha256": content_hash(a.salve_summary),
                  "validation_rows_sha256": content_hash(a.validation_rows)}
        for metric in ("candidate_per_available_image", "fp_per_fully_reviewed_image"):
            result[metric] = ({"status": "salve_budget_unavailable"} if salve.get(metric) is None else
                              select_budget_workpoint(rows, salve[metric], metric))
        if Path(a.output).exists(): raise ValueError("refusing to overwrite threshold selection")
        write_json_atomic(a.output, result)
        return result
    p.set_defaults(func=budget_command)
    p = sub.add_parser("bootstrap")
    for name in ("first", "second", "output"): p.add_argument("--"+name, required=True)
    p.add_argument("--iterations", type=int, default=2000); p.add_argument("--seed", type=int, default=123)
    def bootstrap_command(a):
        first, second = read_json(a.first), read_json(a.second)
        for key in ("categories", "door_state_policy", "threshold_iou", "cohort_fingerprint", "coverage_fingerprint", "labels_sha256", "evaluation_code_sha256", "semantics_code_sha256"):
            if first.get(key) is None or first.get(key) != second.get(key):
                raise ValueError("bootstrap reports differ in " + key)
        result = bootstrap_recall_difference(first["per_image"], second["per_image"], a.iterations, a.seed)
        result.update(first_report_sha256=content_hash(a.first), second_report_sha256=content_hash(a.second))
        if Path(a.output).exists(): raise ValueError("refusing to overwrite bootstrap report")
        write_json_atomic(a.output, result)
        return result
    p.set_defaults(func=bootstrap_command)
    p = sub.add_parser("bootstrap-pairs")
    for name in ("first", "second", "output"): p.add_argument("--"+name, required=True)
    p.add_argument("--iterations", type=int, default=2000); p.add_argument("--seed", type=int, default=123)
    def bootstrap_pair_command(a):
        first, second = read_json(a.first), read_json(a.second)
        for key in ("categories", "door_state_policy", "iou_threshold", "pair_labels_sha256", "labels_sha256", "evaluation_code_sha256", "semantics_code_sha256",
                    "pair_cohort_fingerprint", "pair_coverage_fingerprint"):
            if first.get(key) is None or first.get(key) != second.get(key):
                raise ValueError("paired bootstrap reports differ in " + key)
        result = bootstrap_pair_differences(first["per_pair"], second["per_pair"], a.iterations, a.seed)
        result.update(first_report_sha256=content_hash(a.first), second_report_sha256=content_hash(a.second))
        if Path(a.output).exists(): raise ValueError("refusing to overwrite pair bootstrap")
        write_json_atomic(a.output, result)
        return result
    p.set_defaults(func=bootstrap_pair_command)
    args = parser.parse_args(argv)
    print(json.dumps(args.func(args), ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
