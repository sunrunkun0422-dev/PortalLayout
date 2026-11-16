import copy
import math

import numpy as np
import pytest
import torch

from portallayout.opening_benchmark.adapters import (dq_candidates, prediction_record,
    probability_candidates, salve_candidates)
from portallayout.opening_benchmark.circular import CircularInterval, circular_iou
from portallayout.opening_benchmark.data import (apply_review, house_protocol, project_pano,
    project_segment, public_input, record_reviewed_open_assumption, select_development, validate_public_input)
from portallayout.opening_benchmark.dq import decode_dq, dq_loss, reviewed_door_targets
from portallayout.opening_benchmark.metrics import (bootstrap_pair_differences, bootstrap_recall_difference, candidate_complementarity, evaluate_image, evaluate_pose,
    evaluate_pairs, instance_assignment, select_budget_workpoint, summarize_images, union_candidates)
from portallayout.opening_benchmark.model import masked_opening_loss, supervised_tokens
from portallayout.opening_benchmark.matcher import (make_public_pairs, quantize_interval, select_verified_pose,
    validate_pair_input, validate_pose_calibration)
from portallayout.opening_benchmark.pair_labels import apply_pair_review, assignment_targets, pair_review_template
from portallayout.opening_benchmark.calibration import calibrate_common_matcher, sweep_validation, validate_budget_inputs
from portallayout.opening_benchmark.training import audit_training_inputs, create_controlled_heads
from portallayout.opening_benchmark.training import train_head
from portallayout.utils.room_feature_cache import content_hash


def interval(start, end, **extra):
    return {**CircularInterval(start, end).as_dict(), **extra}


def gt(uid, start, end, category="door", status="confirmed", visibility="visible", door_state="open"):
    return interval(start, end, instance_id=uid, category=category, review_status=status, visibility=visibility,
                    **({"door_state": door_state} if category == "door" else {}))


def candidate(uid, start, end, category="unknown", score=None):
    return interval(start, end, candidate_id=uid, category=category, score=score, raw_coordinates={})


def label(uid, instances, complete="confirmed", house="H"):
    return {"pano_id": uid, "house_id": house, "floor_id": "f", "instances": instances,
            "annotation_complete": complete, "review_status": "reviewed", "source_issues": []}


def prediction(uid, candidates, method="A", house="H"):
    return prediction_record(uid, house, "f", method, "ok" if candidates else "no_candidates", candidates)


def test_circular_intervals_and_tokens_are_half_open():
    a = CircularInterval(.9, .1)
    b = CircularInterval(.95, .05)
    assert a.wraps and abs(a.width - .2) < 1e-12
    assert circular_iou(a, b) == pytest.approx(.5)
    assert CircularInterval.from_tokens(7, 0, 8).as_dict() == interval(.875, .125)
    assert CircularInterval.from_tokens(0, 7, 8).full_circle
    assert circular_iou(CircularInterval(0, 0, True), a) == pytest.approx(.2)
    with pytest.raises(ValueError): CircularInterval(.5, .5)
    with pytest.raises(ValueError): CircularInterval.from_record(dict(a.as_dict(), wraps_seam=False))


def test_probability_extraction_wrap_and_dropped_reasons():
    candidates, dropped = probability_candidates([.9, .8, .1, .6, .1, .95], .5, min_width=2)
    assert len(candidates) == 1 and candidates[0]["wraps_seam"]
    assert dropped[0]["reason"] == "below_min_width"
    assert candidates[0]["raw_coordinates"]["token_start_inclusive"] == 5
    full, _ = probability_candidates([.9]*4, .5)
    assert full[0]["full_circle"]


def test_salve_preserves_unknown_scores_and_merges_seam_fragments():
    payload = {"predictions": {"image_width": 1024, "image_height": 512,
               "wall_features": {"door": [[0.0,.04], [.95, 1.0]], "opening": [[.2,.3]], "window": []}}}
    result = salve_candidates(payload)
    assert len(result) == 2
    door = next(x for x in result if x["category"] == "door")
    assert door["wraps_seam"] and door["score"] is None
    assert door["u_start"] == .95 and door["u_end"] == .04
    assert len(door["raw_coordinates"]["fragments"]) == 2


def test_dq_decoding_seam_and_negative_width_failure():
    values = np.array([3., 0., 0., 0., 0., 0., 0., 4.])
    boxes = np.zeros((5, 8)); boxes[2, 7] = .25
    peaks = decode_dq(values, boxes, threshold=.9, radius=3)
    assert len(peaks) == 1 and peaks[0]["u"] == .875
    assert dq_candidates(peaks)[0]["wraps_seam"]
    with pytest.raises(ValueError): dq_candidates([dict(peaks[0], du=-.2)])


def test_projection_labels_empty_is_not_confirmed_negative():
    pano = {"image_path": "panos/a.jpg", "is_primary": True, "is_inside": True,
            "layout_raw": {"doors": [], "openings": [], "windows": []}}
    result = project_pano("0001", "f", "c", "p", "pano_1", pano)
    assert result["instances"] == [] and result["annotation_complete"] == "unknown"
    target, valid = supervised_tokens(result, 16)
    assert not valid.any() and not target.any()
    inputs = public_input(result)
    assert "instances" not in inputs and validate_public_input(inputs) == inputs
    with pytest.raises(ValueError): validate_public_input(dict(inputs, ground_truth={}))


def test_review_requires_explicit_completeness_and_no_missing_instance():
    source = label("p", [gt("g", .1, .3, status="unreviewed", visibility="unknown")], "unknown")
    source["review_status"] = "unreviewed"
    review = {"pano_id": "p", "reviewer": "r", "reviewed_at": "2026-11-08T00:00:00Z",
              "exhaustive": False, "instances": [{"instance_id": "g", "status": "confirmed", "visibility": "visible"}]}
    result = apply_review(source, review)
    assert result["annotation_complete"] == "unknown"
    assert result["instances"][0]["review_status"] == "confirmed"
    with pytest.raises(ValueError): apply_review(source, dict(review, instances=[]))
    source["source_issues"] = ["missing_windows"]
    with pytest.raises(ValueError): apply_review(source, dict(review, exhaustive=True))
    assert apply_review(source, dict(review, exhaustive=True, resolved_source_issues=["missing_windows"]))["annotation_complete"] == "confirmed"


def test_open_state_review_is_explicit_and_preserves_prior_review_history():
    original = gt("d", .1, .3); original.pop("door_state")
    source = label("p", [original])
    source["review"] = {"reviewer": "first", "reviewed_at": "before", "note": "prior"}
    review = {"pano_id": "p", "reviewer": "next", "reviewed_at": "now", "exhaustive": False,
              "instances": [{"instance_id": "d", "status": "confirmed", "visibility": "visible"}]}
    unknown = apply_review(source, review)
    assert unknown["instances"][0]["door_state"] == "unknown"
    assert unknown["review_history"][-1]["reviewer"] == "first"
    review["instances"][0]["door_state"] = "closed"
    closed = apply_review(source, review)
    assert closed["instances"][0]["door_state"] == "closed"
    review["instances"][0]["door_state"] = "open"
    reopened = apply_review(closed, review)
    assert reopened["instances"][0]["door_state"] == "open"
    assert reopened["instances"][0]["door_state_history"][-1]["door_state"] == "closed"
    assert reopened["instances"][0]["door_state_review"]["reviewer"] == "next"
    review["instances"][0]["door_state"] = "guessed"
    with pytest.raises(ValueError): apply_review(source, review)


def test_prepare_state_review_preserves_previous_labels_and_only_applies_explicit_closed(tmp_path):
    from argparse import Namespace
    from PIL import Image
    from portallayout.opening_benchmark.io import read_jsonl, write_jsonl
    from tools.opening_benchmark import prepare_door_state_review
    image_path = tmp_path / "raw" / "H" / "panos" / "a.jpg"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (16, 8)).save(str(image_path))
    uid = "H/panos/a.jpg"
    instances = [gt("closed", .1, .2), gt("undecided", .4, .5)]
    for item in instances: item.pop("door_state")
    source = label(uid, instances, house="H")
    source.update(image_relative_path=uid)
    labels_file = tmp_path / "labels.jsonl"; write_jsonl(labels_file, [source])
    evidence_file = tmp_path / "evidence.jsonl"
    write_jsonl(evidence_file, [dict(pano_id=uid, instance_id="closed", reviewer_clarification="门是闭合的")])
    output = tmp_path / "out"
    report = prepare_door_state_review(Namespace(labels=str(labels_file), closed_clarifications=str(evidence_file),
                                                  raw_root=str(tmp_path / "raw"), output=str(output)))
    after = read_jsonl(output / "labels.open_state.jsonl")[0]
    assert [x["door_state"] for x in after["instances"]] == ["closed", "unknown"]
    assert [x["review_status"] for x in after["instances"]] == ["confirmed", "confirmed"]
    assert report["confirmed_visible_door_state_counts"] == {"closed": 1, "unknown": 1}
    html = (output / "review" / "index.html").read_text()
    assert "门开闭状态" in html and "doorState" in html and "partial" in html


def test_batch_statement_preserves_closed_partial_and_unreviewed():
    reviewed = label("a", [gt("unknown", .1, .2, door_state="unknown"),
        gt("closed", .3, .4, door_state="closed"), gt("partial", .5, .6, door_state="partial"),
        gt("unconfirmed", .7, .8, status="unknown", door_state="unknown")])
    untouched = label("b", [gt("b-door", .1, .2, door_state="unknown")])
    untouched["review_status"] = "unreviewed"
    result, changes = record_reviewed_open_assumption([reviewed, untouched], "r", "已统计门均打开", "now")
    assert len(changes) == 1 and changes[0]["instance_id"] == "unknown"
    assert [x["door_state"] for x in result[0]["instances"]] == ["open", "closed", "partial", "unknown"]
    assert result[0]["instances"][0]["door_state_source"] == "reviewer_batch_statement"
    assert result[1] == untouched and reviewed["instances"][0]["door_state"] == "unknown"


def test_house_protocol_rejects_overlap_and_keeps_freshness_unknown():
    partition = {"train": ["1"], "val": ["2", "3"], "test": ["4", "5"]}
    result = house_protocol(partition, ["4"])
    assert result["test_candidate"] == ["5"]
    assert result["test_freshness_status"] == "unknown"
    with pytest.raises(ValueError): house_protocol(dict(partition, test=["1"]))


def test_assignment_is_one_to_one_and_maximizes_cardinality():
    truth = [gt("g1", .0, .4), gt("g2", .2, .6)]
    preds = [candidate("p1", .1, .5), candidate("p2", .0, .3)]
    matches = instance_assignment(truth, preds, .5)
    assert {(x["instance_id"], x["candidate_id"]) for x in matches} == {("g1", "p2"), ("g2", "p1")}
    assert len(instance_assignment(truth, [preds[0]], .5)) == 1


def test_unknown_opening_and_unreviewed_area_not_counted_false_positive():
    ground = label("p", [gt("door", .1, .2), gt("open", .3, .4, "opening"),
                         gt("u", .6, .7, status="unknown", visibility="unknown")])
    pred = prediction("p", [candidate("d", .1, .2), candidate("o", .3, .4),
                            candidate("u", .6, .7), candidate("fp", .8, .9)])
    row = evaluate_image(ground, pred, ("door",))
    assert (row["tp"], row["fp"], row["fn"]) == (1, 1, 0)
    assert {x["reason"] for x in row["ignored"]} == {"unknown_region", "confirmed_other_target_class"}
    incomplete = evaluate_image(dict(ground, annotation_complete="unknown"), pred, ("door",))
    assert incomplete["fp"] == 0 and not incomplete["fp_evaluable"]


def test_open_door_main_metric_masks_unknown_and_counts_closed_predictions():
    targets = [gt("open", .1, .2), gt("closed", .3, .4, door_state="closed"),
               gt("unknown", .5, .6, door_state="unknown"), gt("partial", .7, .8, door_state="partial"),
               gt("opening", .85, .95, "opening")]
    lab = label("p", targets)
    pred = prediction("p", [candidate("o", .1, .2), candidate("c", .3, .4),
                           candidate("u", .5, .6), candidate("p", .7, .8), candidate("s", .85, .95)])
    row = evaluate_image(lab, pred, ("door",))
    assert (row["tp"], row["fp"], row["fn"]) == (1, 1, 0)
    assert row["closed_door_false_positive_ids"] == ["c"]
    assert {x["candidate_id"] for x in row["ignored"]} == {"u", "p", "s"}
    old_diagnostic = evaluate_image(lab, pred, ("door",), door_policy="all")
    assert (old_diagnostic["tp"], old_diagnostic["fp"], old_diagnostic["fn"]) == (4, 0, 0)
    target, mask = supervised_tokens(lab, 100)
    assert target[15] == 1 and mask[15]
    assert target[35] == 0 and mask[35]
    assert not mask[55] and not mask[75]
    assert target[90] == 1 and mask[90]
    _, partial_mask = supervised_tokens(dict(lab, annotation_complete="unknown"), 100)
    assert partial_mask[35] and not partial_mask[55] and not partial_mask[75]
    legacy = gt("legacy", .1, .2); legacy.pop("door_state")
    assert evaluate_image(label("p", [legacy]), prediction("p", [candidate("x", .1, .2)]), ("door",))["tp"] == 0


def test_precision_does_not_treat_incomplete_images_as_negative():
    l1 = label("p1", [gt("g", .1, .2)], "unknown")
    p1 = prediction("p1", [candidate("g", .1, .2), candidate("u", .4, .5)])
    l2 = label("p2", [], "confirmed")
    p2 = prediction("p2", [candidate("fp", .4, .5)])
    report = summarize_images([l1, l2], [p1, p2], ("door",))
    assert report["recall"] == 1.0
    assert report["precision"] == 0.0
    assert report["fully_reviewed_tp"] == 0 and report["fully_reviewed_fp"] == 1
    missing = summarize_images([l1], [], ("door",))
    assert missing["available_count"] == 0 and missing["recall"] is None


def test_union_dedup_has_source_priority_and_no_fabricated_score():
    a = prediction("p", [candidate("a", .1, .3)], "A")
    c = prediction("p", [candidate("c", .1, .3)], "C")
    raw, _ = union_candidates([a, c])
    merged, dropped = union_candidates([a, c], .7)
    assert len(raw) == 2 and len(merged) == len(dropped) == 1
    assert merged[0]["candidate_id"] == "A:a" and dropped[0]["kept_candidate_id"] == "A:a"
    assert raw[1]["score"] is None


def test_pair_metrics_use_same_correspondence_and_count_empty_predictions():
    la = label("a", [gt("a1", .1, .2), gt("a2", .4, .5)])
    lb = label("b", [gt("b1", .1, .2), gt("b2", .4, .5)])
    lc = label("c", [])
    preds = [prediction("a", [candidate("pa", .1, .2)]),
             prediction("b", [candidate("pb", .4, .5)]), prediction("c", [])]
    pairs = [dict(pair_id="p", pano_a="a", pano_b="b", house_id="H", label="positive",
                  review_status="confirmed", correspondence_complete=True,
                  correspondences=[dict(instance_a="a1", instance_b="b1", category="door"),
                                   dict(instance_a="a2", instance_b="b2", category="door")]),
             dict(pair_id="n", pano_a="a", pano_b="c", house_id="H", label="negative",
                  review_status="confirmed", correspondence_complete=True, correspondences=[]),
             dict(pair_id="u", pano_a="b", pano_b="c", house_id="H", label="unknown")]
    decisions = [dict(pair_id="p", status="no_match"), dict(pair_id="n", status="no_candidates")]
    report = evaluate_pairs(pairs, [la, lb, lc], preds, decisions)
    assert report["single_side_recall"] == 1.0 and report["pair_candidate_recall"] == 0.0
    assert report["positive_top1"] == 0.0 and report["negative_rejection"] == 1.0
    assert report["status_counts"]["unknown_or_unreviewed"] == 1


def test_visual_head_has_no_depth_dependence_and_matching_initialization():
    a, b = create_controlled_heads(4, hidden_dim=8, kernel_size=3)
    assert torch.equal(a.input_projection.weight[:, :4], b.input_projection.weight)
    feature = torch.randn(2, 6, 4)
    one = b(feature, torch.ones(2, 6), torch.ones(2, 6))["opening_logits"]
    two = b(feature, torch.rand(2, 6), torch.rand(2, 6))["opening_logits"]
    assert torch.equal(one, two)


def test_masked_loss_has_zero_gradient_on_unknown_tokens():
    logits = torch.zeros(1, 4, requires_grad=True)
    loss = masked_opening_loss(logits, torch.tensor([[1., 0., 1., 0.]]),
                               torch.tensor([[True, True, False, False]]))["loss_total"]
    loss.backward()
    assert torch.count_nonzero(logits.grad[0, 2:]).item() == 0
    assert torch.count_nonzero(logits.grad[0, :2]).item() == 2


def test_dq_loss_empty_images_and_circular_target_have_finite_gradients():
    logits = torch.zeros(2, 1, 16, requires_grad=True)
    boxes = torch.zeros(2, 5, 16, requires_grad=True)
    targets = [[], [{"u": .99, "box": [.3,.8,.1,.3,.8]}]]
    loss = dq_loss(logits, boxes, targets, torch.ones(2, 16, dtype=torch.bool), radius=3)
    loss["loss_total"].backward()
    assert torch.isfinite(loss["loss_total"]) and torch.isfinite(logits.grad).all()
    assert torch.isfinite(boxes.grad).all()


def test_dq_targets_from_zind_geometry_and_reviewed_boundary_guard():
    raw = [[-1, 2], [1, 2]]
    span = project_segment(raw)
    item = dict(instance_id="d", category="door", review_status="confirmed", visibility="visible",
                door_state="open", local_endpoints=raw, vertical_extent=[-1, 1], **span.as_dict())
    result = reviewed_door_targets(label("p", [item]))
    assert len(result) == 1 and result[0]["box"][2] == pytest.approx(span.width)
    assert reviewed_door_targets(label("p", [dict(item, door_state="closed"), dict(item, door_state="unknown")])) == []
    item.update(interval(.1, .2))
    with pytest.raises(ValueError): reviewed_door_targets(label("p", [item]))


def test_dq_raw_zind_mode_uses_unreviewed_door_and_keeps_empty_targets(tmp_path):
    from PIL import Image
    from portallayout.opening_benchmark.dq_training import DoorDataset
    raw = [[-1, 2], [1, 2]]
    item = dict(instance_id="d", category="door", review_status="unreviewed", visibility="unknown",
                door_state="unknown", local_endpoints=raw, vertical_extent=[-1, 1], **project_segment(raw).as_dict())
    rows = []
    for uid, instances in (("one.jpg", [item]), ("empty.jpg", [])):
        Image.new("RGB", (4, 2)).save(tmp_path / uid)
        row = label(uid, instances, complete="unknown")
        row.update(review_status="unreviewed", image_relative_path=uid,
                   label_source="zind_layout_raw_projected_not_human_verified")
        rows.append(row)
    data = DoorDataset(rows, tmp_path, "RGB", raw_zind=True)
    assert len(data) == 2 and len(data[0]["targets"]) == 1 and data[1]["targets"] == []
    assert data[0]["valid"].all() and data[1]["valid"].all()
    assert rows[0]["instances"][0]["review_status"] == "unreviewed"
    bad = copy.deepcopy(rows[0]); bad["source_issues"] = ["missing_layout_raw"]
    filtered = DoorDataset([bad, rows[1]], tmp_path, "RGB", raw_zind=True)
    assert len(filtered) == 1 and filtered.skipped[0]["reason"] == "source_issues"


def test_budget_selection_and_insufficient_bootstrap():
    rows = [{"threshold": .2, "recall": .9, "candidate_per_available_image": 4.},
            {"threshold": .5, "recall": .7, "candidate_per_available_image": 2.}]
    result = select_budget_workpoint(rows, 3, "candidate_per_available_image")
    assert result["selected"]["threshold"] == .5
    assert select_budget_workpoint(rows, 1, "candidate_per_available_image")["status"] == "no_feasible_workpoint"
    x = [dict(pano_id="p", house_id="h", available=True, tp=1, fn=0)]
    assert bootstrap_recall_difference(x, x)["status"] == "insufficient_support"


def test_pair_bootstrap_respects_house_pairing_and_support():
    a, b = [], []
    for house in range(10):
        for index in range(3):
            common = dict(pair_id=f"p{house}:{index}", house_id=str(house), label="positive", eligible=True,
                          relation_scope="cross_complete_room", decision="accepted")
            a.append(dict(common, side_a_hit=True, side_b_hit=True, both_same_hit=True, correct=True))
            hit = index == 0
            b.append(dict(common, side_a_hit=hit, side_b_hit=hit, both_same_hit=hit, correct=hit))
            negative = dict(pair_id=f"n{house}:{index}", house_id=str(house), label="negative", eligible=True,
                            relation_scope="cross_complete_room")
            a.append(dict(negative, decision="no_match"))
            b.append(dict(negative, decision="accepted" if hit else "no_match"))
    report = bootstrap_pair_differences(a, b, iterations=40, seed=123)
    assert report["metrics"]["pair_candidate_recall"]["difference"] == pytest.approx(2/3)
    assert report["metrics"]["pair_candidate_recall"]["ci95"] == pytest.approx([2/3, 2/3])
    assert report["metrics"]["negative_false_acceptance"]["difference"] == pytest.approx(-1/3)
    assert report["metrics"]["conditional_top1"]["status"] == "insufficient_support"
    invalid = copy.deepcopy(b); invalid[0]["eligible"] = False
    with pytest.raises(ValueError): bootstrap_pair_differences(a, invalid, iterations=1)


def test_training_audit_blocks_unreviewed_and_unknown_exposure():
    train = [dict(pano_id="a", house_id="1", review_status="reviewed", instances=[gt("a-d", .1, .2)])]
    val = [dict(pano_id="b", house_id="2", review_status="reviewed", instances=[gt("b-d", .1, .2)])]
    protocol = dict(fit=["1"], selection=["2"], calibration=["3"], test_candidate=["4"], test_freshness_status="unknown")
    cache = dict(schema_version="opening-benchmark.features.v1", backbone_checkpoint_sha256="x",
                 items=[dict(pano_id="a", status="ok"), dict(pano_id="b", status="ok")])
    provenance = dict(checkpoint_sha256="x", training_house_ids=[], training_house_inventory_complete=True, evidence="audit")
    with pytest.raises(ValueError): audit_training_inputs(train, val, cache, protocol, provenance)
    assert audit_training_inputs(train, val, cache, protocol, provenance, True)["status"] == "diagnostic_unverified_exposure"
    with pytest.raises(ValueError): audit_training_inputs([dict(train[0], review_status="unreviewed")], val, cache, protocol, provenance, True)
    no_open = copy.deepcopy(train); no_open[0]["instances"][0]["door_state"] = "unknown"
    with pytest.raises(ValueError, match="no confirmed visible open door"):
        audit_training_inputs(no_open, val, cache, protocol, provenance, True)


def test_dq_opening_and_combined_results_are_not_evaluated():
    p = prediction("p", [candidate("door", .1, .2, "door", .8)], method="D")
    report = summarize_images([label("p", [gt("g", .1, .2, "opening")])], [p])
    assert report["status"] == "not_evaluated" and report["recall"] is None


def test_quantization_and_pair_inputs_never_accept_gt():
    assert quantize_interval(CircularInterval(.9, .1), 8) == (7, 0)
    assert quantize_interval(CircularInterval(.125, .25), 8) == (1, 1)
    assert quantize_interval(CircularInterval(0, 0, True), 8) == (0, 7)
    def inp(name):
        return dict(schema_version="opening-benchmark.input.v1", pano_id="H/panos/"+name,
                    house_id="H", floor_id="f", image_relative_path="H/panos/"+name)
    pairs = make_public_pairs([inp("a"), inp("b")])
    assert len(pairs) == 1 and validate_pair_input(pairs[0]) == pairs[0]
    with pytest.raises(ValueError): validate_pair_input(dict(pairs[0], ground_truth={}))


def test_pair_review_and_missing_corresponding_candidate_does_not_become_dustbin():
    def inp(name):
        return dict(schema_version="opening-benchmark.input.v1", pano_id="H/panos/"+name,
                    house_id="H", floor_id="f", image_relative_path="H/panos/"+name)
    pair = make_public_pairs([inp("a"), inp("b")])[0]
    la = label(pair["pano_a"], [gt("ga", .1, .2)])
    lb = label(pair["pano_b"], [gt("gb", .3, .4)])
    for x in (la, lb): x.update(complete_room_id="c", partial_room_id="p")
    template = pair_review_template([pair], [la, lb])[0]
    review = dict(pair_id=pair["pair_id"], reviewer="r", reviewed_at="now", label="positive",
                  correspondence_complete=True, correspondences=[dict(instance_a="ga", instance_b="gb", category="door")])
    truth = apply_pair_review(template, review, {la["pano_id"]: la, lb["pano_id"]: lb})
    pa, pb = prediction(la["pano_id"], [candidate("ca", .1, .2)]), prediction(lb["pano_id"], [])
    ta, tb = assignment_targets(truth, la, lb, pa, pb)
    assert ta == [-2] and tb == []
    lb["instances"][0]["review_status"] = "unknown"
    with pytest.raises(ValueError): apply_pair_review(template, review, {la["pano_id"]: la, lb["pano_id"]: lb})


def test_pair_open_door_matching_preserves_closed_and_unknown_correspondences():
    la = label("a", [gt("ao", .1, .2), gt("ac", .3, .4, door_state="closed"),
                     gt("au", .5, .6, door_state="unknown")])
    lb = label("b", [gt("bo", .1, .2), gt("bc", .3, .4, door_state="closed"),
                     gt("bu", .5, .6, door_state="unknown")])
    pa = prediction("a", [candidate("ao", .1, .2), candidate("ac", .3, .4), candidate("au", .5, .6)])
    pb = prediction("b", [candidate("bo", .1, .2), candidate("bc", .3, .4), candidate("bu", .5, .6)])
    corrs = [dict(instance_a="a"+s, instance_b="b"+s, category="door") for s in ("o", "c", "u")]
    pair = dict(pair_id="p", pano_a="a", pano_b="b", house_id="H", label="positive",
                review_status="confirmed", correspondence_complete=True, correspondences=corrs)
    assert assignment_targets(pair, la, lb, pa, pb) == ([0, -2, -2], [0, -2, -2])
    report = evaluate_pairs([pair], [la, lb], [pa, pb],
                            [dict(pair_id="p", status="accepted", candidate_a="ac", candidate_b="bc")])
    assert report["pair_candidate_recall"] == 1 and report["positive_top1"] == 0
    assert report["other_closed_door"] == 1 and report["per_pair"][0]["status"] == "other_closed_door"
    unknown_pair = dict(pair, correspondences=[corrs[-1]])
    assert evaluate_pairs([unknown_pair], [la, lb], [pa, pb], [])["status_counts"] == {"door_state_or_visibility_unverified": 1}
    closed_pair = dict(pair, correspondences=[corrs[1]])
    assert evaluate_pairs([closed_pair], [la, lb], [pa, pb], [])["status_counts"] == {"not_applicable_target_category": 1}


def test_negative_pair_rejects_unknown_category_or_visibility():
    la = label("a", [gt("a1", .1, .2)])
    lb = label("b", [])
    template = dict(pair_id="p", pano_a="a", pano_b="b")
    review = dict(pair_id="p", reviewer="r", reviewed_at="now", label="negative",
                  correspondence_complete=True, correspondences=[])
    for extra in ({"visibility": "unknown"}, {"category": "unknown"}):
        unsafe = copy.deepcopy(la)
        unsafe["instances"][0].update(extra)
        with pytest.raises(ValueError): apply_pair_review(template, review, {"a": unsafe, "b": lb})
        truth = dict(template, label="negative", review_status="confirmed", correspondence_complete=True, correspondences=[])
        with pytest.raises(ValueError): assignment_targets(truth, unsafe, lb, prediction("a", []), prediction("b", []))
        truth["house_id"] = "H"
        report = evaluate_pairs([truth], [unsafe, lb], [prediction("a", []), prediction("b", [])], [])
        assert report["negative_pairs"] == 0 and report["status_counts"] == {"unknown_or_unreviewed": 1}


def test_complementarity_counts_unique_hits_and_raw_union_without_rank():
    lab = label("p", [gt("g1", .1, .2), gt("g2", .4, .5)])
    groups = {"A": [prediction("p", [candidate("a", .1, .2)], "A")],
              "B": [prediction("p", [], "B")],
              "C": [prediction("p", [candidate("c", .4, .5)], "C")],
              "D": [prediction("p", [], "D")]}
    report = candidate_complementarity([lab], groups)
    assert report["counts"]["A_only"] == report["counts"]["C_only"] == 1
    assert report["unions"]["A+C"]["additional_hit_instances"] == 1
    assert report["unions"]["A+C"]["dropped_candidates"] == 0


def test_validation_sweep_uses_saved_probabilities_and_disallows_dq_lower_threshold():
    lab = label("p", [gt("g", .25, .5)])
    p = prediction("p", [], "A")
    p["probability"] = [.1, .8, .1, .1]
    rows = sweep_validation([lab], [p], [.5, .9], min_width=1)
    assert [x["recall"] for x in rows] == [1.0, 0.0]
    dq = prediction("p", [], "D"); dq["threshold"] = .5
    with pytest.raises(ValueError): sweep_validation([lab], [dq], [.3])


def test_salve_budget_requires_correct_source_category_iou_and_cohort():
    common = dict(role="calibration", protocol_sha256="p", image_count=1, available_count=1,
                  fully_reviewed_available_images=1, labels_sha256="l", cohort_fingerprint="c",
                  coverage_fingerprint="v", categories=["door"], door_state_policy="open_only", threshold_iou=.5,
                  evaluation_code_sha256="code", semantics_code_sha256="semantics")
    salve, row = dict(common, source_method="C"), dict(common, source_method="A")
    validate_budget_inputs([row], salve)
    for changed in (dict(salve, source_method="A"), dict(salve, categories=["opening"]),
                    dict(salve, threshold_iou=.7), dict(salve, coverage_fingerprint="other")):
        with pytest.raises(ValueError): validate_budget_inputs([row], changed)
    with pytest.raises(ValueError): validate_budget_inputs([], salve)
    assert summarize_images([label("p", [])], [prediction("p", [], "C")], ("door",))["source_method"] == "C"


def test_synthetic_ab_training_checkpoint_and_prediction(tmp_path):
    from portallayout.opening_benchmark.features import predict_from_cache
    labels, entries, inputs = [], [], []
    for house, name in (("1", "a.jpg"), ("2", "b.jpg")):
        uid = house + "/panos/" + name
        item = label(uid, [gt(uid + "#d", .25, .5)], house=house)
        labels.append(item)
        path = tmp_path / (house + ".npz")
        np.savez(path, feature_1d=np.ones((8, 4), np.float32),
                 depth_enclosed=np.ones(8, np.float32), depth_extended=np.ones(8, np.float32))
        entries.append(dict(pano_id=uid, status="ok", feature_file=path.name, feature_sha256=content_hash(path)))
        inputs.append(dict(schema_version="opening-benchmark.input.v1", pano_id=uid, house_id=house,
                           floor_id="f", image_relative_path=uid))
    protocol = dict(fit=["1"], selection=["2"], calibration=["3"], test_candidate=["4"], test_freshness_status="audit_complete")
    index = dict(schema_version="opening-benchmark.features.v1", backbone_checkpoint_sha256="sha",
                 contract_fingerprint="contract", items=entries)
    provenance = dict(checkpoint_sha256="sha", training_house_ids=["1"],
                      training_house_inventory_complete=True, model_selection_house_ids=["2"],
                      model_selection_house_inventory_complete=True, evidence="synthetic test")
    for method in ("A", "B"):
        out = tmp_path / method
        result = train_head(labels[:1], labels[1:], index, tmp_path, protocol, provenance, out,
                            method, seed=123, epochs=1, batch_size=1)
        assert result["history"][0]["fit"]["images"] == 1
        records = predict_from_cache(inputs, index, tmp_path, out / "best.pt", .5, min_width=1)
        assert len(records) == 2 and all(r["status"] in ("ok", "no_candidates") for r in records)
        assert all(r["source_method"] == method for r in records)


def test_raw_zind_supervision_wrap_empty_and_unreviewed():
    from portallayout.opening_benchmark.model import raw_zind_supervised_tokens
    source = label('p', [gt('d', .875, .125, door_state='unknown', status='unreviewed', visibility='unknown'),
                         gt('o', .25, .375, category='opening', status='unreviewed', visibility='unknown')], complete='unknown')
    source.update(label_source='zind_layout_raw_projected_not_human_verified', review_status='unreviewed')
    target, valid = raw_zind_supervised_tokens(source, 8)
    assert target.tolist() == [1, 0, 1, 0, 0, 0, 0, 1] and valid.all()
    assert source['instances'][0]['review_status'] == 'unreviewed'
    empty = dict(source, instances=[])
    assert not raw_zind_supervised_tokens(empty, 8)[0].any()
    with pytest.raises(ValueError): raw_zind_supervised_tokens(dict(source, source_issues=['bad']), 8)


def test_raw_head_warm_start_and_checkpoint_semantics(tmp_path):
    from portallayout.opening_benchmark.features import _load_head
    from portallayout.opening_benchmark.semantics import RAW_HEAD_TARGET_SEMANTICS
    labels, entries = [], []
    for house, name in (('1', 'a.jpg'), ('2', 'b.jpg')):
        uid = house + '/panos/' + name
        row = label(uid, [gt(uid+'#d', .25, .5, status='unreviewed', visibility='unknown', door_state='unknown')], house=house, complete='unknown')
        row.update(label_source='zind_layout_raw_projected_not_human_verified', review_status='unreviewed')
        labels.append(row)
        path = tmp_path / (house + '.npz')
        np.savez(path, feature_1d=np.ones((8,4), np.float32), depth_enclosed=np.ones(8,np.float32), depth_extended=np.ones(8,np.float32))
        entries.append(dict(pano_id=uid,status='ok',feature_file=path.name,feature_sha256=content_hash(path)))
    protocol=dict(fit=['1'],selection=['2'],calibration=['3'],test_candidate=['4'],test_freshness_status='audit_complete')
    index=dict(schema_version='opening-benchmark.features.v1',backbone_checkpoint_sha256='sha',contract_fingerprint='contract',items=entries)
    provenance=dict(checkpoint_sha256='sha',training_house_ids=['1'],training_house_inventory_complete=True,model_selection_house_ids=['2'],model_selection_house_inventory_complete=True,evidence='test')
    initial,_ = create_controlled_heads(4)
    init=tmp_path/'legacy.pt'
    torch.save(dict(model=dict(feature_dim=4,hidden_dim=128,kernel_size=5,prior_strength=4.0,prior_relative_scale=0.1,branch_order='extended_first'),opening_head_state_dict=initial.state_dict()),init)
    train_head(labels[:1],labels[1:],index,tmp_path,protocol,provenance,tmp_path/'run','A',epochs=1,batch_size=1,raw_zind=True,initial_head_path=init)
    _, payload = _load_head(tmp_path/'run'/'best.pt','cpu')
    assert payload['target_semantics']==RAW_HEAD_TARGET_SEMANTICS and payload['initial_head_sha256']==content_hash(init)
    assert labels[0]['instances'][0]['review_status']=='unreviewed'


def test_lazy_raw_dataset_matches_in_memory_targets(tmp_path):
    from portallayout.opening_benchmark.training import FrozenFeatureDataset
    from tools.train_raw_full_A_lazy_20261110 import LazyRawDataset
    uid='1/panos/a.jpg';row=label(uid,[gt(uid+'#d',.875,.125,status='unreviewed',visibility='unknown',door_state='unknown')],house='1',complete='unknown')
    row.update(label_source='zind_layout_raw_projected_not_human_verified',review_status='unreviewed')
    path=tmp_path/'a.npz';np.savez(path,feature_1d=np.arange(32,dtype=np.float32).reshape(8,4),depth_enclosed=np.ones(8,np.float32),depth_extended=np.full(8,1.2,np.float32))
    index={'items':[dict(pano_id=uid,status='ok',feature_file=path.name,feature_sha256=content_hash(path))]}
    a=FrozenFeatureDataset([row],index,tmp_path,raw_zind=True)[0];b=LazyRawDataset([row],index,tmp_path,raw_zind=True)[0]
    for key in ('feature','enclosed','extended','target','valid'):assert torch.equal(a[key],b[key])
    path.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='corrupt'):LazyRawDataset([row],index,tmp_path,raw_zind=True)


def test_raw_head_early_stop_recovers_after_interruption(tmp_path, monkeypatch):
    from portallayout.opening_benchmark import training
    labels, entries = [], []
    for house in ('1','2'):
        uid=house+'/panos/a.jpg';row=label(uid,[gt(uid+'#d',.25,.5,status='unreviewed',visibility='unknown',door_state='unknown')],house=house,complete='unknown')
        row.update(label_source='zind_layout_raw_projected_not_human_verified',review_status='unreviewed');labels.append(row)
        p=tmp_path/(house+'.npz');np.savez(p,feature_1d=np.ones((8,4),np.float32),depth_enclosed=np.ones(8,np.float32),depth_extended=np.ones(8,np.float32))
        entries.append(dict(pano_id=uid,status='ok',feature_file=p.name,feature_sha256=content_hash(p)))
    protocol=dict(fit=['1'],selection=['2'],calibration=['3'],test_candidate=['4'],test_freshness_status='audit_complete')
    idx=dict(schema_version='opening-benchmark.features.v1',backbone_checkpoint_sha256='sha',contract_fingerprint='contract',items=entries)
    provenance=dict(checkpoint_sha256='sha',training_house_ids=['1'],training_house_inventory_complete=True,model_selection_house_ids=['2'],model_selection_house_inventory_complete=True,evidence='test')
    def epoch(model, loader, optimizer, device, seed, train, *progress):
        if train:
            optimizer.zero_grad(); loss=sum(p.sum() for p in model.parameters())**2;loss.backward();optimizer.step()
        return dict(loss=1.0,images=len(loader.dataset),supervised_tokens=8)
    def interrupt(*a,**k):
        if a[-2]==5:raise RuntimeError('interrupted')
        return epoch(*a,**k)
    monkeypatch.setattr(training,'_epoch',interrupt)
    args=(labels[:1],labels[1:],idx,tmp_path,protocol,provenance,tmp_path/'run','A')
    with pytest.raises(RuntimeError,match='interrupted'):
        train_head(*args,epochs=12,batch_size=1,raw_zind=True,early_stop_patience=3,min_epochs=10)
    monkeypatch.setattr(training,'_epoch',epoch)
    result=train_head(*args,epochs=12,batch_size=1,raw_zind=True,early_stop_patience=3,min_epochs=10,resume=True)
    assert result['status']=='early_stopped' and len(result['history'])==10
    result=train_head(*args,epochs=12,batch_size=1,raw_zind=True,early_stop_patience=3,min_epochs=10,resume=True)
    assert result['status']=='early_stopped' and len(result['history'])==10


def test_legacy_all_door_checkpoints_are_not_silently_open_door_models(tmp_path):
    from portallayout.opening_benchmark.features import _load_head
    from portallayout.opening_benchmark.dq_training import predict_dq
    head = tmp_path / "old-head.pt"
    torch.save(dict(schema_version="opening-benchmark.head-checkpoint.v1", model_type="A"), head)
    with pytest.raises(ValueError, match="confirmed-open-door"):
        _load_head(head, "cpu")
    dq = tmp_path / "old-dq.pt"
    torch.save(dict(schema_version="opening-benchmark.dq-checkpoint.v1"), dq)
    with pytest.raises(ValueError, match="confirmed-open-door"):
        predict_dq([], tmp_path, tmp_path / "unused-upstream.py", dq, .5)


def test_ab_resume_replays_completed_epoch_with_identical_contract(tmp_path, monkeypatch):
    from portallayout.opening_benchmark import training
    labels, items = [], []
    for house in ("1", "2"):
        uid = house + "/panos/a.jpg"
        labels.append(label(uid, [gt(uid + "#d", .25, .5)], house=house))
        path = tmp_path / (house + ".npz")
        np.savez(path, feature_1d=np.arange(32, dtype=np.float32).reshape(8, 4),
                 depth_enclosed=np.ones(8, np.float32), depth_extended=np.full(8, 1.2, np.float32))
        items.append(dict(pano_id=uid, status="ok", feature_file=path.name, feature_sha256=content_hash(path)))
    protocol = dict(fit=["1"], selection=["2"], calibration=["3"], test_candidate=["4"], test_freshness_status="audit_complete")
    index = dict(schema_version="opening-benchmark.features.v1", backbone_checkpoint_sha256="sha",
                 contract_fingerprint="contract", items=items)
    provenance = dict(checkpoint_sha256="sha", training_house_ids=["1"], training_house_inventory_complete=True,
                      model_selection_house_ids=["2"], model_selection_house_inventory_complete=True, evidence="test")
    args = (labels[:1], labels[1:], index, tmp_path, protocol, provenance)
    full = train_head(*args, tmp_path / "full", "A", epochs=2, batch_size=1)
    original = training._epoch
    calls = []
    def interrupt(*args, **kwargs):
        calls.append(True)
        if len(calls) == 3: raise RuntimeError("simulated interruption")
        return original(*args, **kwargs)
    monkeypatch.setattr(training, "_epoch", interrupt)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        train_head(*args, tmp_path / "resume", "A", epochs=2, batch_size=1)
    monkeypatch.setattr(training, "_epoch", original)
    resumed = train_head(*args, tmp_path / "resume", "A", epochs=2, batch_size=1, resume=True)
    assert resumed["history"] == full["history"]
    first = torch.load(str(tmp_path / "full" / "last.pt"), map_location="cpu")
    second = torch.load(str(tmp_path / "resume" / "last.pt"), map_location="cpu")
    assert all(torch.equal(first["state_dict"][key], second["state_dict"][key]) for key in first["state_dict"])
    with pytest.raises(ValueError, match="contract"):
        train_head(*args, tmp_path / "resume", "A", epochs=2, batch_size=1, lr=.002, resume=True)


def test_dq_resume_rejects_changed_images_and_restores_optimizer(tmp_path, monkeypatch):
    from portallayout.opening_benchmark import dq_training
    class TinyDataset:
        def __init__(self, labels, root, channel_order):
            self.rows = [(x["pano_id"], tmp_path / x["pano_id"], [], None) for x in labels]
            self.skipped = []
        def __len__(self): return len(self.rows)
        def __getitem__(self, index): return {}
    def tiny_epoch(model, loader, optimizer, device, train, radius):
        if train:
            optimizer.zero_grad()
            loss = (model.weight.sum() - torch.rand(())) ** 2
            loss.backward(); optimizer.step()
        else: loss = model.weight.sum().square()
        return {"loss": float(loss.detach()), "images": len(loader.dataset)}
    monkeypatch.setattr(dq_training, "DoorDataset", TinyDataset)
    monkeypatch.setattr(dq_training, "load_architecture", lambda *args: torch.nn.Linear(1, 1, bias=False))
    monkeypatch.setattr(dq_training, "_epoch", tiny_epoch)
    (tmp_path / "a").write_bytes(b"a"); (tmp_path / "b").write_bytes(b"b")
    labels = [label("a", [gt("ad", .1, .2)], house="1"), label("b", [gt("bd", .1, .2)], house="2")]
    protocol = dict(fit=["1"], selection=["2"], calibration=["3"], test_candidate=["4"], test_freshness_status="audit_complete")
    args = (labels[:1], labels[1:], protocol, tmp_path, "unused-upstream.py")
    closed = copy.deepcopy(labels[:1]); closed[0]["instances"][0]["door_state"] = "closed"
    with pytest.raises(ValueError, match="no confirmed visible open door"):
        dq_training.train_dq(closed, labels[1:], protocol, tmp_path, "unused-upstream.py", tmp_path / "denied_dq", epochs=2)
    full = dq_training.train_dq(*args, tmp_path / "full_dq", epochs=2)
    calls = []
    def interrupt(*args, **kwargs):
        calls.append(True)
        if len(calls) == 3: raise RuntimeError("simulated interruption")
        return tiny_epoch(*args, **kwargs)
    monkeypatch.setattr(dq_training, "_epoch", interrupt)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        dq_training.train_dq(*args, tmp_path / "resume_dq", epochs=2)
    monkeypatch.setattr(dq_training, "_epoch", tiny_epoch)
    resumed = dq_training.train_dq(*args, tmp_path / "resume_dq", epochs=2, resume=True)
    assert resumed["history"] == full["history"]
    (tmp_path / "a").write_bytes(b"changed")
    with pytest.raises(ValueError, match="image content changed"):
        dq_training.train_dq(*args, tmp_path / "resume_dq", epochs=2, resume=True)


def test_dq_raw_resume_preserves_semantics_and_optimizer(tmp_path, monkeypatch):
    from portallayout.opening_benchmark import dq_training
    class TinyDataset:
        def __init__(self, labels, root, channel_order, raw_zind=False):
            assert raw_zind
            self.rows = [(x["pano_id"], tmp_path / x["pano_id"], [{"u": .2}], None) for x in labels]
            self.skipped = []
        def __len__(self): return len(self.rows)
    def epoch(model, loader, optimizer, device, train, radius, *progress):
        if train:
            optimizer.zero_grad(); loss = (model.weight.sum() - torch.rand(())) ** 2
            loss.backward(); optimizer.step()
        return {"loss": float(model.weight.detach().sum()), "images": len(loader.dataset)}
    monkeypatch.setattr(dq_training, "DoorDataset", TinyDataset)
    monkeypatch.setattr(dq_training, "load_architecture", lambda *args: torch.nn.Linear(1, 1, bias=False))
    monkeypatch.setattr(dq_training, "_epoch", epoch)
    for name in ("a", "b"): (tmp_path / name).write_bytes(name.encode())
    rows = [label("a", [gt("a1", .1, .2)], house="1"), label("b", [gt("b1", .1, .2)], house="2")]
    protocol = dict(fit=["1"], selection=["2"], calibration=["3"], test_candidate=["4"], test_freshness_status="audit_complete")
    args = (rows[:1], rows[1:], protocol, tmp_path, "unused")
    dq_training.train_dq(*args, tmp_path / "full", epochs=2, raw_zind=True)
    def interrupt(*args, **kwargs):
        if args[-2] == 2: raise RuntimeError("interrupted")
        return epoch(*args, **kwargs)
    monkeypatch.setattr(dq_training, "_epoch", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        dq_training.train_dq(*args, tmp_path / "resume", epochs=2, raw_zind=True)
    monkeypatch.setattr(dq_training, "_epoch", epoch)
    dq_training.train_dq(*args, tmp_path / "resume", epochs=2, raw_zind=True, resume=True)
    a = torch.load(str(tmp_path / "full" / "last.pt"), map_location="cpu")
    b = torch.load(str(tmp_path / "resume" / "last.pt"), map_location="cpu")
    assert a["target_semantics"] == dq_training.RAW_DQ_TARGET_SEMANTICS
    assert all(torch.equal(a["state_dict"][k], b["state_dict"][k]) for k in a["state_dict"])
    assert a["history"] == b["history"]


def test_dq_early_stop_has_minimum_and_survives_resume(tmp_path, monkeypatch):
    from portallayout.opening_benchmark import dq_training
    class TinyDataset:
        def __init__(self, labels, root, channel_order, raw_zind=False):
            self.rows = [(x["pano_id"], tmp_path / x["pano_id"], [{"u": .2}], None) for x in labels]
            self.skipped = []
        def __len__(self): return len(self.rows)
    def epoch(model, loader, optimizer, device, train, radius, *progress):
        if train:
            optimizer.zero_grad(); loss = model.weight.sum() ** 2
            loss.backward(); optimizer.step()
        return {"loss": 1.0, "images": len(loader.dataset)}
    monkeypatch.setattr(dq_training, "DoorDataset", TinyDataset)
    monkeypatch.setattr(dq_training, "load_architecture", lambda *a: torch.nn.Linear(1, 1, bias=False))
    monkeypatch.setattr(dq_training, "_epoch", epoch)
    for name in ("a", "b"): (tmp_path / name).write_bytes(name.encode())
    rows = [label("a", [gt("a1", .1, .2)], house="1"), label("b", [gt("b1", .1, .2)], house="2")]
    protocol = dict(fit=["1"], selection=["2"], calibration=["3"], test_candidate=["4"], test_freshness_status="audit_complete")
    args = (rows[:1], rows[1:], protocol, tmp_path, "unused", tmp_path / "run")
    def interrupted(*a, **k):
        if a[-2] == 9: raise RuntimeError("interrupted")
        return epoch(*a, **k)
    monkeypatch.setattr(dq_training, "_epoch", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        dq_training.train_dq(*args, epochs=20, raw_zind=True, early_stop_patience=3, min_epochs=10)
    monkeypatch.setattr(dq_training, "_epoch", epoch)
    result = dq_training.train_dq(*args, epochs=20, raw_zind=True, early_stop_patience=3, min_epochs=10, resume=True)
    assert result["status"] == "early_stopped" and len(result["history"]) == 10
    result2 = dq_training.train_dq(*args, epochs=20, raw_zind=True, early_stop_patience=3, min_epochs=10, resume=True)
    assert result2["status"] == "early_stopped" and len(result2["history"]) == 10


def test_synthetic_common_matcher_uses_external_candidates_without_gt(tmp_path, monkeypatch):
    from portallayout.models.opening_pair_matcher import OpeningPairMatcher
    from portallayout.models.opening_representation import OpeningRepresentationEncoder
    from portallayout.opening_benchmark import matcher as bridge
    from portallayout.utils.opening_pair_checkpoint import checkpoint_payload, save_checkpoint
    monkeypatch.setattr(bridge, "prediction_to_local_geometry", lambda depth: {"valid": False, "polygon_local": []})
    def inp(name):
        return dict(schema_version="opening-benchmark.input.v1", pano_id="H/panos/"+name,
                    house_id="H", floor_id="f", image_relative_path="H/panos/"+name)
    inputs = [inp("a"), inp("b")]
    pairs = make_public_pairs(inputs)
    items, source, aux = [], [], []
    for i, view in enumerate(inputs):
        path = tmp_path / (str(i) + ".npz")
        np.savez(path, feature_1d=np.ones((8,512), np.float32), feature_2d=np.ones((1024,4,8), np.float32),
                 depth_enclosed=np.ones(8, np.float32), depth_extended=np.ones(8, np.float32), ratio=np.ones(1,np.float32))
        items.append(dict(pano_id=view["pano_id"], status="ok", feature_file=path.name, feature_sha256=content_hash(path)))
        source.append(prediction(view["pano_id"], [candidate("c", .125, .25)] if i == 0 else [], "C"))
        aux.append(dict(prediction(view["pano_id"], [], "A"), probability=[.5]*8, checkpoint_sha256="auxsha"))
    encoder, model = OpeningRepresentationEncoder(), OpeningPairMatcher()
    checkpoint = tmp_path / "matcher.pt"
    save_checkpoint(checkpoint, checkpoint_payload(encoder, model, training_status="initialized_untrained", calibration=None))
    result = bridge.match_external_pairs(pairs, source, aux, dict(items=items, contract_fingerprint="feature"),
                                         tmp_path, checkpoint, .5, diagnostic_allow_unverified=True)
    assert len(result) == 1 and result[0]["status"] == "no_candidates"
    assert result[0]["ground_truth_read"] is False and result[0]["inference_role"] == "diagnostic_unverified"


def test_pair_calibration_uses_common_matcher_scores_and_no_fallback():
    labs = [label("a", [gt("ga", .1, .2)]), label("b", [gt("gb", .1, .2)]), label("c", [])]
    pairs = [dict(pair_id="p", pano_a="a", pano_b="b", house_id="H", label="positive",
                  relation_scope="cross_complete_room", review_status="confirmed", correspondence_complete=True,
                  correspondences=[dict(instance_a="ga", instance_b="gb", category="door")]),
             dict(pair_id="n", pano_a="a", pano_b="c", house_id="H", label="negative",
                  relation_scope="cross_complete_room", review_status="confirmed", correspondence_complete=True,
                  correspondences=[])]
    predictions, decisions = {}, {}
    for method in ("A", "B", "C", "D"):
        predictions[method] = [prediction("a", [candidate("ca", .1, .2)], method),
                               prediction("b", [candidate("cb", .1, .2)], method), prediction("c", [], method)]
        decisions[method] = [dict(pair_id="p", status="accepted", candidate_a="ca", candidate_b="cb",
                                  threshold=0., best_mutual_confidence=.9),
                             dict(pair_id="n", status="no_candidates", threshold=0.)]
    protocol = {"calibration": ["H"]}
    report = calibrate_common_matcher(pairs, labs, predictions, decisions, protocol, [.5, .9, .95],
                                      min_positive=1, min_negative=1, min_houses=1)
    assert report["status"] == "selected" and report["selected_threshold"] == .9
    assert report["score_semantics"] == "shared_matcher_mutual_confidence_not_native_salve_score"
    insufficient = calibrate_common_matcher(pairs, labs, predictions, decisions, protocol, [.5])
    assert insufficient["status"] == "insufficient_support" and insufficient["selected_threshold"] is None
    mismatched = dict(predictions, C=predictions["A"])
    with pytest.raises(ValueError, match="sources"):
        calibrate_common_matcher(pairs, labs, mismatched, decisions, protocol, [.5],
                                 min_positive=1, min_negative=1, min_houses=1)


def test_pose_metrics_require_same_frame_and_preserve_missing_poses():
    spec = dict(frame="bi_panorama_local_xz", units="camera_height_normalized", direction="B_to_A")
    truth = [dict(pair_id="p", house_id="H", label="positive", review_status="confirmed",
                  T_B_to_A_gt=np.eye(3).tolist(), pose_coordinate_spec=spec)]
    decisions = [dict(pair_id="p", pose_status="valid", T_B_to_A=[[1,0,2],[0,1,0],[0,0,1]], pose_coordinate_spec=spec)]
    report = evaluate_pose(truth, decisions)
    assert report["pose_coverage"] == 1 and report["translation_median_camera_heights"] == 2
    assert evaluate_pose(truth, [dict(pair_id="p", pose_status="unverified")])["pose_coverage"] == 0
    with pytest.raises(ValueError): evaluate_pose(truth, [dict(decisions[0], pose_coordinate_spec={})])


def test_pose_selection_requires_bound_calibration_and_independent_geometry():
    from portallayout.engine.opening_pair_pipeline import pose_proposals
    from portallayout.opening_benchmark import matcher as bridge
    from pathlib import Path
    calibration = dict(status="selected", door_state_policy="open_only", matcher_checkpoint_sha256="sha", matcher_inference_roles=["matched_contract"],
        protocol_test_freshness_status="audit_complete", protocol_sha256="protocol", selected_threshold=.7,
        evaluation_code_sha256=content_hash(Path(bridge.__file__).with_name("metrics.py")),
        semantics_code_sha256=content_hash(Path(bridge.__file__).with_name("semantics.py")),
        workpoints=[dict(threshold=.7, feasible=True)])
    assert validate_pose_calibration(calibration, "sha", .7, True)
    assert not validate_pose_calibration(None, "sha", .7, True)
    for value, threshold, proven in ((calibration, .8, True), (calibration, .7, False),
                                     (dict(calibration, matcher_checkpoint_sha256="other"), .7, True)):
        with pytest.raises(ValueError): validate_pose_calibration(value, "sha", threshold, proven)
    verified = dict(status="verified", T_B_to_A=np.eye(3).tolist(), independent_evidence=[dict(supports=True)])
    assert select_verified_pose([dict(hypotheses=[verified])])["pose_status"] == "valid"
    assert select_verified_pose([dict(hypotheses=[dict(verified, status="unverified")])])["pose_status"] == "unverified"
    conflicting = dict(verified, T_B_to_A=[[1,0,2],[0,1,0],[0,0,1]])
    assert select_verified_pose([dict(hypotheses=[verified, conflicting])])["pose_status"] == "conflicting_geometry"
    reflection = dict(verified, T_B_to_A=[[-1,0,0],[0,1,0],[0,0,1]])
    assert select_verified_pose([dict(hypotheses=[reflection])])["pose_status"] == "invalid_geometry"
    def opening(uid, y):
        return dict(candidate_id=uid, geometry_status="mapped_dominant_wall", endpoints_local=[[0.,y],[1.,y]])
    pa = dict(openings=[opening("a1", 0.), opening("a2", 1.)])
    pb = dict(openings=[opening("b1", 0.), opening("b2", 1.)])
    matches = [dict(index_a=0, index_b=0), dict(index_a=1, index_b=1)]
    assert select_verified_pose(pose_proposals(pa, pb, matches, calibrated=False))["pose_status"] == "unverified"
    selected = select_verified_pose(pose_proposals(pa, pb, matches, calibrated=True))
    assert selected["pose_status"] == "valid"
    assert np.asarray(selected["T_B_to_A"]) == pytest.approx(np.eye(3))


def test_synthetic_four_source_matcher_training_runs_without_real_data(tmp_path, monkeypatch):
    from portallayout.opening_benchmark import matcher as bridge
    from portallayout.opening_benchmark import matcher_training
    from portallayout.opening_benchmark.matcher_training import train_common_matcher
    monkeypatch.setattr(bridge, "prediction_to_local_geometry", lambda depth: {"valid": False, "polygon_local": []})
    checkpoint = tmp_path / "aux.pt"
    torch.save(dict(schema_version="opening-benchmark.head-checkpoint.v1", model_type="A",
                    cache_contract_fingerprint="feature", audit={"status": "diagnostic_unverified_exposure"},
                    training_house_ids=["H"]), checkpoint)
    aux_sha = content_hash(checkpoint)
    labs, features, aux = [], [], []
    groups = {m: [] for m in ("A", "B", "C", "D")}
    for index, name in enumerate(("a", "b")):
        uid = "H/panos/" + name
        labs.append(label(uid, [gt("g"+name, .125, .25)]))
        path = tmp_path / (name + ".npz")
        np.savez(path, feature_1d=np.ones((8,512),np.float32), feature_2d=np.ones((1024,4,8),np.float32),
                 depth_enclosed=np.ones(8,np.float32), depth_extended=np.ones(8,np.float32), ratio=np.ones(1,np.float32))
        features.append(dict(pano_id=uid, status="ok", feature_file=path.name, feature_sha256=content_hash(path)))
        for method in groups:
            groups[method].append(prediction(uid, [candidate("c"+name, .125, .25)], method))
        aux.append(dict(prediction(uid, [], "A"), probability=[.5]*8, checkpoint_sha256=aux_sha))
    pair = dict(pair_id="p", pano_a=labs[0]["pano_id"], pano_b=labs[1]["pano_id"], house_id="H",
                label="positive", review_status="confirmed", correspondence_complete=True,
                correspondences=[dict(instance_a="ga", instance_b="gb", category="door")])
    protocol = dict(fit=["H"], selection=["V"], calibration=["C"], test_candidate=["T"], test_freshness_status="unknown")
    args = ([pair], labs, groups, aux, dict(items=features, contract_fingerprint="feature"), tmp_path, protocol, checkpoint)
    closed_labs = copy.deepcopy(labs)
    for view in closed_labs: view["instances"][0]["door_state"] = "closed"
    with pytest.raises(ValueError, match="no confirmed open-door correspondence"):
        train_common_matcher([pair], closed_labs, groups, aux, dict(items=features, contract_fingerprint="feature"),
                             tmp_path, protocol, checkpoint, tmp_path / "denied_matcher", steps=2,
                             diagnostic_allow_unverified=True)
    report = train_common_matcher(*args, tmp_path / "matcher", steps=2, checkpoint_interval=1,
                                  diagnostic_allow_unverified=True)
    assert report["updates"] == 2 and report["status"] == "trained_not_calibrated"
    assert report["supervision_counts"] == {"A":1, "B":1, "C":1, "D":1}
    assert (tmp_path / "matcher" / "matcher.pt").is_file()
    original, calls = matcher_training.assignment_loss, []
    def interrupt(*args, **kwargs):
        calls.append(True)
        if len(calls) == 2: raise RuntimeError("simulated interruption")
        return original(*args, **kwargs)
    monkeypatch.setattr(matcher_training, "assignment_loss", interrupt)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        train_common_matcher(*args, tmp_path / "resume_matcher", steps=2, checkpoint_interval=1,
                             diagnostic_allow_unverified=True)
    monkeypatch.setattr(matcher_training, "assignment_loss", original)
    restored = train_common_matcher(*args, tmp_path / "resume_matcher", steps=2, checkpoint_interval=1,
                                    diagnostic_allow_unverified=True, resume=True)
    assert restored["history"] == report["history"]
    with pytest.raises(ValueError, match="contract"):
        train_common_matcher(*args, tmp_path / "resume_matcher", steps=3, checkpoint_interval=1,
                             diagnostic_allow_unverified=True, resume=True)


def test_layout_training_setup_is_house_isolated_and_cannot_delete_old_checkpoints(tmp_path, monkeypatch):
    import yaml
    from portallayout.opening_benchmark import layout_setup
    raw = tmp_path / "raw"
    for house in ("1", "2", "3", "4"):
        (raw / house).mkdir(parents=True)
        (raw / house / "zind_data.json").write_text("{}")
    simplicity = tmp_path / "simplicity.json"; simplicity.write_text("{}")
    base = tmp_path / "base.yaml"; base.write_text("MODEL: {}\nDATA: {}\nTRAIN: {}\nCKPT: {}\n")
    weights = tmp_path / "checkpoints" / "resnet50-0676ba61.pth"
    weights.parent.mkdir(); weights.write_bytes(b"synthetic initial weights")
    monkeypatch.setattr(layout_setup, "IMAGENET_RESNET50_SHA256", content_hash(weights))
    protocol = dict(fit=["1"], selection=["2"], calibration=["3"], test_candidate=["4"], test_freshness_status="unknown")
    out = tmp_path / "setup"
    report = layout_setup.prepare_layout_training(protocol, raw, simplicity, base, weights, out)
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    assert report["training_started"] is False
    assert (out / "dataset" / "1").is_symlink() and (out / "dataset" / "2").is_symlink()
    assert not (out / "dataset" / "3").exists() and not (out / "dataset" / "4").exists()
    assert cfg["TRAIN"]["LOAD_CKPT"] is False and cfg["TRAIN"]["SCRATCH"] is False
    checkpoint = out / "checkpoints" / "model.pt"; checkpoint.parent.mkdir(); checkpoint.write_bytes(b"test")
    provenance = layout_setup.layout_provenance(out / "setup_report.json", checkpoint, tmp_path / "provenance.json")
    assert provenance["training_house_ids"] == ["1"] and provenance["model_selection_house_ids"] == ["2"]
    assert provenance["status"] == "declaration_requires_training_log_and_checkpoint_review"
