"""Prediction-only bridge from external candidates to the frozen pair matcher."""
from __future__ import annotations

import hashlib
import itertools
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from portallayout.engine.cross_scene_estimator import opening_candidates_from_intervals
from portallayout.engine.single_view_prediction import prediction_to_local_geometry
from portallayout.engine.opening_pair_pipeline import pose_proposals
from portallayout.models.opening_pair_matcher import mutual_matches
from portallayout.utils.frozen_opening_cache import pair_views
from portallayout.utils.opening_pair_checkpoint import load_checkpoint
from portallayout.utils.opening_representation_adapter import prepare_opening_representation_batch
from portallayout.utils.room_feature_cache import content_hash

from .circular import CircularInterval, circular_iou
from .semantics import MATCHER_TARGET_SEMANTICS
from .data import validate_public_input


def make_public_pairs(inputs):
    groups = defaultdict(list)
    for row in inputs:
        row = validate_public_input(row)
        groups[(row["house_id"], row["floor_id"])].append(row["pano_id"])
    if sum(map(len, groups.values())) != len({x["pano_id"] for x in inputs}):
        raise ValueError("duplicate public panorama identity")
    result = []
    for (house, floor), ids in sorted(groups.items()):
        for a, b in itertools.combinations(sorted(ids), 2):
            digest = hashlib.sha256((a + "\0" + b).encode()).hexdigest()
            result.append({"schema_version": "opening-benchmark.pair-input.v1", "pair_id": digest,
                "house_id": house, "floor_id": floor, "pano_a": a, "pano_b": b})
    return result


def validate_pair_input(pair):
    expected = {"schema_version", "pair_id", "house_id", "floor_id", "pano_a", "pano_b"}
    if set(pair) != expected or pair["schema_version"] != "opening-benchmark.pair-input.v1":
        raise ValueError("pair input must use the exact GT-free schema")
    if pair["pano_a"] == pair["pano_b"]:
        raise ValueError("pair requires different images")
    expected_id = hashlib.sha256((pair["pano_a"] + "\0" + pair["pano_b"]).encode()).hexdigest()
    if pair["pano_a"] > pair["pano_b"] or pair["pair_id"] != expected_id:
        raise ValueError("pair identity or canonical ordering mismatch")
    return pair


def quantize_interval(interval, token_count):
    if type(token_count) is not int or token_count < 2:
        raise ValueError("invalid token count")
    if interval.full_circle:
        return 0, token_count - 1
    start = int(math.floor(interval.start * token_count))
    end_unwrapped = interval.start * token_count + interval.width * token_count
    end = int(math.ceil(end_unwrapped - 1e-10) - 1)
    if end - start + 1 >= token_count:
        return 0, token_count - 1
    return start, end % token_count


def external_prediction_record(pano_id, prediction, arrays, auxiliary_probability):
    """Map arbitrary method candidates onto the common predicted geometry."""
    if prediction["pano_id"] != pano_id or prediction["status"] not in ("ok", "no_candidates"):
        raise ValueError("prediction unavailable or wrong panorama")
    n = len(arrays["depth_enclosed"])
    probability = np.asarray(auxiliary_probability, dtype=np.float32)
    if probability.shape != (n,) or not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("invalid common auxiliary probability")
    geometry = prediction_to_local_geometry(arrays["depth_enclosed"])
    intervals, openings = [], []
    for candidate in prediction["candidates"]:
        native = CircularInterval.from_record(candidate)
        start, end = quantize_interval(native, n)
        intervals.append((start, end))
        quantized = CircularInterval.from_tokens(start, end, n)
        openings.append({"candidate_id": candidate["candidate_id"], "token_interval_inclusive": [start, end],
            "crosses_seam": start > end, "geometry_status": "unavailable", "wall_index": None,
            "endpoints_local": None, "source_method": prediction["source_method"],
            "interval": native.as_dict(), "score": candidate.get("score"),
            "candidate_source": candidate.get("candidate_source", prediction["source_method"]),
            "quantization_iou": circular_iou(native, quantized)})
    mapping_error = None
    if intervals and geometry["valid"]:
        points = np.asarray(geometry["polygon_local"], dtype=float)
        layout = {"layoutPoints": {"points": [{"xyz": [float(x), 1., float(z)]} for x, z in points]}}
        try:
            mapped = opening_candidates_from_intervals(layout, intervals, probability)
            if len(mapped) != len(openings): raise ValueError("geometry candidate count mismatch")
            for opening, item in zip(openings, mapped):
                a, b = points[item.wall_index], points[(item.wall_index + 1) % len(points)]
                opening.update(geometry_status="mapped_dominant_wall", wall_index=item.wall_index,
                    wall_ratios=[item.start_ratio, item.end_ratio],
                    endpoints_local=[(a + item.start_ratio * (b-a)).tolist(), (a + item.end_ratio * (b-a)).tolist()],
                    geometry_quality=item.metrics)
        except (ValueError, RuntimeError, IndexError) as exc:
            mapping_error = str(exc)
    prepared_arrays = dict(arrays, opening_probability=probability)
    record = {"observation_id": pano_id, "prediction": {
        "coordinate_spec": {"frame": "bi_panorama_local_xz", "units": "camera_height_normalized"},
        "geometry": {"enclosed": geometry}, "openings": openings, "geometry_mapping_error": mapping_error}}
    return record, prepared_arrays


def select_verified_pose(proposals):
    """Select only mutually coherent hypotheses supported by independent openings."""
    verified = [h for proposal in proposals for h in proposal.get("hypotheses", [])
                if h.get("status") == "verified" and h.get("independent_evidence") and
                all(e.get("supports") is True for e in h["independent_evidence"])]
    if not verified:
        statuses = {p.get("status") for p in proposals}
        return {"pose_status": "geometry_unavailable" if not proposals else "ambiguous_geometry" if "ambiguous" in statuses
                else "geometry_rejected" if statuses == {"rejected"} else "unverified"}
    matrices = [np.asarray(h.get("T_B_to_A"), dtype=float) for h in verified]
    if any(m.shape != (3, 3) or not np.isfinite(m).all() or not np.allclose(m[2], [0, 0, 1]) for m in matrices):
        return {"pose_status": "invalid_geometry"}
    for matrix in matrices:
        linear, scale2 = matrix[:2, :2], np.linalg.det(matrix[:2, :2])
        if scale2 <= 0 or not np.allclose(linear.T @ linear, np.eye(2) * scale2, atol=1e-4, rtol=1e-4):
            return {"pose_status": "invalid_geometry"}
    if any(not np.allclose(m, matrices[0], rtol=.05, atol=.05) for m in matrices[1:]):
        return {"pose_status": "conflicting_geometry"}
    return {"pose_status": "valid", "T_B_to_A": matrices[0].tolist(),
            "pose_coordinate_spec": {"frame": "bi_panorama_local_xz", "units": "camera_height_normalized", "direction": "B_to_A"},
            "pose_selection": "calibrated_correspondences_and_independent_opening_evidence",
            "verified_pose_hypotheses": len(verified)}


def validate_pose_calibration(calibration, checkpoint_sha, threshold, proven):
    """A diagnostic matcher or unbound threshold cannot produce a valid pose."""
    if calibration is None: return False
    points = calibration.get("workpoints", [])
    matches = [x for x in points if x.get("feasible") is True and x.get("threshold") == calibration.get("selected_threshold")]
    selected = calibration.get("selected_threshold")
    if (not proven or calibration.get("status") != "selected" or not matches or
            calibration.get("door_state_policy") != "open_only" or
            calibration.get("matcher_checkpoint_sha256") != checkpoint_sha or
            calibration.get("matcher_inference_roles") != ["matched_contract"] or
            calibration.get("protocol_test_freshness_status") != "audit_complete" or
            calibration.get("evaluation_code_sha256") != content_hash(Path(__file__).with_name("metrics.py")) or
            calibration.get("semantics_code_sha256") != content_hash(Path(__file__).with_name("semantics.py")) or
            not calibration.get("protocol_sha256") or not isinstance(selected, (float, int)) or
            float(selected) != float(threshold)):
        raise ValueError("pose calibration does not bind a selected workpoint to this verified matcher")
    return True


def fixed_candidate_rankings(left, right, output, record_a, record_b):
    """Forced top-1 on identical candidate cells. Width assumes shared camera height."""
    ia, ib = output['indices_a'].tolist(), output['indices_b'].tolist()
    cosine = torch.nn.functional.normalize(left.descriptors[ia], dim=-1) @ torch.nn.functional.normalize(
        right.descriptors[ib], dim=-1).T
    def width(record, index):
        points = record['prediction']['openings'][index].get('endpoints_local')
        return float(np.linalg.norm(np.subtract(*points))) if points is not None else 0.
    scores = {'matcher': [], 'cosine': [], 'width_ratio': []}
    for i, a in enumerate(ia):
        for j, b in enumerate(ib):
            ids = (left.candidate_ids[a], right.candidate_ids[b])
            scores['matcher'].append((float(output['scores'][i, j]), *ids))
            scores['cosine'].append((float(cosine[i, j]), *ids))
            wa, wb = width(record_a, a), width(record_b, b)
            if min(wa, wb) > 0:
                scores['width_ratio'].append((min(wa, wb) / max(wa, wb), *ids))
    rankings = {}
    for method, values in scores.items():
        if values:
            score, a, b = min(values, key=lambda item: (-item[0], item[1:]))
            rankings[method] = dict(score=score, candidate_a=a, candidate_b=b, scorable_cells=len(values))
    return rankings


def match_external_pairs(pair_inputs, predictions, auxiliary_predictions, feature_index, cache_root,
                         checkpoint_path, threshold, device="cpu", diagnostic_allow_unverified=False,
                         calibration=None, calibration_sha256=None, report_rankings=False,
                         report_assignment=False):
    """Use one checkpoint, feature cache and A probability map for all sources."""
    pairs = [validate_pair_input(x) for x in pair_inputs]
    source = {x["pano_id"]: x for x in predictions}
    aux = {x["pano_id"]: x for x in auxiliary_predictions}
    features = {x["pano_id"]: x for x in feature_index["items"]}
    if len(source) != len(predictions) or len(aux) != len(auxiliary_predictions) or len(features) != len(feature_index["items"]):
        raise ValueError("duplicate view in matcher inputs")
    if len({x["pair_id"] for x in pairs}) != len(pairs):
        raise ValueError("duplicate pair ID")
    if any(x.get("source_method") != "A" for x in aux.values()):
        raise ValueError("auxiliary probability must come from A for every method")
    aux_hashes = {x.get("checkpoint_sha256") for x in aux.values() if x.get("status") in ("ok", "no_candidates")}
    if len(aux_hashes) != 1 or None in aux_hashes:
        raise ValueError("common A auxiliary checkpoint identity is not unique")
    encoder, matcher, state = load_checkpoint(checkpoint_path, device)
    contract = state.get("training_contract", {})
    exact_contract = contract.get("source_contract") == feature_index["contract_fingerprint"]
    exact_aux = contract.get("auxiliary_checkpoint_sha256") == next(iter(aux_hashes))
    proven = (state.get("training_status") == "trained" and exact_contract and exact_aux and
              contract.get("target_semantics") == MATCHER_TARGET_SEMANTICS and
              contract.get("exposure_status") == "declared_disjoint_requires_evidence_review")
    if not proven and not diagnostic_allow_unverified:
        raise ValueError("matcher training source, common auxiliary signal, or exposure is unverified")
    if not 0 <= float(threshold) <= 1:
        raise ValueError("matcher threshold must be in [0, 1]")
    encoder.eval(); matcher.eval()
    cache_root = Path(cache_root).resolve()
    checkpoint_sha = content_hash(checkpoint_path)
    calibrated = validate_pose_calibration(calibration, checkpoint_sha, threshold, proven)
    encoded, failures, source_records = {}, {}, {}
    required = sorted({pair[k] for pair in pairs for k in ("pano_a", "pano_b")})
    for uid in required:
        pred, ref, ap = source.get(uid), features.get(uid), aux.get(uid)
        if pred is None or ref is None or ap is None or pred.get("status") not in ("ok", "no_candidates") or ref.get("status") != "ok" or ap.get("status") not in ("ok", "no_candidates"):
            failures[uid] = "frontend_feature_or_auxiliary_unavailable"; continue
        try:
            path = (cache_root / ref["feature_file"]).resolve(); path.relative_to(cache_root)
            if content_hash(path) != ref["feature_sha256"]: raise ValueError("feature tensor hash mismatch")
            with np.load(path, allow_pickle=False) as f:
                arrays = {k: f[k].copy() for k in ("feature_1d", "feature_2d", "depth_enclosed", "depth_extended", "ratio")}
            record, common_arrays = external_prediction_record(uid, pred, arrays, ap["probability"])
            prepared = prepare_opening_representation_batch([record], [common_arrays], device)
            with torch.inference_mode():
                encoded_result = encoder(*prepared.encoder_inputs(), return_diagnostics=True)
            encoded[uid] = pair_views(encoded_result, prepared)[0]
            source_records[uid] = record
        except (KeyError, ValueError, OSError, RuntimeError) as exc:
            failures[uid] = str(exc)
    decisions = []
    for pair in pairs:
        a, b = pair["pano_a"], pair["pano_b"]
        row = {"pair_id": pair["pair_id"], "status": "inference_failed", "checkpoint_sha256": checkpoint_sha,
               "threshold": float(threshold), "inference_role": "matched_contract" if proven else "diagnostic_unverified",
               "ground_truth_read": False, "pose_status": "not_attempted", "calibration_sha256": calibration_sha256}
        if a in failures or b in failures:
            row["error"] = {k: failures[k] for k in (a, b) if k in failures}
        else:
            try:
                with torch.inference_mode(): result = matcher(encoded[a], encoded[b])
                if result["status"] == "no_candidates":
                    row["status"] = "no_candidates"
                elif result["status"] != "assigned":
                    row.update(status="inference_failed", error=result["status"])
                else:
                    if report_assignment:
                        row["assignment"] = {
                            "ids_a": [encoded[a].candidate_ids[i] for i in result["indices_a"].tolist()],
                            "ids_b": [encoded[b].candidate_ids[i] for i in result["indices_b"].tolist()],
                            **{key: result[key].tolist() for key in ("scores", "conditional_ab", "conditional_ba")},
                        }
                    if report_rankings:
                        row["forced_rankings"] = fixed_candidate_rankings(encoded[a], encoded[b], result,
                                                                         source_records[a], source_records[b])
                    all_matches = mutual_matches(result, 0.0)
                    if all_matches:
                        best_raw = sorted(all_matches, key=lambda m: (-m["confidence"], m["index_a"], m["index_b"]))[0]
                        row.update(best_mutual_candidate_a=encoded[a].candidate_ids[best_raw["index_a"]],
                                   best_mutual_candidate_b=encoded[b].candidate_ids[best_raw["index_b"]],
                                   best_mutual_confidence=best_raw["confidence"])
                    matches = [m for m in all_matches if m["confidence"] >= threshold]
                    if matches:
                        best = sorted(matches, key=lambda m: (-m["confidence"], m["index_a"], m["index_b"]))[0]
                        row.update(status="accepted", candidate_a=encoded[a].candidate_ids[best["index_a"]],
                                   candidate_b=encoded[b].candidate_ids[best["index_b"]], confidence=best["confidence"],
                                   mutual_match_count=len(matches))
                        row["pose_proposals"] = pose_proposals(source_records[a]["prediction"], source_records[b]["prediction"], matches, calibrated=calibrated)
                        row.update(select_verified_pose(row["pose_proposals"]))
                    else:
                        row["status"] = "no_match"
            except (RuntimeError, ValueError) as exc:
                row.update(status="inference_failed", error=str(exc))
        decisions.append(row)
    return decisions
