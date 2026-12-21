"""Train one source-balanced matcher using reviewed offline correspondence sets."""
from __future__ import annotations

import random
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch

from portallayout.models.opening_pair_matcher import OpeningPairMatcher, assignment_loss
from portallayout.models.opening_representation import OpeningRepresentationEncoder
from portallayout.utils.frozen_opening_cache import pair_views
from portallayout.utils.opening_pair_checkpoint import checkpoint_payload, load_checkpoint, save_checkpoint, weights_hash
from portallayout.utils.opening_representation_adapter import prepare_opening_representation_batch
from portallayout.utils.room_feature_cache import content_hash, fingerprint, write_json_atomic

from .matcher import external_prediction_record, match_external_pairs, validate_pair_input
from .metrics import evaluate_pairs
from .pair_labels import assignment_targets
from .resume import random_state, restore_random_state
from .semantics import HEAD_TARGET_SEMANTICS, MATCHER_TARGET_SEMANTICS, target_instance


def build_training_examples(pair_labels, view_labels, prediction_groups, fit_houses):
    labels = {x["pano_id"]: x for x in view_labels}
    if len(labels) != len(view_labels): raise ValueError("duplicate view labels")
    indexes = {}
    for method, records in prediction_groups.items():
        lookup = {x["pano_id"]: x for x in records}
        if len(lookup) != len(records) or any(x.get("source_method") != method for x in records):
            raise ValueError("source prediction IDs or method mismatch")
        indexes[method] = lookup
    examples, excluded = defaultdict(list), Counter()
    for pair in pair_labels:
        if pair["house_id"] not in fit_houses:
            continue
        if pair.get("review_status") != "confirmed" or pair.get("correspondence_complete") is not True or pair.get("label") not in ("positive", "negative"):
            excluded["unknown_pair"] += 1; continue
        a, b = pair["pano_a"], pair["pano_b"]
        if a not in labels or b not in labels or labels[a]["house_id"] != pair["house_id"] or labels[b]["house_id"] != pair["house_id"]:
            raise ValueError("pair label/image house mismatch")
        for method, lookup in indexes.items():
            pa, pb = lookup.get(a), lookup.get(b)
            if pa is None or pb is None or pa["status"] not in ("ok", "no_candidates") or pb["status"] not in ("ok", "no_candidates"):
                excluded[method + ":source_unavailable"] += 1; continue
            if not pa["candidates"] or not pb["candidates"]:
                excluded[method + ":no_candidates_no_assignment_gradient"] += 1; continue
            target_a, target_b = assignment_targets(pair, labels[a], labels[b], pa, pb)
            if all(x == -2 for x in target_a + target_b):
                excluded[method + ":no_known_targets"] += 1; continue
            examples[method].append({"pair_id": pair["pair_id"], "house_id": pair["house_id"],
                "pano_a": a, "pano_b": b, "prediction_a": pa, "prediction_b": pb,
                "target_a": target_a, "target_b": target_b})
    return examples, dict(excluded)


def reviewed_selection_ap(pairs, labels, predictions, auxiliary, index, root, checkpoint, device):
    """House-macro AP of correct, accepted cross-room top-1 pairs; misses stay in recall."""
    if not pairs:
        raise ValueError("controlled fine tuning needs reviewed cross-room selection pairs")
    public = [validate_pair_input(dict(schema_version="opening-benchmark.pair-input.v1",
              **{k: p[k] for k in ("pair_id","house_id","floor_id","pano_a","pano_b")})) for p in pairs]
    decisions = match_external_pairs(public, predictions, auxiliary, index, root, checkpoint, 0.,
                                     device, diagnostic_allow_unverified=True)
    report = evaluate_pairs(pairs, labels, predictions, decisions, ("door","opening"))
    confidence = {d["pair_id"]: d.get("confidence") for d in decisions}
    from portallayout.evaluation.opening_matching import average_precision
    by_house = defaultdict(list)
    for row in report["per_pair"]:
        if not row["eligible"]:
            continue
        score = confidence[row["pair_id"]]
        known = row["status"] not in ("indeterminate_selected","other_closed_door","other_valid_category")
        matches = [dict(confidence=score, target=int(row["correct"]))] if score is not None and known else []
        by_house[row["house_id"]].append(dict(positive_cells=int(row["label"]=="positive"), matches=matches))
    scores = [average_precision(rows) for rows in by_house.values()]
    valid = [v for v in scores if v is not None]
    if not valid:
        raise ValueError("no evaluable cross-room positive selection houses")
    return dict(house_macro_ap=sum(valid)/len(valid), positive_houses=len(valid),
                manifest_pairs=len(pairs), eligible_pairs=report["eligible_pairs"])


def train_common_matcher(pair_labels, view_labels, prediction_groups, auxiliary_predictions,
                         feature_index, cache_root, protocol, auxiliary_checkpoint, output,
                         steps=200, seed=123, device="cpu", diagnostic_allow_unverified=False, artifact_hashes=None,
                         resume=False, checkpoint_interval=25, controlled_sources=False, initialization=None):
    if type(steps) is not int or steps < 1 or type(checkpoint_interval) is not int or checkpoint_interval < 1:
        raise ValueError("steps and checkpoint interval must be positive")
    if controlled_sources:
        allowed = {"E1_equal_C", "E2_equal_C", "E2_high_recall", "C"}
        if not prediction_groups or set(prediction_groups) - allowed:
            raise ValueError("unknown controlled frontend")
    elif set(prediction_groups) != {"A", "B", "C", "D"}: raise ValueError("all four candidate sources are required")
    roles = {k: set(map(str, protocol[k])) for k in ("fit", "selection", "calibration", "test_candidate")}
    if any(a & b for i, a in enumerate(roles.values()) for b in list(roles.values())[i+1:]):
        raise ValueError("house protocol overlaps")
    by_view = {x["pano_id"]: {i["instance_id"]: i for i in x.get("instances", [])} for x in view_labels}
    target_categories = {"door", "opening"} if controlled_sources else {"door"}
    has_target_pair = any(
        pair.get("house_id") in roles["fit"] and pair.get("review_status") == "confirmed" and
        pair.get("label") == "positive" and pair.get("correspondence_complete") is True and
        any(c.get("category") in target_categories and
            target_instance(by_view.get(pair["pano_a"], {}).get(c.get("instance_a"), {})) and
            target_instance(by_view.get(pair["pano_b"], {}).get(c.get("instance_b"), {}))
            for c in pair.get("correspondences", [])) for pair in pair_labels)
    if not has_target_pair:
        raise ValueError("matcher fit data has no confirmed open-door or opening correspondence" if controlled_sources
                         else "matcher fit data has no confirmed open-door correspondence")
    aux = {x["pano_id"]: x for x in auxiliary_predictions}
    features = {x["pano_id"]: x for x in feature_index["items"]}
    if len(aux) != len(auxiliary_predictions) or len(features) != len(feature_index["items"]):
        raise ValueError("duplicate features or auxiliary predictions")
    aux_sha = content_hash(auxiliary_checkpoint)
    checkpoint = torch.load(str(auxiliary_checkpoint), map_location="cpu")
    if checkpoint.get("schema_version") != "opening-benchmark.head-checkpoint.v1" or checkpoint.get("model_type") != "A":
        raise ValueError("common auxiliary checkpoint must be benchmark A")
    if checkpoint.get("cache_contract_fingerprint") != feature_index["contract_fingerprint"]:
        compatible = (controlled_sources and diagnostic_allow_unverified and
                      checkpoint.get("backbone_checkpoint_sha256") == feature_index["backbone_checkpoint_sha256"] and
                      feature_index["contract"].get("branch_order") == "extended_first" and
                      feature_index["contract"].get("matcher_features") == {"pyramid_level": 2, "adaptive_pool_hw": [16, 64]})
        if not compatible:
            raise ValueError("auxiliary model and feature contract mismatch")
    if any(x.get("source_method") != "A" or x.get("checkpoint_sha256") != aux_sha
           for x in aux.values() if x.get("status") in ("ok", "no_candidates")):
        raise ValueError("auxiliary predictions must use the same A checkpoint")
    proven = (checkpoint.get("audit", {}).get("status") == "declaration_disjoint_requires_evidence_review" and
              checkpoint.get("target_semantics") == HEAD_TARGET_SEMANTICS and
              protocol.get("test_freshness_status") == "audit_complete" and
              not set(checkpoint.get("training_house_ids", [])) & (roles["selection"] | roles["calibration"] | roles["test_candidate"]))
    if initialization is not None:
        proven = False  # A new warm start has its own upstream training exposure.
    if not proven and not diagnostic_allow_unverified:
        raise ValueError("auxiliary model or test exposure unverified")
    examples, excluded = build_training_examples(pair_labels, view_labels, prediction_groups, roles["fit"])
    if set(examples) != set(prediction_groups) or any(not v for v in examples.values()):
        raise ValueError("each requested method needs reviewed fit pairs with assignment supervision")
    out = Path(output).resolve()
    if out.exists() and any(out.iterdir()) and not resume: raise ValueError("matcher output must be new or empty")
    if resume and not (out / "matcher.last.pt").is_file(): raise ValueError("resume requires matcher.last.pt")
    out.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    encoder, matcher = OpeningRepresentationEncoder().to(device), OpeningPairMatcher().to(device)
    if initialization is not None:
        encoder, matcher, initial_state = load_checkpoint(initialization, device)
        if initial_state.get("matcher_type", "new") != "new":
            raise ValueError("review fine tuning requires the opening pair matcher")
    optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(matcher.parameters()), lr=1e-4, weight_decay=1e-4)
    contract = {"source_contract": feature_index["contract_fingerprint"], "auxiliary_checkpoint_sha256": aux_sha,
                "target_semantics": MATCHER_TARGET_SEMANTICS,
                "source_methods": sorted(prediction_groups), "fit_houses": sorted(roles["fit"]),
                "exposure_status": "declared_disjoint_requires_evidence_review" if proven else "diagnostic_unverified_exposure",
                "artifact_hashes": dict(artifact_hashes or {}),
                "salve_pretraining_exposure": "unknown", "candidate_sources_balanced": True,
                "auxiliary_probability_role": "shared_descriptor_feature_not_candidate_filter",
                "resume_contract": {"steps": steps, "seed": seed, "device": str(device),
                    "checkpoint_interval": checkpoint_interval, "pair_labels": fingerprint(pair_labels),
                    "view_labels": fingerprint(view_labels), "predictions": fingerprint(prediction_groups),
                    "auxiliary_predictions": fingerprint(auxiliary_predictions), "feature_index": fingerprint(feature_index),
                    "protocol": fingerprint(protocol)}}
    if initialization is not None:
        contract["initialization_sha256"] = content_hash(initialization)
    pools = {}
    if controlled_sources:
        contract["sampler"] = "source_then_house_then_reviewed_pair_relation"
        relations = {p["pair_id"]: (p["label"], p.get("sampling_stratum", "unstratified")) for p in pair_labels}
        for method, rows in examples.items():
            pools[method] = defaultdict(lambda: defaultdict(list))
            for row in rows:
                pools[method][row["house_id"]][relations[row["pair_id"]]].append(row)
    root = Path(cache_root).resolve(); cached = OrderedDict()
    def prepared(method, uid, prediction):
        key = (method, uid)
        if key not in cached:
            ref, ap = features.get(uid), aux.get(uid)
            if ref is None or ref.get("status") != "ok" or ap is None or ap.get("status") not in ("ok", "no_candidates"):
                raise ValueError("common feature or auxiliary probability unavailable: " + uid)
            path = (root / ref["feature_file"]).resolve(); path.relative_to(root)
            if content_hash(path) != ref["feature_sha256"]: raise ValueError("corrupt matcher feature cache")
            with np.load(path, allow_pickle=False) as f:
                arrays = {k: f[k].copy() for k in ("feature_1d", "feature_2d", "depth_enclosed", "depth_extended", "ratio")}
            record, arrays = external_prediction_record(uid, prediction, arrays, ap["probability"])
            cached[key] = (record, arrays)
        cached.move_to_end(key)
        while len(cached) > 32: cached.popitem(last=False)
        return cached[key]
    methods = sorted(examples)
    history, updates = [], 0
    generator = torch.Generator().manual_seed(seed)
    start_step = 0
    if resume:
        state = torch.load(str(out / "matcher.last.pt"), map_location="cpu")
        if state.get("schema_version") != "opening-pair-checkpoint.v1" or state.get("training_contract") != contract:
            raise ValueError("resume matcher contract differs from saved checkpoint")
        start_step, history, updates = state.get("step"), state.get("history"), state.get("updates")
        if (type(start_step) is not int or not 0 < start_step <= steps or not isinstance(history, list) or
                len(history) != start_step or type(updates) is not int or "optimizer_state" not in state or "random_state" not in state):
            raise ValueError("invalid matcher resume checkpoint")
        encoder.load_state_dict(state["encoder_state"], strict=True)
        matcher.load_state_dict(state["matcher_state"], strict=True)
        if weights_hash(encoder, matcher) != state["weights_hash"]: raise ValueError("matcher checkpoint weights changed")
        optimizer.load_state_dict(state["optimizer_state"])
        restore_random_state(state["random_state"], generator, device)
    selection = [p for p in pair_labels if p["house_id"] in roles["selection"] and
                 p.get("relation_scope") == "cross_complete_room" and p.get("review_status") == "confirmed"
                 and p.get("correspondence_complete") is True] if controlled_sources else []
    if controlled_sources and not any(p.get("label") == "positive" for p in selection):
        raise ValueError("controlled fine tuning requires reviewed positive cross-room selection pairs")
    best_ap = max((v["selection"]["house_macro_ap"] for v in history if "selection" in v), default=-1.)
    for step in range(start_step, steps):
        method = methods[step % len(methods)]
        if controlled_sources:
            by_relation = random.choice([pools[method][h] for h in sorted(pools[method])])
            example = random.choice(by_relation[random.choice(sorted(by_relation))])
        else:
            example = random.choice(examples[method])
        entries = [prepared(method, example["pano_" + side], example["prediction_" + side]) for side in ("a", "b")]
        batch = prepare_opening_representation_batch([x[0] for x in entries], [x[1] for x in entries], device)
        encoder.train(); matcher.train(); optimizer.zero_grad()
        encoded = encoder(*batch.encoder_inputs(), return_diagnostics=True)
        views = pair_views(encoded, batch)
        result = matcher(views[0], views[1])
        loss = assignment_loss(result, example["target_a"], example["target_b"])
        if loss is None:
            history.append({"step": step+1, "method": method, "status": result["status"], "loss": None})
        else:
            if not torch.isfinite(loss): raise ValueError("nonfinite matcher loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(matcher.parameters()), 1.)
            optimizer.step(); updates += 1
            history.append({"step": step+1, "method": method, "status": result["status"], "loss": float(loss.detach())})
        if (step + 1) % checkpoint_interval == 0 or step + 1 == steps:
            partial = checkpoint_payload(encoder, matcher, training_status="smoke_trained", calibration=None,
                step=step+1, training_contract=contract, history=history, updates=updates,
                optimizer_state=optimizer.state_dict(), random_state=random_state(generator, device))
            if controlled_sources:
                save_checkpoint(out / "matcher.selection-input.pt", partial)
                if len(methods) != 1:
                    raise ValueError("controlled fine tuning selects a checkpoint for one candidate source")
                score = reviewed_selection_ap(selection, view_labels, prediction_groups[method], auxiliary_predictions,
                    feature_index, cache_root, out / "matcher.selection-input.pt", device)
                history[-1]["selection"] = score
                if score["house_macro_ap"] > best_ap:
                    best_ap = score["house_macro_ap"]
                    save_checkpoint(out / "matcher.best.pt", dict(partial, selection=score))
            save_checkpoint(out / "matcher.last.pt", partial)
            write_json_atomic(out / "progress.json", {"status": "running" if step+1 < steps else "complete_pending_export",
                "step": step+1, "total_steps": steps, "updates": updates})
    if updates == 0: raise ValueError("matcher produced no trainable updates")
    payload = checkpoint_payload(encoder, matcher, training_status="trained", calibration=None,
        step=steps, training_contract=contract, history=history,
        supervision_counts={k: len(v) for k, v in examples.items()}, excluded=excluded,
        note="training completed; accuracy and calibration remain unverified")
    if controlled_sources:
        best = torch.load(str(out / "matcher.best.pt"), map_location="cpu")
        for key in ("matcher_state", "encoder_state", "weights_hash"):
            payload[key] = best[key]
        payload.update(selection=best["selection"], selected_step=best["step"])
    save_checkpoint(out / "matcher.pt", payload)
    report = {"schema_version": "opening-benchmark.matcher-training.v1", "status": "trained_not_calibrated",
              "steps": steps, "updates": updates, "seed": seed, "training_contract": contract,
              "supervision_counts": {k: len(v) for k, v in examples.items()}, "excluded": excluded, "history": history}
    write_json_atomic(out / "training_report.json", report)
    write_json_atomic(out / "progress.json", {"status": "trained_not_calibrated", "step": steps,
                                            "total_steps": steps, "updates": updates})
    return report
