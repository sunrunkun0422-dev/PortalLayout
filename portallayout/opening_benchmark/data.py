"""Offline ZInD projection, review import and house-isolated protocols."""
from __future__ import annotations

import copy
import hashlib
import math
from collections import Counter
from pathlib import Path

from .circular import CircularInterval
from .semantics import DOOR_STATES


def stable_order(seed, value):
    return hashlib.sha256((str(seed) + "\0" + str(value)).encode("utf-8")).hexdigest()


def pano_identity(house_id, image_path):
    path = Path(image_path)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("unsafe image path")
    house = str(house_id)
    if not house or "/" in house or ".." in house:
        raise ValueError("invalid house id")
    return house + "/" + path.as_posix()


def project_segment(endpoints):
    """Project local ZInD floor endpoints, following interface_token_interval.

    The shortest angular arc is a geometric assumption and not a visibility
    judgment. Degenerate, zero-distance and exactly half-circle cases are
    retained as unresolved by the calling exporter.
    """
    if len(endpoints) != 2:
        raise ValueError("segment needs two endpoints")
    angles = []
    for point in endpoints:
        if len(point) != 2:
            raise ValueError("segment endpoint must be 2D")
        x, y = (float(point[0]), float(point[1]))
        if not math.isfinite(x) or not math.isfinite(y) or math.hypot(x, y) <= 1e-12:
            raise ValueError("invalid segment endpoint")
        angles.append((math.atan2(-x, y) / (2 * math.pi) + 0.5) % 1.0)
    forward = (angles[1] - angles[0]) % 1.0
    if min(forward, 1 - forward) <= 1e-12 or abs(forward - 0.5) <= 1e-12:
        raise ValueError("segment has degenerate or ambiguous angular span")
    return CircularInterval(*angles) if forward < 0.5 else CircularInterval(angles[1], angles[0])


def project_pano(house_id, floor_id, complete_room_id, partial_room_id, pano_id, pano):
    """Create provisional instance labels; missing labels never mean negative."""
    image_path = pano.get("image_path")
    if not isinstance(image_path, str) or not image_path:
        raise ValueError("panorama has no image path")
    uid = pano_identity(house_id, image_path)
    layout = pano.get("layout_raw")
    issues, instances = [], []
    if not isinstance(layout, dict):
        layout = {}
        issues.append("missing_layout_raw")
    for category, key in (("door", "doors"), ("opening", "openings"), ("window", "windows")):
        raw = layout.get(key)
        if not isinstance(raw, list):
            issues.append("missing_or_invalid_" + key)
            continue
        if len(raw) % 3:
            issues.append("incomplete_" + key + "_triplet")
        for offset in range(0, len(raw) - 2, 3):
            source = {"layout": "layout_raw", "field": key, "index": offset // 3}
            try:
                interval = project_segment(raw[offset:offset + 2])
                heights = [float(x) for x in raw[offset + 2]]
                if len(heights) != 2 or not all(math.isfinite(x) for x in heights):
                    raise ValueError("invalid vertical extent")
            except (TypeError, ValueError, IndexError) as exc:
                issues.append("{}[{}]:{}".format(key, offset // 3, exc))
                continue
            instances.append({"instance_id": uid + "#" + category + ":" + str(offset // 3),
                "category": category, **interval.as_dict(), "review_status": "unreviewed",
                **({"door_state": "unknown"} if category == "door" else {}),
                "visibility": "unknown", "occlusion": "unknown", "source": source, "local_endpoints": raw[offset:offset+2],
                "distance_proxy_camera_height": math.hypot(
                    (float(raw[offset][0]) + float(raw[offset+1][0])) / 2,
                    (float(raw[offset][1]) + float(raw[offset+1][1])) / 2),
                "vertical_extent": heights, "projection": "shortest_zind_longitude_arc"})
    return {"schema_version": "opening-benchmark.labels.v1", "pano_id": uid,
            "house_id": str(house_id), "floor_id": str(floor_id),
            "complete_room_id": str(complete_room_id), "partial_room_id": str(partial_room_id),
            "source_pano_id": str(pano_id), "image_relative_path": uid,
            "is_primary": pano.get("is_primary"), "is_inside": pano.get("is_inside"),
            "annotation_complete": "unknown", "review_status": "unreviewed",
            "label_source": "zind_layout_raw_projected_not_human_verified",
            "offline_pose_source": {"floor_plan_transformation": pano.get("floor_plan_transformation"),
                                    "camera_height": pano.get("camera_height")},
            "source_issues": issues, "instances": instances}


def iter_house_panos(house_id, data):
    for floor_id, floor in sorted(data.get("merger", {}).items()):
        for complete_id, complete in sorted(floor.items()):
            for partial_id, partial in sorted(complete.items()):
                for pano_id, pano in sorted(partial.items()):
                    if isinstance(pano, dict) and pano.get("image_path"):
                        yield project_pano(house_id, floor_id, complete_id, partial_id, pano_id, pano)


def public_input(label):
    """Strip all annotations and room-membership information from a view."""
    return {"schema_version": "opening-benchmark.input.v1", "pano_id": label["pano_id"],
            "house_id": label["house_id"], "floor_id": label["floor_id"],
            "image_relative_path": label["image_relative_path"]}


def validate_public_input(record):
    allowed = {"schema_version", "pano_id", "house_id", "floor_id", "image_relative_path"}
    if set(record) != allowed or record["schema_version"] != "opening-benchmark.input.v1":
        raise ValueError("input must contain the exact RGB-only public schema")
    path = record["image_relative_path"]
    prefix = str(record["house_id"]) + "/"
    if not isinstance(path, str) or not path.startswith(prefix):
        raise ValueError("image identity does not match house")
    if pano_identity(record["house_id"], path[len(prefix):]) != record["pano_id"]:
        raise ValueError("pano identity does not match image")
    return record


def apply_review(label, review):
    """Apply a complete explicit per-image review; never infer review outcomes."""
    if review.get("pano_id") != label["pano_id"]:
        raise ValueError("review panorama mismatch")
    if not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
        raise ValueError("reviewer is required")
    if not isinstance(review.get("reviewed_at"), str) or not review["reviewed_at"].strip():
        raise ValueError("review timestamp is required")
    if type(review.get("exhaustive")) is not bool:
        raise ValueError("exhaustive must be an explicit boolean")
    rows = review.get("instances")
    if not isinstance(rows, list):
        raise ValueError("review must enumerate every source instance")
    by_id = {x.get("instance_id"): x for x in rows}
    expected = {x["instance_id"] for x in label["instances"]}
    if len(by_id) != len(rows) or set(by_id) != expected:
        raise ValueError("review must enumerate every original instance exactly once")
    result = copy.deepcopy(label)
    result["instances"] = []
    for original in label["instances"]:
        row = by_id[original["instance_id"]]
        status, visibility = row.get("status"), row.get("visibility")
        if status not in ("confirmed", "unknown", "rejected"):
            raise ValueError("invalid instance review status")
        if visibility not in ("visible", "not_visible", "unknown"):
            raise ValueError("invalid instance visibility")
        if status == "confirmed" and visibility != "visible":
            raise ValueError("confirmed targets must be visible")
        item = copy.deepcopy(original)
        item.update(review_status=status, visibility=visibility)
        occlusion = row.get("occlusion", "unknown")
        if occlusion not in ("none", "partial", "heavy", "unknown"):
            raise ValueError("invalid occlusion category")
        item["occlusion"] = occlusion
        if "category" in row:
            if row["category"] not in ("door", "opening", "window", "unknown"):
                raise ValueError("invalid reviewed category")
            item["category"] = row["category"]
        if item["category"] == "door":
            state = row.get("door_state", item.get("door_state", "unknown"))
            if state not in DOOR_STATES: raise ValueError("invalid reviewed door state")
            if "door_state" in row:
                if "door_state" in item:
                    prior = {k: copy.deepcopy(item[k]) for k in ("door_state", "door_state_source", "door_state_review") if k in item}
                    item.setdefault("door_state_history", []).append(prior)
                item["door_state_source"] = "reviewer_explicit_review"
                item["door_state_review"] = {"state": state, "reviewer": review["reviewer"], "reviewed_at": review["reviewed_at"]}
            item["door_state"] = state
        else:
            prior = {k: copy.deepcopy(item[k]) for k in ("door_state", "door_state_source", "door_state_review") if k in item}
            if prior: item.setdefault("door_state_history", []).append(prior)
            for key in ("door_state", "door_state_source", "door_state_review"): item.pop(key, None)
        if "interval" in row:
            item.update(CircularInterval.from_record(row["interval"]).as_dict())
        if row.get("vertical_endpoints") is not None:
            vertical = [float(x) for x in row["vertical_endpoints"]]
            if len(vertical) != 4 or not all(math.isfinite(x) and 0 <= x <= 1 for x in vertical):
                raise ValueError("vertical_endpoints must contain four normalized values")
            item["vertical_endpoints"] = vertical
        item["review_note"] = str(row.get("note", ""))
        result["instances"].append(item)
    existing_ids = {x["instance_id"] for x in result["instances"]}
    for index, row in enumerate(review.get("additions", [])):
        if row.get("category") not in ("door", "opening", "window", "unknown"):
            raise ValueError("invalid manually added category")
        if row.get("status") not in ("confirmed", "unknown") or row.get("visibility") not in ("visible", "unknown", "not_visible"):
            raise ValueError("manual additions require explicit status and visibility")
        if row["status"] == "confirmed" and row["visibility"] != "visible":
            raise ValueError("confirmed additions must be visible")
        if row.get("occlusion", "unknown") not in ("none", "partial", "heavy", "unknown"):
            raise ValueError("invalid added instance occlusion")
        candidate_id = label["pano_id"] + "#manual:" + str(index)
        while candidate_id in existing_ids:
            index += 1
            candidate_id = label["pano_id"] + "#manual:" + str(index)
        existing_ids.add(candidate_id)
        state = row.get("door_state", "unknown")
        if row["category"] == "door" and state not in DOOR_STATES: raise ValueError("invalid added door state")
        result["instances"].append({"instance_id": candidate_id,
            "category": row["category"], **CircularInterval.from_record(row["interval"]).as_dict(),
            **({"door_state": state, "door_state_source": "reviewer_explicit_review" if "door_state" in row else "not_reviewed",
                **({"door_state_review": {"state": state, "reviewer": review["reviewer"], "reviewed_at": review["reviewed_at"]}} if "door_state" in row else {})}
               if row["category"] == "door" else {}),
            "review_status": row["status"], "visibility": row["visibility"],
            "source": {"layout": "manual_review"}, "review_note": str(row.get("note", "")),
            "occlusion": row.get("occlusion", "unknown"), "vertical_endpoints": row.get("vertical_endpoints")})
    result["review_status"] = "reviewed"
    # Invalid source geometry cannot be assumed exhaustively resolved unless
    # the reviewer explicitly acknowledges those exact issues.
    if review["exhaustive"] and set(review.get("resolved_source_issues", [])) != set(label["source_issues"]):
        raise ValueError("exhaustive review must explicitly resolve every source issue")
    result["annotation_complete"] = "confirmed" if review["exhaustive"] else "unknown"
    if isinstance(label.get("review"), dict):
        result.setdefault("review_history", []).append(copy.deepcopy(label["review"]))
    result["review"] = {"reviewer": review["reviewer"], "reviewed_at": review["reviewed_at"],
                        "note": str(review.get("note", ""))}
    return result


def record_reviewed_open_assumption(labels, reviewer, statement, recorded_at):
    """Record an explicit user-wide statement only for previously reviewed visible doors."""
    if not all(isinstance(x, str) and x.strip() for x in (reviewer, statement, recorded_at)):
        raise ValueError("reviewer, statement and recording time are required")
    result, changes = copy.deepcopy(labels), []
    for label in result:
        if label.get("review_status") != "reviewed": continue
        for item in label.get("instances", []):
            if not (item.get("category") == "door" and item.get("review_status") == "confirmed" and
                    item.get("visibility") == "visible" and item.get("door_state", "unknown") == "unknown"):
                continue
            prior = {k: copy.deepcopy(item[k]) for k in ("door_state", "door_state_source", "door_state_review") if k in item}
            if prior: item.setdefault("door_state_history", []).append(prior)
            item.update(door_state="open", door_state_source="reviewer_batch_statement",
                door_state_review={"state":"open", "reviewer":reviewer, "reviewed_at":recorded_at,
                    "evidence":"reviewer batch statement, not a new instance-by-instance audit", "statement":statement})
            changes.append({"pano_id":label["pano_id"], "instance_id":item["instance_id"],
                            "old_state":"unknown", "new_state":"open", "basis":"reviewer_batch_statement"})
    return result, changes


def house_protocol(partition, known_exposed_test_houses=(), exposure_audit_complete=False, seed=123):
    sets = {name: set(map(str, partition[name])) for name in ("train", "val", "test")}
    if any(a & b for i, a in enumerate(sets.values()) for b in list(sets.values())[i+1:]):
        raise ValueError("official house splits overlap")
    val = sorted(sets["val"], key=lambda h: (stable_order(seed, h), h))
    midpoint = len(val) // 2
    excluded = sets["test"] & set(map(str, known_exposed_test_houses))
    return {"schema_version": "opening-benchmark.house-protocol.v1", "seed": seed,
            "fit": sorted(sets["train"]), "selection": sorted(val[:midpoint]),
            "calibration": sorted(val[midpoint:]), "test_candidate": sorted(sets["test"] - excluded),
            "test_excluded_known_exposed": sorted(excluded),
            "test_freshness_status": "audit_complete" if exposure_audit_complete else "unknown",
            "note": "SALVe MHNet training-house exposure remains unknown"}


def select_development(records, count=32, min_houses=8, max_per_house=4, seed=123):
    """Deterministic, label-proxy-stratified development sample; not a test set."""
    if count < 1 or min_houses < 1 or max_per_house < 1:
        raise ValueError("sample limits must be positive")
    unique = {r["pano_id"]: r for r in records}
    if len(unique) != len(records):
        raise ValueError("duplicate panorama identity")
    ordered = sorted(records, key=lambda r: (stable_order(seed, r["pano_id"]), r["pano_id"]))
    def targets(r):
        return [i for i in r["instances"] if i["category"] in ("door", "opening")]
    bins = [lambda r: any(i["category"] == "door" for i in targets(r)),
            lambda r: any(i["category"] == "opening" for i in targets(r)),
            lambda r: any(CircularInterval.from_record(i).wraps for i in targets(r)),
            lambda r: any(CircularInterval.from_record(i).width < 0.03 for i in targets(r)),
            lambda r: not targets(r) and not r["source_issues"]]
    selected, counts, seen = [], Counter(), set()
    # First pass favors one image per house. Proxies do not certify visibility.
    for predicate in bins:
        for row in ordered:
            if predicate(row) and row["pano_id"] not in seen and not counts[row["house_id"]] and len(selected) < count:
                selected.append(row); seen.add(row["pano_id"]); counts[row["house_id"]] += 1
                break
    # Reach the requested house diversity first, then favor already chosen
    # houses so the development sample can also exercise within-floor pairs.
    for row in ordered:
        if len(counts) >= min_houses or len(selected) >= count:
            break
        if row["pano_id"] not in seen and not counts[row["house_id"]]:
            selected.append(row); seen.add(row["pano_id"]); counts[row["house_id"]] += 1
    for existing_houses_only in (True, False):
        for row in ordered:
            house = row["house_id"]
            if len(selected) >= count:
                break
            if row["pano_id"] in seen or counts[house] >= max_per_house or (existing_houses_only and not counts[house]):
                continue
            selected.append(row); seen.add(row["pano_id"]); counts[house] += 1
    if len(selected) != count or len(counts) < min_houses:
        raise ValueError("insufficient eligible development images or houses")
    return selected
