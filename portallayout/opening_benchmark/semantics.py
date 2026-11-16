"""Explicit per-view door state and benchmark target semantics."""
from __future__ import annotations

DOOR_STATES = frozenset(("open", "closed", "partial", "unknown"))
DOOR_POLICIES = frozenset(("open_only", "all"))
HEAD_TARGET_SEMANTICS = "confirmed_open_door_plus_confirmed_opening; closed_door_negative; unknown_and_partial_ignored"
RAW_HEAD_TARGET_SEMANTICS = "raw_zind_door_opening_unreviewed"
DQ_TARGET_SEMANTICS = "confirmed_open_door; closed_door_negative; unknown_and_partial_ignored"
MATCHER_TARGET_SEMANTICS = "open_door_or_opening_correspondences; closed_and_unknown_structural_correspondences_ignored"


def door_state(instance):
    state = instance.get("door_state", "unknown")
    if state not in DOOR_STATES:
        raise ValueError("invalid door open/closed state")
    return state


def visible_confirmed(instance):
    return instance.get("review_status") == "confirmed" and instance.get("visibility") == "visible"


def target_instance(instance, door_policy="open_only"):
    if door_policy not in DOOR_POLICIES: raise ValueError("invalid door policy")
    if not visible_confirmed(instance): return False
    category = instance.get("category")
    return category == "opening" or (category == "door" and
        (door_policy == "all" or door_state(instance) == "open"))


def unknown_target(instance, door_policy="open_only"):
    if door_policy not in DOOR_POLICIES: raise ValueError("invalid door policy")
    if instance.get("review_status") == "rejected": return False
    category = instance.get("category")
    if category not in ("door", "opening", "unknown"): return not visible_confirmed(instance)
    if category == "unknown" or not visible_confirmed(instance): return True
    return category == "door" and door_policy == "open_only" and door_state(instance) in ("unknown", "partial")


def closed_door(instance):
    return instance.get("category") == "door" and visible_confirmed(instance) and door_state(instance) == "closed"
