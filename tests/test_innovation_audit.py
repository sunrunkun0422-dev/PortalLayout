import pytest
from shapely.geometry import box

from portallayout.evaluation import innovation_audit as audit


def test_pairing_requires_three_seeds_and_weights_rooms_equally():
    rooms = ["a/1", "a/2", "b/1", "c/1"]
    left = {(u, s): .5 for u in rooms for s in audit.SEEDS}
    right = dict(left)
    del right["c/1", 123]
    right["b/1", 123] = .8
    result = audit.compare(left, right, rooms)
    assert (result["paired"], result["homes"], result["missing"]) == (3, 2, 1)
    assert result["delta_pp"] == pytest.approx(10 / 3)
    assert result["ci95_pp"] == pytest.approx([0, 10])
    assert (result["improved"], result["tied"]) == (1, 2)
    assert audit.compare(left, right, ["c/1"])["delta_pp"] is None


def test_duplicate_prediction_fails_even_if_pair_set_is_complete():
    row = dict(uid="a", seed=123)
    with pytest.raises(ValueError, match="duplicate"):
        audit.keyed([row, row], {("a", 123)})


def test_budget_agreement_and_unused_local_calls():
    arms = {k: {"calls": v} for k, v in dict(
        whole=8, gate=9, unified_no_fill=9, matched=10, unified=10,
        matched4=12, unified4=12).items()}
    assert audit.check_calls("unified", arms) == 8
    arms["unified"]["calls"] = 9
    with pytest.raises(ValueError, match="budget"):
        audit.check_calls("unified", arms)
    arms["unified"]["calls"] = 10
    arms["gate"]["calls"] = 10
    with pytest.raises(ValueError, match="different budgets"):
        audit.check_calls("unified", arms)


def test_disconnected_return_keeps_excess_and_missing_area():
    pieces = box(0, 0, 1, 1).union(box(3, 0, 4, 1))
    scores = audit.scores(pieces, box(0, 0, 2, 1))
    assert scores == dict(iou=1/3, excess_m2=1, missed_m2=1, components=2)


def test_posthoc_whole_control_only_uses_available_call_counts():
    arms = {a: {"total_solves": 8} for a in ("whole", "pred_old", "pred_owned", "pred_hard")}
    assert audit.budget_control(arms) == "whole"
    for key in ("pred_old", "pred_owned", "pred_hard"):
        arms[key]["total_solves"] += 2
    assert audit.budget_control(arms) == "matched"
    arms["pred_owned"]["total_solves"] -= 1
    with pytest.raises(ValueError, match="exact-call"):
        audit.budget_control(arms)
