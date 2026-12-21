import pytest

from portallayout.evaluation.multiview_floors import floor_scores


def box(x):
    return {"xy": [[x, 0], [x+1, 0], [x+1, 1], [x, 1]]}


def test_shared_single_view_is_excluded_from_prediction_only():
    rooms = {"multi": [0, 1], "single": [2], "empty": []}
    truth = {"multi": box(0), "single": box(1), "empty": box(2)}
    pred = {"multi": box(0), "single": box(1)}
    scores = floor_scores(rooms, {"A": {0: pred}, "B": {1: {"multi": box(0)}}}, truth)
    assert scores == pytest.approx({"A": 1/3, "B": 1/3})
    assert "single" in pred


def test_unobserved_floor_has_no_score():
    rooms = {"a": [0]}
    assert floor_scores(rooms, {"A": {0: {"a": box(0)}}}, {"a": box(0)}) == {"A": None}


def test_missing_multiview_prediction_fails_the_frozen_replay():
    with pytest.raises(ValueError, match="room IDs"):
        floor_scores({"a": [0, 1]}, {"A": {0: {}}}, {"a": box(0)})
