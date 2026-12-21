import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from portallayout.geometry.relation_local import local5


def box():
    return dict(status="ok", single=False, height_m=2.5, xy=[[0, 0], [2, 0], [2, 2], [0, 2]])


def view(y, prob=0.0):
    return dict(center=[1.0, y], rays=[[1.0, 0.0]], near=[0.9], far=[1.2], prob=[prob])


@pytest.mark.parametrize("prob,sign", [(0.0, -1), (1.0, 1)])
def test_separate_modes_and_fixed_lines(prob, sign):
    base = box()
    views = [view(0.5, prob), view(1.5, prob)]
    result = local5({"room": base}, {"room": views})["room"]
    xy = np.asarray(result["xy"])
    assert result["local5"]["steps"] == 5 and result["local5"]["hits"] == 2
    assert (xy[1, 0] - 2.0) * sign > 0.01
    assert xy[1, 0] == xy[2, 0] and np.array_equal(xy[[0, 3]], np.array(base["xy"])[[0, 3]])
    assert 0.9 < xy[1, 0] - 1 < 1.2
    assert result["height_m"] == base["height_m"] and base == box()


def test_camera_retained_and_invalid_evidence():
    views = [view(0.8), view(1.2), dict(view(1.5), center=[1.999999, 1.5], near=[np.nan], prob=[0.0])]
    out = local5({"r": box()}, {"r": views})["r"]
    assert out["local5"]["rejected"] and Polygon(out["xy"]).covers(Point(views[2]["center"]))
    views = [dict(view(0.8), near=[np.nan], far=[np.nan])] * 2
    out = local5({"r": box()}, {"r": views})["r"]
    assert out["local5"]["state"] == "no_visible_rays" and out["xy"] == box()["xy"]


def test_clockwise_rotation_and_single_preserved():
    views = [view(0.8), view(1.2)]
    poly = np.array(box()["xy"])
    rotation = np.array([[0.8, -0.6], [0.6, 0.8]])
    shift = np.array([3.0, -10.0])
    inputs = {
        1: dict(box(), xy=poly[::-1] @ rotation + shift),
        2: dict(box(), single=True),
        3: {"status": "failed"},
    }
    moved = [dict(v, center=v["center"] @ rotation + shift, rays=v["rays"] @ rotation) for v in views]
    expected = np.array(local5({1: box()}, {1: views})[1]["xy"])
    result = local5(inputs, {1: moved, 2: views})
    np.testing.assert_allclose(result[1]["xy"], expected[::-1] @ rotation + shift, atol=1.0e-8)
    assert result[2] == inputs[2] and result[3] == inputs[3]


def test_degenerate_and_missing_keep_ring():
    r = box()
    r["xy"].insert(1, [1.0, 0.0])
    out = local5({"a": r, "b": box()}, {"a": [view(0.8), view(1.0)]})
    assert out["a"]["local5"]["state"] == "invalid_input" and out["a"]["xy"] == r["xy"]
    assert out["b"]["local5"]["state"] == "insufficient_views"
