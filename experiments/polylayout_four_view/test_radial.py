import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from experiments.polylayout_four_view.radial import _segment_hits, estimate


def observe(xy, center, full=None, axis=0.):
    t = np.linspace(0, 2*np.pi, 96, endpoint=False) + .013
    rays = np.column_stack([np.cos(t), np.sin(t)])
    center, xy = np.array(center), np.array(xy)
    def cast(outline):
        edges = zip(outline, np.roll(outline, -1, axis=0))
        return np.min([_segment_hits(center, rays, np.array([p, q])) for p, q in edges], axis=0)
    near = cast(xy)
    far = near if full is None else cast(full)
    rot = np.array([[np.cos(axis), -np.sin(axis)], [np.sin(axis), np.cos(axis)]])
    return dict(center=(center @ rot.T).tolist(), rays=(rays @ rot.T).tolist(),
                enclosed=near.tolist(), extended=far.tolist(), ceiling_m=2.6,
                opening_mask=(far > near+.2).tolist())


def overlap(a, b):
    return a.intersection(b).area / a.union(b).area


def test_multiview_concave_layout_in_rotated_coordinates():
    ring = np.array([[-2,-2], [3,-2], [3,0], [0,0], [0,2], [-2,2]])
    angle = .38
    observations = [observe(ring, c, axis=angle) for c in ((-1,-1), (-1,1), (1,-1), (2,-1))]
    result = estimate(observations)
    assert result["status"] == "ok", result
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    assert overlap(Polygon(result["polygon"]), Polygon(ring @ rot.T)) > .94
    assert result["height_m"] == 2.6


def test_finite_soft_split_and_see_through_rays():
    left = [[-3,-2], [0,-2], [0,2], [-3,2]]
    right = [[0,-1], [3,-1], [3,1], [0,1]]
    whole = np.asarray(Polygon(left).union(Polygon(right)).exterior.coords[:-1])
    observations = [observe(r, c, whole) for r, c in [
        (left, (-2,-.5)), (left, (-1,.4)), (right, (1,-.3)), (right, (2,.3))]]
    result = estimate(observations, [[0,1], [2,3]], [[0,-1], [0,1]], shared_axis=True)
    assert result["status"] == "ok", result
    assert result["diagnostics"]["through_rays"] > 10
    assert result["diagnostics"]["shared_axis"]
    prediction = unary_union([Polygon(p) for p in result["polygons"]])
    assert overlap(prediction, Polygon(whole)) > .97
    # Rays outside the finite opening cannot see through its infinite extension.
    limited = estimate(observations, [[0,1], [2,3]], [[0,-.12], [0,.12]], shared_axis=True)
    assert limited["diagnostics"]["through_rays"] < result["diagnostics"]["through_rays"]
    direct = estimate(observations)
    assert direct["diagnostics"]["confirmed_whole_far_rays"] > 10
    assert overlap(Polygon(direct["polygon"]), Polygon(whole)) > .94


def test_distinct_local_axes_do_not_share_rotation():
    ring = [[-2,-1], [2,-1], [2,1], [-2,1]]
    inputs = [observe(ring, [x,0], axis=t) for t in (0., .45) for x in (-.5, .5)]
    result = estimate(inputs, [[0,1],[2,3]], shared_axis=True)
    assert result["diagnostics"]["shared_axis_requested"]
    assert not result["diagnostics"]["shared_axis"]
    assert result["diagnostics"]["axis_disagreement_deg"] > 15.


def test_region_requires_translation_and_non_degenerate_opening():
    ring = [[-1,-1], [1,-1], [1,1], [-1,1]]
    v = observe(ring, [0,0])
    assert estimate([v,v])["status"] == "radial_failed"
    q = observe(ring, [.2,0])
    assert estimate([v,q,v,q], [[0,1], [2,3]], [[0,0],[0,0]])["status"] == "radial_failed"
