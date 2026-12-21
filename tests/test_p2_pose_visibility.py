import numpy as np
import pytest
from shapely.geometry import Polygon

from portallayout.evaluation.p2_oracle import Walls, attach_aperture, portal_visibility
from portallayout.evaluation.p2_pose_visibility import PortalRays, depenetrate
from tools.p2_pose_fix_comparison import corrected_pose, distance_bin


def geometry(source_y=-2, hole=None, source_hole=None, normal=(0, -1), outside=True):
    aperture_a = [(-.5, -2), (.5, -2)]
    aperture_b = [(-.5, source_y), (.5, source_y)]
    a = Walls.from_polygon(Polygon([(-2, -2), (2, -2), (2, 2), (-2, 2)], [hole] if hole else []))
    b = Walls.from_polygon(Polygon([(-2, -5), (2, -5), (2, source_y), (-2, source_y)],
                                   [source_hole] if source_hole else []))
    return PortalRays(np.array([0., -4.]), a, b, attach_aperture(aperture_a, a),
                      attach_aperture(aperture_b, b), np.array(normal), np.array([0, 1]), outside)


@pytest.mark.parametrize('overlap,expected', [(0., True), (.10, True), (.35, False)])
def test_tolerant_aperture_order(overlap, expected):
    rays = geometry(source_y=-2 + overlap)
    points = np.array([[0., 2.]])
    edge = np.array([2])
    vis, blocked = rays.mid(points, edge, .30)
    assert vis.tolist() == [expected]
    assert blocked.tolist() == [False]
    strict, _ = portal_visibility(points, edge, rays.source, rays.target_walls, rays.source_walls,
                                  rays.target_portal, rays.source_portal)
    assert strict.tolist() == [overlap == 0]


@pytest.mark.parametrize('use_target', [True, False])
def test_mid_keeps_unrelated_occlusion(use_target):
    hole = [(-.12, .3), (.12, .3), (.12, .7), (-.12, .7)] if use_target else [
        (-.04, -3.5), (.04, -3.5), (.04, -3.1), (-.04, -3.1)]
    rays = geometry(source_y=-1.9, hole=hole if use_target else None,
                    source_hole=hole if not use_target else None)
    vis, blocked = rays.mid(np.array([[0., 2.], [1., 2.]]), np.array([2, 2]), .30)
    assert vis.tolist() == [False, True]
    assert blocked.tolist() == [True, False]


@pytest.mark.parametrize('opts', [{'outside': False}, {'normal': (0, 1)}])
def test_mid_rejects_wrong_side_or_normal(opts):
    rays = geometry(**opts)
    vis, _ = rays.mid(np.array([[0., 2.]]), np.array([2]), .30)
    assert not vis.any()


def predicted_input():
    def portal(endpoints, normal):
        return dict(geometry_valid=True, gt_available_to_geometry=False,
                    endpoints_local=endpoints, wall_normal=normal)
    return dict(relative_pose={'coordinate_system': 'ZInD panorama-A local xy',
                               'T_B_to_A': [[1., 0, 0], [0, 1., -4.], [0, 0, 1.]]},
                portal_geometry_A=portal([[-.5, -2], [.5, -2]], [0, 1]),
                portal_geometry_B=portal([[-.5, 2], [.5, 2]], [0, 1]))


@pytest.mark.parametrize('reverse', [False, True])
def test_normal_correction_only_moves_on_predicted_outward_normal(reverse):
    record = predicted_input()
    contour = [(-2, -2), (2, -2), (2, 2), (-2, 2)]
    t, audit = depenetrate(record, contour, reverse, .15)
    base = np.asarray(record['relative_pose']['T_B_to_A'])
    base = np.linalg.inv(base) if reverse else base
    assert np.array_equal(t[:2, :2], base[:2, :2])
    assert np.allclose(t[:2, 2] - base[:2, 2], np.array(audit['normal']) * .15 / 1.6)
    assert audit['normal'] == ([0, 1] if reverse else [0, -1])
    assert audit['status'] == 'corrected'
    assert audit['separation_nominal_m'] == 0


def test_missing_prediction_keeps_original_pose():
    base = np.asarray(predicted_input()['relative_pose']['T_B_to_A'])
    result, audit = corrected_pose(None, None, None, base, .15)
    assert np.array_equal(result, base)
    assert audit['status'] == 'missing_prediction_record'
    record = predicted_input()
    record['portal_geometry_A']['geometry_valid'] = False
    result, audit = depenetrate(record, [(-2, -2), (2, -2), (2, 2), (-2, 2)], False, .15)
    assert np.array_equal(result, base)
    assert audit['status'] == 'missing_predicted_portal'


def test_correction_does_not_read_evaluation_geometry():
    from types import SimpleNamespace
    record = predicted_input()
    contour = [(-2, -2), (2, -2), (2, 2), (-2, 2)]
    a = SimpleNamespace(key=('a',), camera_m=1.6, shape='evaluation wall set 1')
    b = SimpleNamespace(key=('b',), camera_m=1.6, shape='evaluation wall set 2')
    prediction = record, {'A': contour, 'B': contour}, a.key
    base = np.asarray(record['relative_pose']['T_B_to_A'])
    first, _ = corrected_pose(prediction, a, b, base, .15)
    a.shape, b.shape = None, object()
    other, _ = corrected_pose(prediction, a, b, base, .15)
    assert np.array_equal(first, other)


def test_failure_bins_cover_signed_separation():
    assert [distance_bin(x) for x in (-.31, -.30, -.05, .05, .051)] == [
        'heavy_penetration', 'light_penetration', 'touching', 'touching', 'positive_separation']
