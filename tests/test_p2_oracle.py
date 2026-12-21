import numpy as np
import pytest
from shapely.geometry import Polygon

from portallayout.evaluation.p2_oracle import (
    Walls, attach_aperture, coverage, directions, first_hits, portal_visibility,
    score_variants, wall_intervals,
)
from portallayout.evaluation.p2_oracle_report import pose_comparison


def fixture():
    a = Polygon([(-2, -2), (2, -2), (2, 2), (-2, 2)])
    b = Polygon([(-2, -5), (2, -5), (2, -2), (-2, -2)])
    a_walls, b_walls = map(Walls.from_polygon, (a, b))
    aperture = [(-.5, -2), (.5, -2)]
    return a, a_walls, b_walls, np.array([0., -4.]), attach_aperture(aperture, a_walls), attach_aperture(aperture, b_walls)


def test_portal_exact_interval_and_circular_host():
    _, a, b, source, pa, pb = fixture()
    grid = directions(256)
    depth, edges = first_hits(np.zeros(2), grid, a)
    vis, blocked = portal_visibility(depth[:, None] * grid, edges, source, a, b, pa, pb)
    intervals = wall_intervals(a, source, b, pa, pb)
    region = {'host': {pa[0]}, 'vis': vis, 'intervals': intervals}
    masks, info = coverage([region, region], edges, a)
    assert masks['host'][[0, -1]].all()
    assert not (masks['host'] & masks['vis']).any()
    assert not blocked.any()
    assert info['host_m'] == pytest.approx(4)
    assert info['vis_m'] == pytest.approx(3)
    assert info['perimeter_m'] == pytest.approx(16)
    assert masks['vis'].any()


@pytest.mark.parametrize('hole_on_source', [True, False])
def test_internal_wall_blocks_path(hole_on_source):
    scene, a, b, source, pa, pb = fixture()
    if hole_on_source:
        b = Walls.from_polygon(Polygon(
            [(-2, -5), (2, -5), (2, -2), (-2, -2)],
            [[(-.1, -3.3), (.1, -3.3), (.1, -3), (-.1, -3)]]))
    else:
        a = Walls.from_polygon(Polygon(scene.exterior.coords,
                                        [[(-.1, .5), (.1, .5), (.1, .8), (-.1, .8)]]))
    points = np.array([[0., 2.], [1., 2.]])
    vis, blocked = portal_visibility(points, np.array([2, 2]), source, a, b, pa, pb)
    assert vis.tolist() == [False, True]
    assert blocked.tolist() == [True, False]


def test_aperture_order_for_thick_wall():
    a = Walls.from_polygon(Polygon([(-2, -1), (2, -1), (2, 2), (-2, 2)]))
    b = Walls.from_polygon(Polygon([(-2, -5), (2, -5), (2, -2), (-2, -2)]))
    pa = attach_aperture([(-.5, -1), (.5, -1)], a)
    pb = attach_aperture([(-.5, -2), (.5, -2)], b)
    vis, blocked = portal_visibility(np.array([[0., 2.]]), np.array([2]), np.array([0., -4.]), a, b, pa, pb)
    assert vis[0] and not blocked[0]


def test_wrong_aperture_and_missing_pose_are_not_imputed():
    _, a, b, source, pa, pb = fixture()
    wrong = attach_aperture([(.8, -2), (1.3, -2)], b)
    vis, _ = portal_visibility(np.array([[0., 2.]]), np.array([2]), source, a, b, pa, wrong)
    assert not vis[0]
    comparison = pose_comparison([{'sample_id': 'a', 'pose_mode': 'gt', 'status': 'ok',
                                   'house': '1', 'vis_column_pct': 10},
                                  {'sample_id': 'a', 'pose_mode': 'pred', 'status': 'missing_pose_record',
                                   'house': '1'}])
    assert comparison['common_geometry_n'] == 0
    assert comparison['metrics']['vis_column_pct']['drop']['mean'] is None


def test_empty_and_full_substitution():
    shape, walls, _, _, _, _ = fixture()
    grid = directions(32)
    depth, edge = first_hits(np.zeros(2), grid, walls)
    empty, full = np.zeros(len(depth), bool), np.ones(len(depth), bool)
    masks = {'host': empty, 'vis': empty, 'adj': full}
    score = score_variants(depth * .75, depth, grid, edge, walls, shape, shape,
                           masks, {'all': full, 'vis': empty})
    assert score['Oracle-PortalVis'] == {k: v for k, v in score['Baseline'].items()
                                        if k != 'single_room_raw_iou_pct'}
    assert score['Oracle-Host+AdjCorners']['all_radial_mean_cm'] == 0
    ref = Polygon(depth[:, None] * grid)
    assert score['Oracle-Host+AdjCorners']['iou_pct'] == pytest.approx(100 * ref.area / shape.area)


def test_metre_gt_pose_matches_floor_coordinates_with_different_local_scales(tmp_path):
    from tools.eval_p2_oracle_upper_bound import Room, gt_pose
    from portallayout.datasets.zind_pair_mining import transform_points

    shape, walls, _, _, _, _ = fixture()
    g_a = np.array([[0, -2, 1], [2, 0, 2], [0, 0, 1]], float)
    g_b = np.array([[3, 0, 5], [0, 3, 6], [0, 0, 1]], float)
    a = Room(('h', 'f', 'a'), 'a', tmp_path, g_a, 4., 4., shape, shape, walls)
    b = Room(('h', 'f', 'b'), 'b', tmp_path, g_b, 6., 6., shape, shape, walls)
    points = np.array([[0, 0], [1, -1]], float)
    mapped = transform_points(points, gt_pose(a, b))
    assert np.allclose(a.metric_to_floor(mapped), b.metric_to_floor(points))
    assert np.allclose(transform_points(mapped, gt_pose(b, a)), points)
