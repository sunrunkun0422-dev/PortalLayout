import math

import numpy as np
import pytest
from shapely.geometry import LineString, box
from shapely.ops import unary_union

from experiments.polylayout_four_view.frontend import world_rays
from experiments.polylayout_four_view.partition import propose
from portallayout.datasets.zind_pair_mining import interface_token_interval, zind_transform_matrix


SEGMENT = [[0., -.55], [0., .55]]
CENTERS = [[-2., -.4], [-1.3, .4], [1.2, -.4], [2., .4]]


def observations(shape, centers=CENTERS, support=(0, 2), segment=SEGMENT):
    rows = []
    for i, center in enumerate(centers):
        xy = np.array(center)
        rays = world_rays(144, i * 20)
        depth = []
        for direction in rays:
            line = LineString([xy, xy + 40 * direction])
            hit = line.intersection(shape.boundary)
            points = [hit] if hit.geom_type == "Point" else list(hit.geoms)
            depth.append(min(math.dist(p.coords[0], xy) for p in points))
        openings = [{"endpoints": segment if i == 0 else segment[::-1],
                     "confidence": .9}] if i in support else []
        rows.append(dict(center=center, rays=rays, extended=depth, enclosed=depth, openings=openings))
    return rows


def connected_chambers():
    return unary_union([box(-3, -1, -.4, 1), box(-.4, -.55, .4, .55), box(.4, -1, 3, 1)])


@pytest.mark.parametrize("yaw", [0., 45., 90., -72.5])
def test_erp_world_round_trip_including_seam(yaw):
    matrix = zind_transform_matrix({"translation": [3, -8], "rotation": yaw, "scale": 2.5})
    rays = world_rays(256, yaw)
    assert np.allclose(np.linalg.norm(rays, axis=1), 1)
    for a, b in [(253, 1), (62, 90), (123, 133)]:
        world = np.array([3, -8]) + rays[[a, b]] * np.array([[3.5], [2.8]])
        local = (world - matrix[:2, 2]) @ np.linalg.inv(matrix[:2, :2]).T
        assert interface_token_interval(local, 256) == (a, b)


def test_two_independent_views_with_reversed_endpoints_make_finite_cut():
    prediction = propose(observations(connected_chambers()))
    assert prediction["reason"] == "candidate"
    assert prediction["groups"] == [[0, 1], [2, 3]]
    assert np.allclose(prediction["segment"], SEGMENT)
    assert prediction["features"]["min_baseline_m"] > .25
    assert np.isfinite(list(prediction["features"].values())).all()


def test_wide_connected_room_remains_whole():
    prediction = propose(observations(box(-3, -1.8, 3, 1.8)))
    assert prediction["features"]["matched_proposals"] == 1
    assert prediction["groups"] is None


def test_alternative_passage_remains_connected_around_finite_segment():
    loop = unary_union([connected_chambers(), box(-2.6, .9, -2.2, 2.1),
                        box(2.2, .9, 2.6, 2.1), box(-2.6, 1.7, 2.6, 2.1)])
    positions = [[-2., -.4], [-2.4, 1.9], [1.2, -.4], [2.4, 1.9]]
    prediction = propose(observations(loop, centers=positions))
    assert prediction["groups"] is None


def test_unsupported_same_side_and_duplicate_center():
    room = connected_chambers()
    assert propose(observations(room, support=(0,)))["reason"] == "no_multiview_opening"
    assert propose(observations(room, support=(0, 1)))["groups"] is None
    rows = observations(room)
    rows[2]["center"] = rows[0]["center"]
    assert propose(rows)["reason"] == "duplicate_station"


def test_uneven_three_and_one_returns_whole():
    centers = [[-2., -.4], [-2.1, .4], [-1.1, .6], [1.2, .4]]
    assert propose(observations(connected_chambers(), centers, (0, 3)))["groups"] is None


def test_input_permutation_relabels_groups_only():
    rows = observations(connected_chambers())
    ordering = [2, 0, 3, 1]
    pred = propose([rows[i] for i in ordering])
    assert {tuple(sorted(ordering[i] for i in group)) for group in pred["groups"]} == {(0, 1), (2, 3)}


def internal_wall_observations(bypass=False, supported_by=(0, 1, 2, 3), opening_views=(0, 2)):
    rows = observations(box(-3, -1.8, 3, 1.8), support=opening_views)
    for i, row in enumerate(rows):
        if i not in supported_by:
            continue
        c = np.asarray(row["center"])
        direction = np.asarray(row["rays"])
        outer = np.asarray(row["extended"])
        distance = np.divide(-c[0], direction[:, 0], out=np.zeros(len(outer)), where=abs(direction[:, 0])>1e-8)
        y = c[1] + distance*direction[:, 1]
        on_wall = (distance > 0) & (distance < outer) & (abs(y) <= 1.8)
        extra_door = (y > .95) & (y < 1.50) if bypass else np.zeros_like(on_wall)
        near = np.where(on_wall & ~extra_door, distance, outer)
        far = np.where(on_wall & (abs(y) > .55) & ~extra_door, distance, outer)
        row.update(enclosed=near, extended=far)
    return rows


def test_supporting_finite_wall_recovers_internal_interface():
    rows = internal_wall_observations()
    assert propose(rows, route="conservative")["groups"] is None
    pred = propose(rows)
    assert pred["groups"] == [[0,1], [2,3]]
    assert pred["features"]["observed_wall_route"] == 1.
    assert pred["features"]["flank_total_m"] >= 1.5
    assert pred["features"]["shared_wall_margin"] > 0


def test_geometric_through_return_can_corroborate_from_other_side():
    rows = internal_wall_observations(opening_views=(0,1))
    assert propose(rows)["groups"] == [[0,1], [2,3]]
    for row in rows[2:]:
        row["extended"] = row["enclosed"]
    assert propose(rows)["groups"] is None


def test_repeated_flanks_must_not_close_another_observed_passage():
    assert propose(internal_wall_observations(bypass=True))["groups"] is None


def test_a_single_station_cannot_supply_solid_wall_extensions():
    assert propose(internal_wall_observations(supported_by=(0,)))["groups"] is None
