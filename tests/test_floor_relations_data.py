"""Synthetic floors only. No benchmark labels, model weights or GPU required."""

import json

import numpy as np
import pytest
import torch

from portallayout.datasets.floor_relations import DIMS, build_graph
from portallayout.datasets.floor_relation_labels import labels


def box(lo, hi, top=2.0, bottom=0.0, single=False):
    return dict(status="ok", single=single, xy=[[lo, bottom], [hi, bottom], [hi, top], [lo, top]])


def observed(uid, x):
    a = np.arange(256) * 2 * np.pi / 256
    prob = np.zeros(256)
    prob[np.arange(-8, 9) % 256] = 0.9
    rays = np.column_stack((np.cos(a), np.sin(a))) * (1 if x < 2 else -1)
    return dict(
        observation_id=uid,
        center=[x, 1.0],
        rays=rays,
        prob=prob,
        near=np.ones(256),
        far=np.ones(256) * 2,
        visual=np.ones((256, 32)),
    )


def example():
    rooms = {"A": box(0, 2), "B": box(2.2, 4.2)}
    views = {"A": [observed("a", 1.0)], "B": [observed("b", 3.2)]}
    return rooms, views


def test_straight_subdivision_does_not_create_two_parallel_unknowns():
    from portallayout.geometry.floor_relations import refine
    from portallayout.models.floor_relations import FloorRelations

    rooms, views = example()
    rooms["A"]["xy"].insert(1, [1.0, 0.0])
    graph = build_graph(rooms, views)
    assert len(graph["xy"]) == 8
    assert torch.isfinite(refine(graph, FloorRelations()(graph))["xy"]).all()
    rooms["A"]["single"] = True
    assert len(build_graph(rooms, views, include_singles=True)["xy"]) == 9


def test_empty_shapes_and_inclusion():
    rooms = {
        "A": box(0, 1, single=True),
        "B": dict(status="no_view"),
        "C": dict(status="ok", xy=[[0, 0], [1, 1], [1, 0], [0, 1]]),
    }
    g = build_graph(rooms, {})
    assert g["keys"] == []
    for k, width in DIMS.items():
        assert g[k].shape == (0, width) and g[k].dtype == torch.float32
    assert g["rays"].shape == (0, 2, 2)
    assert all(not len(v) for v in labels(g, {}).values())
    g = build_graph(rooms, {}, include_singles=True)
    assert g["keys"] == ["A"] and g["single"].tolist() == [True]
    assert torch.equal(g["next"][g["prev"]], torch.arange(4))
    assert (labels(g, {})["reliability"] == -1).all()


def test_circular_seam_grouping_and_ground_truth_gap():
    r, v = example()
    v["A"].append(observed("c", 1.0))
    r["B"]["xy"].reverse()
    g = build_graph(r, v)
    assert len(g["wall_pairs"]) == len(g["portal_pairs"]) == 1
    assert len(g["portals"]) == 2
    assert len(g["portal_meta"][0]["members"]) == 2
    assert g["portal_meta"][0]["start"] == 248 and g["portal_meta"][0]["end"] == 8
    assert g["wall_pair_features"][0, :2].tolist() == pytest.approx([0.2, 2])
    assert g["portal_pair_features"][0, :3].tolist() == pytest.approx([0.2, 0.0, 0.0])
    assert all(torch.isfinite(g[k]).all() and g[k].shape[1] == n for k, n in DIMS.items())
    y = labels(g, r)
    assert y["thickness"].tolist() == pytest.approx([0.2])
    assert y["wall_prob"].tolist() == [1.0]
    assert y["portal_prob"].tolist() == [-1.0]
    assert y["conflict"].tolist() == [0.0] and y["share"].tolist() == [-1.0]
    assert y["reliability"].max() < 1e-6
    assert labels(g, {"A": r["A"]})["wall_prob"].item() == -1
    assert labels(g, dict(r, C=box(2.05, 2.15)))["wall_prob"].item() == 0


def test_long_wall_partial_matches_and_obstruction():
    rooms = dict(A=box(0, 2, top=4), B=box(2.25, 4, top=1), C=box(2.25, 4, bottom=3, top=4))
    g = build_graph(rooms, {})
    assert g["wall_pairs"].tolist() == [[1, 7], [1, 11]]
    assert labels(g, rooms)["wall_prob"].tolist() == [1.0, 1.0]
    rooms["D"] = box(2.05, 2.2, top=1)
    g = build_graph(rooms, {})
    assert [1, 7] not in g["wall_pairs"].tolist() and [1, 11] in g["wall_pairs"].tolist()


def test_shared_frame_invariance_and_repeated_id():
    rooms, views = example()
    g = build_graph(rooms, views)
    rot = np.array([[0.0, 1.0], [-1.0, 0.0]])
    for k in rooms:
        rooms[k]["xy"] = np.asarray(rooms[k]["xy"]) @ rot + [5, -16]
        v = views[k][0]
        v["center"] = v["center"] @ rot + [5, -16]
        v["rays"] = v["rays"] @ rot
    moved = build_graph(rooms, views)
    for k in DIMS:
        assert torch.allclose(g[k], moved[k], atol=1e-6)
    views["B"][0]["observation_id"] = "a"
    with pytest.raises(ValueError, match="Repeat observation"):
        build_graph(rooms, views)


def test_conflict_and_reference_tolerance():
    rooms, _ = example()
    g = build_graph(dict(rooms, A=box(0, 2.4)), {})
    assert g["wall_pair_features"][0, 0] == pytest.approx(-0.2)
    y = labels(g, rooms)
    assert y["conflict"].tolist() == [1.0] and y["share"].tolist() == [1.0]
    assert y["reliability"][1] == pytest.approx(0.4)
    assert labels(g, dict(rooms, A=box(0, 2.4)))["conflict"].item() == 0


def test_weak_links_unknown_ambiguous_and_explicit_negative(tmp_path):
    rooms, views = example()
    g = build_graph(rooms, views)
    gt = dict(room_adjacency=[], metric_scale=1.0)
    annotations = []
    for s in "ab":
        interface = dict(
            kind="door",
            interface_observation_id="i" + s,
            projection=dict(start_u=248 / 256, length_u=17 / 256),
        )
        annotations.append(
            dict(
                observation_id=s,
                complete_room_uid=s.upper(),
                interfaces_by_layout=dict(layout_raw=[interface]),
                layout_validity=dict(layout_raw_interface_inventory=True),
            )
        )
    (tmp_path / "observations_gt.jsonl").write_text("\n".join(map(json.dumps, annotations)))
    (tmp_path / "floor_gt.json").write_text(json.dumps(gt))
    links = tmp_path / "portal_links.jsonl"
    link = dict(
        observations=["b", "a"],
        source_interface_a="ib",
        source_interface_b="ia",
        physical_interface_uid="p",
        type="door",
        ambiguous=False,
        side_relation="opposite_side",
    )
    links.write_text(json.dumps(link))
    assert labels(g, rooms, tmp_path)["portal_prob"].item() == 1.0
    for update in (
        dict(ambiguous=True),
        dict(side_relation="unknown"),
        dict(side_relation="same_side"),
    ):
        links.write_text(json.dumps(dict(link, **update)))
        assert labels(g, rooms, tmp_path)["portal_prob"].item() == -1.0
    links.write_text("")
    assert labels(g, rooms, tmp_path)["portal_prob"].item() == -1.0
    gt["room_adjacency"].append(
        dict(room_uids=["A", "B"], label="negative", negative_certificate={"clearance_m": 2.0})
    )
    (tmp_path / "floor_gt.json").write_text(json.dumps(gt))
    assert labels(g, rooms, tmp_path)["portal_prob"].item() == 0.0


def test_visual_augmentation_empty_and_repeatable():
    from portallayout.datasets.relation_visual import augment

    empty = augment(build_graph({}, {}), {})
    assert empty["wall_visual"].shape == (0, 34) and empty["room_visual"].shape == (0, 32)
    rooms, views = example()
    views["A"][0]["visual"][0] = 3.0
    g = build_graph(rooms, views)
    a, b = augment(g, views), augment(g, views)
    assert "wall_visual" not in g and "room_visual" not in g
    assert torch.equal(a["wall_visual"], b["wall_visual"])
    assert a["wall_visual"].shape == (8, 34)
    assert a["room_visual"][0, 0].item() == pytest.approx(1.0 + 2.0 / 256)
    assert a["wall_visual"][1, 33].item() == pytest.approx(2.0)
    views["A"].append(views["A"][0])
    with pytest.raises(ValueError, match="Repeated"):
        augment(g, views)
