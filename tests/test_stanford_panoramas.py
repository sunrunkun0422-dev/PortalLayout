import json

import numpy as np
import pytest

from portallayout.datasets.stanford_panoramas import camera, screen, stations


def row(room, uid, x):
    return dict(area="area_1", room=room, uid=uid, filename=uid + ".png",
                archive="area_1_no_xyz.tar", offset=0, length=1, sha256="dummy",
                size_wh=[4096, 2048], center=[x, 0., 0.], rt=np.eye(3, 4).tolist())


def test_published_selection_is_separate_from_name_and_inside():
    rows = [row("office_1", "a", 0.), row("office_1", "b", 1.), row("office_1", "c", 1.2),
            row("hallway_1", "d", 0.)]
    key = "area_1:office_1"
    box = {key: dict(R=np.eye(3), t=[0, 0, 0], s=[2, 2, 2])}
    stats, rooms, photos, inputs = screen(rows, box, {key: ["b.png", "a.png"]})
    assert stats[0]["single"] == 1 and stats[0]["two_plus"] == 1
    assert len(inputs["named_cap2", "area_1"]) == 3
    assert len(inputs["named_two", "area_1"]) == 2
    assert len(inputs["cuboid_named_all", "area_1"]) == 3
    assert len(inputs["cuboid_inside_all", "area_1"]) == 2
    assert [r["uid"] for r in inputs["official_two", "area_1"]] == ["b", "a"]
    assert len(inputs["all_rgb", "area_1"]) == 4
    assert all("room" not in r and "center_xyz_m" not in r for r in inputs["all_rgb", "area_1"])
    assert next(v for v in photos if v["uid"] == "d")["inside"] == ""
    with pytest.raises(ValueError, match="published pair"):
        screen(rows, box, {key: ["a.png", "c.png"]})


def test_independent_centers_and_pose_check():
    assert len(stations([row("x", "a", 0), row("x", "b", 0.00001)])) == 1
    rt = np.eye(3, 4)
    rt[:, 3] = [-1, 2, 3]
    src = dict(camera_rt_matrix=rt.tolist(), camera_location=[1, -2, -3], point_uuid="x")
    assert camera(json.dumps(src).encode(), "x")["center"] == [1, -2, -3]
    src["camera_location"] = [0, 0, 0]
    with pytest.raises(ValueError, match="position"):
        camera(json.dumps(src).encode(), "x")
