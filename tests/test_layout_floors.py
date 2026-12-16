"""A tiny release exercises both the RGB reader and the matched-budget controls."""
import json
from pathlib import Path

import pytest
from PIL import Image

from portallayout.datasets.layout_audit import verify
from portallayout.datasets.layout_floors import LayoutFloors, build, select
from portallayout.datasets.zind_floor_builder import build_dataset, write_json
from portallayout.visualization.layout_catalog import export_catalog


@pytest.fixture
def release(tmp_path):
    raw, cache, out = (tmp_path / x for x in ("raw", "cache", "out"))
    split = tmp_path / "partition.json"
    write_json(split, {"train": ["0001"], "val": ["0002"], "test": ["0003"]})
    for h in (1, 2, 3):
        house = raw / ("%04d" % h)
        (house / "panos").mkdir(parents=True)
        rooms = {}
        for i in range(6):
            room, station = divmod(i, 2)
            offset = 0.25 * station
            vertices = [[x - offset, y] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            layout = dict(vertices=vertices, doors=[], openings=[], windows=[])
            path = "panos/partial_room_%d_pano_3.jpg" % i
            Image.new("RGB", (32, 16), (40 * h, 30 * i, 0)).save(house / path)
            v = dict(image_path=path, camera_height=1.0, ceiling_height=2.5, is_primary=True,
                     is_inside=h != 2 or room != 2, layout_complete=layout, layout_raw=layout,
                     layout_visible=layout, floor_plan_transformation=dict(
                         scale=1.0, translation=[3 * room + offset, 0], rotation=0))
            rooms.setdefault("complete_room_%d" % room, {})["partial_room_%d" % i] = {"pano_3": v}
        write_json(house / "zind_data.json", dict(merger=dict(floor_01=rooms),
                   scale_meters_per_coordinate=dict(floor_01=None if h == 1 else 2.0)))
    cfg = json.loads((Path(__file__).parents[1] / "configs/zind_floorset_v1.json").read_text())
    build_dataset(raw, split, cache, cfg, splits=["train", "val", "test"], workers=1)
    build(out, raw, split, cache, cache)
    return out


def test_main_keeps_all_and_separates_gt(release):
    rgb = LayoutFloors(release, "train")
    assert len(rgb) == 1 and len(rgb[0]["observations"]) == 6
    assert all(word not in json.dumps(rgb[0]) for word in ("room", "center", "vertices", "primary"))
    assert next(rgb.images(0, (16, 8))).shape == (8, 16, 3)
    assert not len(LayoutFloors(release, "train", "known_all"))
    assert rgb.supervision(0)["meters_per_unit"] is None
    assert verify(release)["unique_rgb_hashes"] == 18
    assert export_catalog(release).is_file()
    link = release / rgb[0]["observations"][0]["rgb"]["relative_path"]
    link.unlink()
    with pytest.raises(ValueError, match="link"):
        verify(release)


def test_partial_keeps_zero_view_gt_and_strict_pairs_use_same_images(release):
    partial = LayoutFloors(release, "val", "two_partial")
    assert len(partial[0]["observations"]) == 4 and len(partial.supervision(0)["layout_complete"]) == 3
    assert not len(LayoutFloors(release, "val", "two_per_room"))
    pair = LayoutFloors(release, "test", "two_per_room")
    full = LayoutFloors(release, "test", "paired_all")
    assert len(pair) == len(full) == 1
    assert len(pair[0]["observations"]) == 6
    assert all(v in full[0]["observations"] for v in pair[0]["observations"])
    assert all(v["camera_height_m"] == 2.0 for v in pair[0]["observations"])


def test_two_distinct_centers_and_numeric_order():
    def camera(i, x):
        return dict(pano="pano_" + str(i), observation_id=str(i), center=[x, 1])
    views = [camera(11, 2), camera(3, .00001), camera(2, 0), camera(5, 1)]
    counts, drawn = select({"a": views, "b": views[1:3]})
    assert counts == {"a": 3, "b": 1}
    assert drawn == {"a": ["2", "11"]}
    assert select({"a": views[::-1], "b": views[2:0:-1]}) == (counts, drawn)


def test_cli_publishes_readable_relative_links_and_checks_changes(release, monkeypatch):
    from tools.build_layout_floors import main

    base, out = release.parent, release.parent / "second"
    args = ["build_layout_floors", "--output", str(out), "--raw-root", str(base / "raw"),
            "--partition", str(base / "partition.json"), "--train-store", str(base / "cache"),
            "--eval-store", str(base / "cache")]
    monkeypatch.setattr("sys.argv", args)
    main()
    assert next(LayoutFloors(out, "test").images(0)).shape == (16, 32, 3)
    with pytest.raises(SystemExit):
        main()
    monkeypatch.setattr("sys.argv", args + ["--verify-only"])
    main()
    label = out / "labels/test/0003/floor_01.json"
    label.write_text(label.read_text() + "\n")
    with pytest.raises(ValueError, match="audit"):
        main()
