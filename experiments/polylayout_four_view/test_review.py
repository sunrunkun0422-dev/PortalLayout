import csv
import json

import numpy as np
import pytest
from PIL import Image

from experiments.polylayout_four_view import frontend, review


def test_seam_projection_is_continuous_at_rotated_pose():
    rays = frontend.world_rays(256, -137.)
    center = np.array([2., -4.])
    segment = np.array([center + 3.5*rays[248], center + 1.3*rays[7]])
    interval = review.project(segment, center, rays)
    assert interval.wraps and np.allclose([interval.start, interval.end], [248.5/256, 7.5/256])
    assert review.project(segment[::-1], center, rays) == interval
    assert review.project([center+rays[1], center-rays[1]], center, rays) is None


def _obs(rays, segment, index, located=False):
    return dict(center=[0., 0.], rays=rays, raw_intervals=[[248, 7]],
                openings=[{"endpoints": segment[::-1], "confidence": .75}] if located else [])


def test_proxy_counts_raw_without_endpoint_and_missing_input():
    rays = frontend.world_rays(256, 92.)
    segment = [rays[248]*3, rays[7]*3]
    observations = [_obs(rays, segment, i, i in (0, 2)) for i in range(4)]
    del observations[1]["raw_intervals"]
    truth = dict(openings=[segment], cut_candidates=[dict(segment=segment, edge_id=0, two_per_side=True,
                                                          groups=[[0, 1], [2, 3]])])
    proposed = dict(groups=[[3, 2], [1, 0]], segment=segment[::-1])
    counts = review.diagnostics(observations, truth, proposed)
    assert counts["proxy_raw_evaluable"] == counts["proxy_raw_hit_iou50"] == 3
    assert counts["proxy_view_projections"] == counts["rgb_visibility_unknown"] == 4
    assert counts["raw_views_missing"] == 1 and counts["proxy_located_hit_025m"] == 2
    assert counts["both_sides_raw_iou50"] == counts["both_sides_located_025m"] == 1
    assert counts["correct_proposed_segment_and_groups"] == counts["correct_proposed_groups"] == 1
    duplicate_truth = dict(openings=[segment, segment], cut_candidates=[])
    counts = review.diagnostics(observations[:1], duplicate_truth)
    assert counts["proxy_raw_hit_iou50"] == counts["proxy_located_hit_025m"] == 1


def test_blind_packet_reviews_raw_even_if_endpoint_failed(tmp_path, monkeypatch):
    path = tmp_path/"identifiable_room.jpg"
    Image.new("RGB", (80, 40)).save(path)
    rays = frontend.world_rays(256, 0.)
    segment = [rays[248]*3, rays[7]*3]
    views = [dict(id="s"+str(i), image_path=str(path)) for i in range(4)]
    case = dict(views=views, house="secret-house", uid="secret-room")
    control = dict(case, house="second-house", uid="second-room")
    selection = [("opening_proxy", case, np.asarray(segment).tolist(), [0, 2]),
                 ("ordinary_door_control", control, np.asarray(segment).tolist(), [0, 2])]
    monkeypatch.setattr(review, "_sample", lambda count, seed: selection)
    monkeypatch.setattr(review.observe, "observation_contract", lambda device: "test")
    monkeypatch.setattr(review.observe, "read_observation", lambda *args: {
        "observations": [_obs(rays, segment, i) for i in range(4)]})
    output = tmp_path/"review"
    result = review.generate(output, 1, 1, "cpu")
    assert result["all"]["decisions"]["unknown"] == 4
    assert result["all"]["reviewed_visible_recall"] is None
    table = output/"reviewer/answers.csv"
    with table.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 and len(list((output/"reviewer/images").glob("*.jpg"))) == 4
    gallery = (output/"reviewer/index.html").read_text()
    for secret in ("opening_proxy", "ordinary_door_control", case["uid"], "best_raw_iou", path.name):
        assert secret not in gallery and secret not in table.read_text()
    rows[0].update(visibility="opening_visible", see_beyond="yes")
    rows[1].update(visibility="uncertain")
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=review.FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    result = review.import_answers(output, table, "tester")
    assert result["all"]["raw_hits_iou50"] == result["all"]["confirmed_visible"] == 1
    assert result["all"]["reviewed_visible_recall"] == 1.
    assert result["all"]["decisions"]["unknown"] == 2
    entries = json.loads((output/"coordinator.json").read_text())["entries"]
    assert all(row["best_raw_iou"] > .5 for row in entries)
    with table.open("a") as stream:
        stream.write("unrelated,opening_visible,yes,\n")
    with pytest.raises(ValueError, match="foreign"):
        review.import_answers(output, table, "tester")
