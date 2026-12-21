"""Synthetic supervision with multiple views, duplicate links and pre-graph misses."""

import csv
import json

import pytest
import torch

from portallayout.evaluation.relation_entry import counts, export


def sample(folder):
    def view(oid, x):
        return dict(observation_id=oid, center=[x, 0.0])

    case = dict(
        dataset="zind",
        rooms=dict(A=[view("a", 0), view("a2", 1)], B=[view("b", 3), view("b2", 4)], C=[view("c", 5)]),
    )

    def link(a, b, uid, **kw):
        r = dict(
            observations=[a, b],
            source_interface_a=a + "1",
            source_interface_b=b + "1",
            physical_interface_uid=uid,
            ambiguous=False,
            side_relation="opposite_side",
            type="door",
        )
        return dict(r, **kw)

    links = [
        link("a", "b", "d1"),
        link("b", "a", "d1"),
        link("a2", "b", "d1"),
        link("a", "a2", "same_room"),
        link("b", "c", "single"),
        link(
            "a",
            "b2",
            "ambiguous",
            ambiguous=True,
            source_interface_a="unused",
            source_interface_b="unused2",
        ),
        link("a", "b2", "same_side", side_relation="same_side"),
        link("a", "b2", "window", type="window"),
    ]
    (folder / "portal_links.jsonl").write_text("\n".join(map(json.dumps, links)))
    records = []
    for oid in ("a", "a2", "b", "b2", "c"):
        item = dict(
            kind="door",
            interface_observation_id=oid + "1",
            projection=dict(start_u=248 / 256, length_u=17 / 256),
        )
        records.append(
            dict(
                observation_id=oid,
                layout_validity=dict(layout_raw_interface_inventory=True),
                interfaces_by_layout=dict(layout_raw=[item]),
            )
        )
    (folder / "observations_gt.jsonl").write_text("\n".join(map(json.dumps, records)))

    def member(oid):
        return dict(observation_id=oid, start=248, end=8)

    g = dict(
        raw_intervals={"a": [], "a2": [(248, 8)], "b": [(248, 8)], "b2": []},
        portal_meta=[dict(members=[member("a"), member("a2")]), dict(members=[member("b")])],
        portal_pairs=torch.tensor([[1, 0]]),
    )
    return case, g, dict(portal_prob=torch.tensor([0.8]))


def test_proxy_and_side_dedup_and_cluster_member(tmp_path):
    case, g, p = sample(tmp_path)
    row = counts(g, p, case, tmp_path)
    assert row["proxy_total"] == row["proxy_door"] == 1 and row["links"] == 2
    assert row["side_total"] == row["side_available"] == 3
    assert row["side_detected"] == row["side_associated"] == 2
    assert row["bilateral"] == row["bilateral_unique"] == row["candidate"] == row["matched"] == 1
    p["portal_prob"] = [0.0]
    row = counts(g, p, case, tmp_path)
    assert row["matched"] == 0 and row["rejected_edges"] == 1 and row["candidate"] == 1
    row.update(dataset="zind", group="0001/floor_01", seed=123, arm="C7", draw=0)
    path = export([row], tmp_path)
    with path.open(encoding="utf-8-sig") as f:
        item = next(csv.DictReader(f))
    assert float(item["single_recall"]) == pytest.approx(2 / 3)
    assert item["conditional_match"] == "0.0"


def test_missing_distinct_from_missed_and_ambiguous(tmp_path):
    case, g, p = sample(tmp_path)
    del g["raw_intervals"]["b"]
    row = counts(g, p, case, tmp_path)
    assert row["proxy_total"] == row["proxy_missing"] == row["side_missing"] == 1
    assert row["proxy_available"] == row["bilateral"] == row["matched"] == 0
    g["raw_intervals"]["b"] = []
    row = counts(g, p, case, tmp_path)
    assert row["proxy_available"] == 1 and row["side_missing"] == row["bilateral"] == 0
    g["raw_intervals"]["b"] = [(248, 8), (249, 8)]
    row = counts(g, p, case, tmp_path)
    assert row["bilateral"] == 1 and row["bilateral_unique"] == row["candidate"] == 0
    assert row["side_detected"] == 2 and row["side_associated"] == 1


def test_no_candidate_and_non_zind(tmp_path):
    case, g, p = sample(tmp_path)
    g["portal_pairs"] = torch.empty((0, 2), dtype=torch.long)
    with pytest.raises(ValueError, match="edge indices"):
        counts(g, p, case, tmp_path)
    row = counts(g, dict(portal_prob=[]), case, tmp_path)
    assert row["bilateral"] == 1 and row["candidate"] == row["matched"] == 0
    assert all(v is None for v in counts({}, {}, dict(dataset="stanford"), None).values())
