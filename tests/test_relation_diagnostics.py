"""Checks for offline full-factor diagnostics, unknowns and common coverage."""

import csv
import json

import pytest
import torch

from portallayout.evaluation import relation_diagnostics as analysis


def _records(group, base=0.0, gate=True):
    for draw in (1, 2):
        for seed in (123, 3407):
            for i, flags in enumerate(("", "W", "P", "O", "WP", "WO", "PO", "WPO")):
                w, p, o = (float(k in flags) for k in "WPO")
                score = (
                    7 * draw
                    + seed
                    + base * w
                    + w
                    + 2 * p
                    + 3 * o
                    + 4 * w * p
                    + 6 * p * o
                    + 8 * w * p * o
                )
                yield dict(
                    dataset="zind",
                    group=group,
                    draw=draw,
                    seed=seed,
                    arm=f"C{i}",
                    metrics=dict(inner_m=score),
                    portal_gate=gate,
                )


def test_three_factor_effects_with_unequal_house_sizes(tmp_path):
    records = [*_records("a/1"), *_records("a/2", base=3), *_records("b/1", base=6, gate=False)]
    rows = analysis.factorial(iter(records), tmp_path)
    assert len(rows) == 35
    effects = {r["effect"]: r for r in rows if r["metric"] == "inner_m"}
    assert {k: r["delta"] for k, r in effects.items()} == pytest.approx(
        {"W": 8, "P": 9, "O": 8, "W*P": 8, "W*O": 4, "P*O": 10, "W*P*O": 8}
    )
    wall = effects["W"]
    assert (wall["n"], wall["valid"], wall["clusters"], wall["seeds"], wall["draws"]) == (3, 3, 2, 2, 2)
    assert wall["bootstrap"] == 10000 and wall["low"] == pytest.approx(6.5) and wall["high"] == 11.0
    assert all(r["exploratory"] and r["portal_gate"] == "failed" for r in rows)
    assert all(r["delta"] is None for r in rows if r["metric"] != "inner_m")
    assert len(list(csv.DictReader((tmp_path / "factorial.csv").open(encoding="utf-8-sig")))) == 35


def test_balance_and_scopes(tmp_path):
    a = list(_records("a/1"))
    b = list(_records("b/1"))
    c = list(_records("c/1"))
    b.pop()
    c[0]["metrics"]["inner_m"] = None
    extra = [dict(row, draw=0, portal_gate=None) for row in a[:16]]
    rows = analysis.factorial(a + b + c + extra, tmp_path)
    two = next(r for r in rows if r["metric"] == "inner_m" and r["budget"] == "two")
    assert (two["n"], two["incomplete"], two["unavailable"], two["valid"]) == (3, 1, 1, 1)
    assert two["low"] is two["high"] is None
    assert two["portal_gate"] == "passed"
    assert all(r["exploratory"] for r in rows if r["budget"] == "all")
    with pytest.raises(ValueError, match="Repeated"):
        analysis.factorial(a + a, tmp_path)


def test_candidate_counts_unknowns_and_pooling(tmp_path):
    g = dict(wall_pairs=[0] * 5, portal_pairs=[0] * 2, room_pairs=[])
    p = dict(
        wall_prob=torch.tensor([0.9, 0.7, 0.1, 0.9, 0.4]),
        portal_prob=torch.tensor([0.7, 0.0]),
        conflict=[],
    )
    t = dict(wall_prob=[1, 0, 1, -1, 0], portal_prob=[-1, 1], conflict=[])
    x = analysis.diagnostics(g, p, t)
    assert (x["wall_candidates"], x["wall_positive"], x["wall_negative"], x["wall_unknown"]) == (
        5,
        2,
        2,
        1,
    )
    assert (x["wall_accepted"], x["wall_rejected"], x["wall_fp"], x["wall_fn"]) == (3, 2, 1, 1)
    assert x["wall_accepted_unknown"] == 1 and x["wall_precision"] == x["wall_recall"] == 0.5
    assert x["portal_recall"] == 0 and x["portal_precision"] is None
    assert x["overlap_recall"] is x["overlap_precision"] is None
    json.dumps(x, allow_nan=False)
    y = analysis.diagnostics(g, dict(p, wall_prob=[1, 0, 0, 0, 0]), t)
    rows = [
        dict(dataset="zind", arm="C7", group="a/1", seed=i, draw=0, **v) for i, v in enumerate((x, y))
    ]
    (counts,) = analysis.export_diagnostics(rows, tmp_path)
    assert counts["groups"] == 1 and counts["trials"] == 2 and counts["wall_candidates"] == 10
    assert counts["wall_precision"] == pytest.approx(2 / 3) and counts["wall_recall"] == 0.5
    assert (tmp_path / "diagnostics.csv").exists() and (tmp_path / "diagnostics_summary.csv").exists()
    with pytest.raises(ValueError, match="alignment"):
        analysis.diagnostics(g, dict(p, wall_prob=[]), t)
