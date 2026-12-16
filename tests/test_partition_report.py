"""Post-freeze summary tests use toy geometry and avoid any training artifacts."""
import numpy as np
import pytest
from PIL import Image

from portallayout.partition import report


def _row(source=False):
    baseline = {"applied": False, "reason": None, "iou": .8, "retention": None,
                "extreme": .1, "wkt": "POLYGON ((0 0, 0 2, 3 2, 3 0, 0 0))"}
    arms = {name: dict(baseline) for name in report.LABEL}
    arms["weak"].update(applied=True, iou=.85)
    arms["direct"].update(applied=True, iou=.7)
    arms["weak_gate"]["reason"] = "calibration_infeasible"
    partitions = {}
    if source:
        partitions = {arm: dict(miou=.7, camera=1., exact=1., endpoint_m=.24, joint=1.)
                      for arm in report.PARTS}
    prediction = dict(view_ids=["a", "b"], membership=[1, 0], endpoints=[[1, 0], [1, 2]])
    return dict(methods=arms, partitions=partitions, predictions={"weak": prediction})


def _fixture(tmp_path):
    original = report.CASES[0]
    second = "0001/floor_02/complete_room_01"
    third = "0001/floor_02/complete_room_02"
    last = report.SENSITIVE
    manifest = dict(test=[original, second, third, last], complex_test=[second, third, last],
                    simple_test=[original], source_test=[original], target_test=[second, third, last])
    report.save(tmp_path / "manifest.json", manifest)
    for seed in report.SEEDS:
        rows = {key: _row(key == original) for key in manifest["test"]}
        if seed == report.SEEDS[0]:
            rows[second]["methods"]["weak"]["iou"] = None
        folder = tmp_path / "results" / str(seed)
        for mode in report.MODE:
            gate = {"model": {"n": 3, "total": 5},
                    "calibration": {"status": "calibration_infeasible", "threshold": None}}
            report.save(folder / (mode + ".json"), dict(rows=rows, gate=gate))
        report.save(folder / "floors.json", dict(rows={"0528/floor_01": {
            n: dict(present=1, rooms=2, floor_iou=.7, overlap=1.2) for n in report.FLOOR}}))
    path = tmp_path / "masks" / str(report.SEEDS[0]) / "all" / "weak" / (original + ".npz")
    path.parent.mkdir(parents=True)
    np.savez(path, mask=np.array([[0, 1], [1, 2]]), span=3., origin=[0., 0.])
    return manifest


def test_paired_complete_case_coverage(tmp_path):
    manifest = _fixture(tmp_path)
    runs = [report.read(tmp_path / "results" / str(s) / "all.json")["rows"] for s in report.SEEDS]
    stats = report._room_report(runs, manifest)
    row = stats["groups"]["target_test"]
    assert (row["n"], row["houses"]) == (3, 2)
    assert stats["groups"]["without_1404"]["n"] == 2
    pair = row["summary"]["weak"]["vs_whole"]
    assert pair["n"] == 2
    assert pair["total"] == 3 and pair["houses"] == 2
    assert pair["delta"] == pytest.approx(.05)
    assert pair["ci95"] == pytest.approx([.05, .05])
    assert row["summary"]["weak_gate"]["routes"]["reasons"]["calibration_infeasible"] == 9
    metrics = stats["partitions"]["weak"]
    assert metrics["joint"]["mean"] == 1. and metrics["gated_joint"]["mean"] == 0.
    assert metrics["endpoint_m"]["passed"] is True
    assert metrics["miou"]["passed"] is False


def test_report_outputs(tmp_path, monkeypatch):
    _fixture(tmp_path)
    monkeypatch.setattr(report, "rooms", lambda ids: {
        u: {"room_polygon": [[0., 0.], [0., 2.], [3., 2.], [3., 0.]]} for u in ids})
    report.make_report(tmp_path)
    out = tmp_path / "report"
    stats = report.read(out / "summary.json")
    assert stats["floors"]["summary"]["whole"]["coverage"]["123"]["present"] == 1
    assert report.SENSITIVE in (out / "逐房对比.txt").read_text()
    assert "校准不可行" in (out / "实验结果.txt").read_text()
    assert len(list(out.glob("*.png"))) == 5
    for path in out.glob("*.png"):
        with Image.open(path) as image:
            assert image.width > 2000
            image.verify()
