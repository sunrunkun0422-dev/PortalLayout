"""The RGB review page must never reveal scores or use test votes for gating."""

import json

import pytest
import torch
from PIL import Image

from portallayout.evaluation import relation_review as review


def _rows(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "ZIND", tmp_path)
    image = tmp_path / "private-panorama.jpg"
    Image.new("RGB", (256, 128), "#457080").save(image)
    digest = review.sha(image)
    records = [dict(observation_id=s, rgb_path=image.name, sha256=digest) for s in "ab"]
    case = dict(dataset="zind", group="0001/floor_01", rooms={"R": [records[0]], "S": [records[1]]})
    graph = dict(
        portals=torch.tensor([0, 1]),
        origins=torch.tensor([[0.0, 0.0], [2.0, 0.0]]),
        rays=torch.tensor([[[1.0, -0.2], [1.0, 0.2]], [[-1.0, -0.2], [-1.0, 0.2]]]),
        xy=torch.tensor([[1.0, -1.0], [1.0, 1.0]]),
        next=torch.tensor([1, 0]),
        portal_pairs=torch.tensor([[0, 1]]),
        portal_meta=[dict(observation_id=k, start=254, end=4) for k in "ab"],
    )
    pred = dict(portal_prob=torch.tensor([0.8]), portal_score=torch.tensor([0.8453]))
    row = review.candidates(case, graph, pred)[0]
    assert review.candidates(dict(case, dataset="stanford"), graph, pred) == []
    assert row["accepted"] and row["sides"][0]["center"] == [1.0, 0.0]
    return [dict(row, group="%04d/floor_01" % i, accepted=(i < 45)) for i in range(70)]


def _answers(out, unknown=0, wrong=0):
    manifest = json.loads((out / "manifest.json").read_text())
    votes = {}
    for uid, row in manifest["entries"].items():
        v = dict(same="yes", visible="yes", kind="passage")
        if row["accepted"] and unknown:
            v["kind"] = "unknown"
            unknown -= 1
        elif row["accepted"] and wrong:
            v["same"] = "no"
            wrong -= 1
        votes[uid] = v
    data = dict(fingerprint=manifest["fingerprint"], answers=votes)
    (out / "review.json").write_text(json.dumps(data))
    return data


def test_sampling_and_review_gate(tmp_path, monkeypatch):
    rows = _rows(tmp_path, monkeypatch)
    assert len(review._sample([rows[0], dict(rows[0], accepted=False)], "calibration")) == 1
    out = tmp_path / "calibration"
    assert review.gate(out) == dict(status="pending", enabled=False)
    status = review.export(rows + rows[:4], out, "calibration")
    assert status["status"] == "pending" and not status["enabled"]
    assert status["accepted_n"] == 40 and status["total"] == 60
    public = (out / "index.html").read_text()
    assert all(secret not in public for secret in ("accepted", "score", "private-panorama", "floor_01"))
    assert len(list((out / "images").glob("*.jpg"))) == 240
    assert review.export(list(reversed(rows + rows[:4])), out, "calibration") == status
    _answers(out, unknown=10, wrong=1)
    result = review.gate(out)
    assert result["enabled"] and result["accepted"]["unknown"] == 10
    assert result["accepted"]["positive_rate"] == pytest.approx(29 / 30)
    assert result["accepted"]["wilson95"][0] < 29 / 30 < result["accepted"]["wilson95"][1]
    _answers(out, unknown=11)
    assert not review.gate(out)["enabled"]
    _answers(out, wrong=3)
    assert not review.gate(out)["enabled"]
    data = _answers(out, wrong=2)
    assert review.gate(out)["enabled"]
    (out / "review.json").write_text(json.dumps(dict(data, fingerprint="invalid")))
    with pytest.raises(ValueError, match="manifest"):
        review.gate(out)
    with pytest.raises(ValueError, match="changed"):
        review.export(rows, out, "calibration")


def test_test_split_never_approves_and_tampering_detected(tmp_path, monkeypatch):
    rows = _rows(tmp_path, monkeypatch)
    out = tmp_path / "test"
    review.export(rows, out, "test")
    _answers(out)
    result = review.gate(out)
    assert not result["enabled"] and result["status"] == "test_only"
    next((out / "images").glob("*.jpg")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="image"):
        review.gate(out)
