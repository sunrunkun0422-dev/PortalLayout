"""Checks for calibration and safe reuse of the frozen feature cache."""
from types import SimpleNamespace

import numpy as np
import pytest

from .common import digest
from .visual import SHAPE, _pending, _store, _validate


def _example():
    features = np.zeros(SHAPE, dtype=np.float16)
    zeros = np.zeros(SHAPE[:2])
    cached = dict(near=zeros + 2., far=zeros + 3., prob=zeros + .5)
    depths = np.stack((cached["near"], cached["far"]), axis=1)
    return cached, features, depths, cached["prob"].copy()


def test_validation_checks_both_metric_depth_and_opening_probability():
    inputs, features, depths, probabilities = _example()
    assert _validate("room", inputs, features, depths, probabilities) == (0., 0.)
    with pytest.raises(ValueError, match="mismatch"):
        _validate("room", inputs, features, depths[:, ::-1], probabilities)
    probabilities[0, 255] += .01
    with pytest.raises(ValueError, match="mismatch"):
        _validate("room", inputs, features, depths, probabilities)
    features[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="context"):
        _validate("room", inputs, features, depths, probabilities)


def test_resume_verifies_inputs_and_feature_bytes(tmp_path):
    inputs, features, _, _ = _example()
    observe = SimpleNamespace(view_key=lambda views: "four-camera-source")
    items = [("train", "house/floor/room", [], inputs)]
    split, uid, _, _, fingerprint, path = next(_pending(tmp_path, items, {}, observe))
    assert split == "train"
    _store(path, features)
    records = {uid: dict(inputs=fingerprint, sha256=digest(path))}
    assert list(_pending(tmp_path, items, records, observe)) == []
    _store(path, features + 1)
    with pytest.raises(ValueError, match="changed"):
        list(_pending(tmp_path, items, records, observe))
    _store(path, features)
    inputs["prob"][1, 5] = .9
    with pytest.raises(ValueError, match="changed"):
        list(_pending(tmp_path, items, records, observe))
