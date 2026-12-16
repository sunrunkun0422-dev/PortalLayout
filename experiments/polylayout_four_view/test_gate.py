import pytest
from shapely.geometry import box
from . import gate


def _prediction(bounds):
    return dict(status="ok", polygons=[list(box(*bounds).exterior.coords)])


def test_opening_seam_and_disconnected_candidate():
    a = _prediction((0,0,1.1,1))
    b = _prediction((1,0,2,1))
    whole = _prediction((0,0,2,1))
    views = [dict(center=[.5,.5], rays=[[1,0],[-1,0],[0,1]], extended=[1.5,.5,.5])]
    x, reason = gate.features(dict(features={}), views, whole, dict(parts=[a,b]))
    assert reason == "eligible"
    assert x["ray_error_split"] == pytest.approx(0)
    assert x["relative_overlap"] == pytest.approx(.1)
    c = _prediction((2,0,3,1))
    assert gate.features({}, views, whole, dict(parts=[a,c]))[1] == "disconnected_split"


def record(h, split, x, y):
    return dict(house=h, split=split, protocol="natural", contract="test", gate_reason="eligible",
                ordinary=x<0, gate_features=dict(score=x), delta=y)


def test_cross_house_calibration_and_refusal():
    train = [record("train"+str(i), "train", i-3.5, (i-3.5)*.05) for i in range(8)]
    val = [record("v1", "val", -2, -.2), record("v2", "val", 2, .2)]
    fitted = gate.fit(train,val)
    assert fitted["status"] == "fitted" and fitted["threshold"] is not None
    assert gate.decide(val[1],fitted)[0] and not gate.decide(val[0],fitted)[0]
    assert gate.decide(val[1],None)[2] == "uncalibrated"
    assert gate.fit(train,[] )["status"] == "unavailable"
    assert gate.fit(train,[dict(r,delta=-.15) for r in val])["policy"] == "reject_all"
    with pytest.raises(ValueError, match="overlap"):
        gate.fit(train,[dict(val[0],house=train[0]["house"])])
    with pytest.raises(ValueError, match="natural"):
        gate.fit(train,[dict(val[0],protocol="garage")])
    with pytest.raises(ValueError, match="contracts"):
        gate.decide(dict(val[0],contract="different"),fitted)
