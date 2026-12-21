import numpy as np
import pytest

from portallayout.evaluation import wall_report as report
from tools.probe_wall_correspondence import retrieve


def test_common_seeds_and_unavailable_rooms():
    runs = {123:{"a/1":dict(one=.7), "a/2":dict(one=.8)},3407:{"a/1":dict(one=.9)}}
    vals = report.rooms(runs,[123,3407],"one")
    assert vals["a/1"]==pytest.approx(.8) and vals["a/2"] is None
    assert report.rooms(runs,[123],"one")["a/2"]==.8
    other = {"a/1":.7, "a/2":1., "b/1":.99}
    result, diff = report.contrast(vals,other,"selection_2","one","A-B",[123,3407])
    assert result["n"]==3 and result["common"]==1 and result["low"] is None
    assert diff==pytest.approx({"a/1":.1})


def test_stanford_region_deletions():
    left = {"area_5a:x":.8,"area_5b:y":.4,"area_2:z":.5}
    right = {k:.4 for k in left}
    row,_ = report.contrast(left,right,"stanford_2","five","A-B",[123])
    assert row["low"] is row["high"] is None
    assert row["omit5"]==pytest.approx(.1)
    assert row["omit_min"]==pytest.approx(.05)
    assert row["omit_max"]==pytest.approx(.25)


def test_probe_two_views_is_independent_of_two_held_out_cameras():
    vol = np.random.default_rng(1).integers(-127,128,(4,256,80,3,5),dtype=np.int8)
    original = retrieve(vol,2)
    vol[2:] = 1
    vol[:2,:,:,1:] = 0
    for k,new in retrieve(vol,2).items():
        np.testing.assert_array_equal(new, original[k])
    np.testing.assert_array_equal(original["wide"],np.roll(original["rotated"], -64, axis=1))


def test_differential_rescue_clusters_same_house():
    from tools.inspect_wall_transfer import differential_rescue
    def arm(rates):
        return {key:dict(n_hard=100,rescued=n) for key,n in zip(("aa/r1","aa/r2","bb/r1"),rates)}
    base = arm([10,10,10])
    stats = differential_rescue((base,arm([17,16,15])),(base,arm([13,12,11])))
    assert stats["positive_net"]==18 and stats["negative_net"]==6
    for k in ("interaction_pp","low","high"):
        assert stats[k]==pytest.approx(4.)


def test_paired_uses_weighted_ray_counts():
    from tools.measure_wall_rays import paired
    def model(x,y):
        return {123:{"a/1":dict(n_valid=8,n_hard=4,rescued=x,damaged=1,mae_m=.10),
                     "b/1":dict(n_valid=12,n_hard=6,rescued=y,damaged=2,mae_m=.15)}}
    rescue,damage,mae = paired(model(2,4),model(1,2))
    assert rescue["rays"]==10 and rescue["delta"]==30
    assert damage["delta"]==mae["delta"]==0
