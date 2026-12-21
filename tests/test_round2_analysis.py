"""Numerical controls, data isolation, seed/draw reduction and paired uncertainty."""
from unittest import mock

import pytest
import torch

from portallayout.continuation import round2_solver as solver
from portallayout.evaluation import round2_scores, round2_selection, round2_statistics as stats
from portallayout.models import wall_posterior


def test_one_room_never_gets_fake_orientation_information():
    room = {"initial":{"status":"ok"}}
    with mock.patch.object(solver.wr,"refine_group") as fn:
        solver.fit_variant([room],"A7",(.2,.1,.03))
        assert fn.call_args.args[3]=="off"
        solver.fit_variant([room,room],"A7",(.2,.1,.03))
        assert fn.call_args.args[3]=="soft"


def test_no_missing_high_scoring_candidate_can_win():
    rows = [[0,2,"m","room",1.],[0,4,"m","room",None],
            [1,2,"m","room",.5],[1,4,"m","room",.7]]
    choice = round2_selection.choose(rows,1)
    assert choice["winner"]["index"]==1
    assert choice["winner"]["mean"]==pytest.approx(.6)
    assert len(choice["grid"])==27


def test_capture_residual_and_remove_hook_on_exit():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.readout = torch.nn.Identity()

        def forward(self,x):
            out = self.readout(x)
            mass = torch.tensor([[.2,.8]])
            grid = torch.tensor([1.,2.])
            return dict(stop_mass=mass, grid=grid, depth=(mass*(out[...,4]+grid)).sum(-1))
    model=Model()
    x=torch.zeros(1,2,5)
    x[0,0,4]=.5
    result=wall_posterior.posterior(model,x)
    torch.testing.assert_close(result["support"],torch.tensor([[1.5,2.]]))
    assert not model.readout._forward_hooks


def test_five_strict_draws_are_one_vote_and_missing_draw_stays_missing():
    rows=[dict(split="strict",group="h/f",uid="h/f",arm="A7",model="Z3",
               iou2d=d*.1,draw=d,seed=s,available=4) for s in stats.SEEDS for d in range(1,6)]
    vals,meta,seeds=stats.collapse(rows,"strict_floor")
    assert len(meta)==1 and len(seeds)==3
    assert vals["Z3/A7"]["h/f"]["iou2d"]==pytest.approx(.3)
    assert not stats.collapse(rows[:-1],"strict_floor")[0]["Z3/A7"]
    with pytest.raises(ValueError):
        stats.collapse(rows+[rows[0]],"strict_floor")


def test_factorial_order_and_effect_size():
    coeff = dict(stats.comparisons())
    for i,name in enumerate(stats.FACTORIAL):
        assert tuple(int(x!="off") if j else int(x=="full") for j,x in enumerate(solver.DESIGN[name]))==tuple(
            (i>>j)&1 for j in range(3))
    effects = {"Z3/"+arm:.1*(i&1)+.2*((i>>1)&1)+.3*((i>>2)&1)
               for i,arm in enumerate(stats.FACTORIAL)}
    for tag,expected in (("distribution",.1),("edges",.2),("axis",.3),
                         ("distribution*edges",0.),("distribution*edges*axis",0.)):
        assert sum(w*effects[a] for a,w in coeff["Z3/"+tag].items())==pytest.approx(expected)


def test_households_and_unavailable_not_zero():
    ids = ["a/r","a/s","b/r","c/r"]
    values={"a":{u:dict(iou2d=.5) for u in ids},
            "b":{u:dict(iou2d=x) for u,x in zip(ids,[.4,.4,.9,None])}}
    row=stats.contrast(values,{u:dict(group=u) for u in ids},ids,{"a":1,"b":-1},"iou2d",False)
    assert (row["groups"],row["valid"],row["n"],row["wins"],row["losses"])==(2,3,4,2,1)
    assert row["delta"]==pytest.approx(-.2/3)
    assert row["low_975"]<=row["low"]<0<row["high"]<=row["high_975"]


def test_stanford_leave_one_area_is_not_a_confidence_interval():
    values=stats.uncertainty({"area_5a":[.2],"area_5b":[.4],"area_2":[-.1]},True)
    assert values["low"] is None
    assert values["omit5"]==pytest.approx(-.1)
    assert values["omit_max"]==pytest.approx(.3)


def test_expected_design_size():
    assert len(solver.DESIGN)+2==18
    assert sum(round2_scores.PAIRED.values())==1304
