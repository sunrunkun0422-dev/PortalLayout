"""Matched priors, crossing targets, house-level effects, and resumability."""
import math

import numpy as np
import pytest
import torch

from portallayout.continuation import layout_runner as runner
from portallayout.evaluation import round2_crossing_report as report
from portallayout.models.equal_prior import EqualPriorTermination, independent_logit
from portallayout.models.layout_termination import event_log_probs


def _observations(v=2,n=8):
    angle = torch.arange(n) * (2*math.pi/n)
    grid = runner.distances("cpu")
    near = torch.rand(1,v,n)+.1
    return dict(centers=torch.randn(1,v,2),rays=torch.stack((angle.cos(),angle.sin()),-1).expand(1,v,n,2),
                near=near,far=near+4*torch.rand_like(near),prob=torch.rand_like(near),grid=grid,
                corr=torch.rand(1,v,n,len(grid),v-1,5).half(),visual=torch.randn(1,v,n,32).half())


def test_marginal_matches_reference_for_nonuniform_priors():
    torch.manual_seed(123)
    logits = torch.randn(16,80,dtype=torch.float64)*7
    raw = torch.zeros(16,80,4,dtype=torch.float64)
    ordered = event_log_probs(raw,logits,True)
    raw[:,:-1,3] = 4.+independent_logit(logits)
    independent = event_log_probs(raw,logits,False)
    for a,b in zip(ordered,independent):
        torch.testing.assert_close(a.exp(),b.exp(),atol=1e-12,rtol=1e-12)


@pytest.mark.parametrize("views",(2,3,4))
def test_shared_initialization_and_gradients(views):
    obs = _observations(views)
    results = []
    for arm in ("Z5","Z6"):
        torch.manual_seed(123)
        model = EqualPriorTermination(arm,"true")
        out = model(obs)
        assert torch.isfinite(out["depth"]).all()
        (out["depth"].mean() - out["cross"].mean()).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        results.append(out)
    for key in ("stop_mass","crossing_mass","depth"):
        torch.testing.assert_close(results[0][key],results[1][key],atol=2e-5,rtol=2e-5)


@pytest.mark.parametrize("arm",("Z5","Z6"))
def test_loss_roll_moves_distance_and_unknown_mask_with_tag(arm):
    obs = _observations(2,256)
    model = EqualPriorTermination(arm,"true").eval()
    with torch.no_grad():
        out = model(obs)
    targets = dict(obs,valid=torch.zeros_like(obs["near"],dtype=torch.bool),gt=obs["far"],
                   states=torch.full_like(out["supported"],-1,dtype=torch.long),
                   continuation=torch.full_like(obs["near"],-1), crossing=torch.full_like(obs["near"],float("nan")))
    # Positive wraps from 233 to 41. The destination is originally invalid.
    targets["valid"][0,0,[233,22,123]] = True
    targets["continuation"][0,0,233] = 1
    targets["crossing"][0,0,233] = .75
    targets["continuation"][0,0,22] = 0
    direct = model.loss(out,targets)
    model.labels = "roll"
    shifted = model.loss(out,targets)
    ideal = .5*(-out["cross"][0,0,41,7]-out["no_cross"][0,0,86])
    torch.testing.assert_close(ideal,shifted["crossing"])
    model.labels = "none"
    none = model.loss(out,targets)
    assert none["crossing"] == 0.
    for key in ("depth","consistency","stop","state"):
        assert torch.equal(direct[key],shifted[key]) and torch.equal(direct[key],none[key])
    assert targets["continuation"][0,0,233]==1 and not targets["valid"][0,0,41]


def test_source_interaction_is_a_paired_difference_of_differences():
    arms = report.INTERACTIONS[0]
    values = {}
    for arm,base in zip(arms,(.90,.81,.85,.80)):
        values[arm]={s:{uid:dict(five=base+s*.00001) for uid in ("a/f/1","a/f/2","b/g/1")}
                     for s in (123,2026)}
    values[arms[0]][123]["a/f/1"]["five"] = None
    row=report.contrast(values,arms,[123,2026],"test_4","five")
    assert row["common"]==2 and row["n"]==3 and row["groups"]==2
    np.testing.assert_allclose([row["delta"],row["low"],row["high"],row["low_975"],row["high_975"]],.04)


def test_ray_interaction_and_stanford_omit_intervals():
    arms = report.INTERACTIONS[0]
    rows = {}
    for arm,n in zip(arms,(5,2,3,1)):
        rows[arm]={123:{u:dict(n_valid=10,n_hard=5,rescued=n,damaged=1,mae_m=.15)
                        for u in ("area_1:a","area_2:b")}}
    res,dmg,mae=report._rays(rows,arms,[123],"stanford_2","all")
    assert res["delta"]==20. and res["rays"]==10 and res["low"] is None
    assert res["omit_min"]==res["omit_max"]==20.
    assert dmg["delta"]==mae["delta"]==0.


def test_incomplete_test_ids_refused_before_accessing_labels(tmp_path, monkeypatch):
    from portallayout.continuation import round2_crossing
    monkeypatch.setattr(round2_crossing.inputs, "groups", lambda: {"test": ["a/b", "a/c"]})
    with pytest.raises(ValueError, match="full ordered manifest"):
        round2_crossing._score_test(tmp_path,"test_2",2,{"a/b":[]},(None,None,None),None)


def test_training_resume_restores_sampling_and_optimizer(tmp_path,monkeypatch):
    from portallayout.continuation import round2_crossing as study
    inputs = (None,None,None)
    spec=dict(device="cpu",epochs=3,arm="Z6",labels="true",seed=123)
    states=[]
    def epoch(model,opt,scaler,train,arm,seed,n,micro,device):
        del scaler,train,arm,seed,micro,device
        opt.zero_grad()
        loss=(model.prior_scale-torch.rand(())).square()
        loss.backward()
        opt.step()
        states.append((n,loss.item(),model.prior_scale.item()))
        return dict(total=loss.item())
    def validate(*args):
        return dict(eligible=True,score=.5+.1*states[-1][0])
    monkeypatch.setattr(runner,"validation",validate)
    monkeypatch.setattr(runner,"train_epoch",epoch)
    study.fit(tmp_path/"reference", inputs, spec, None)
    uninterrupted=states.copy()
    states.clear()
    def interrupted(*args):
        if len(states)==1:
            raise RuntimeError("simulated interruption")
        return epoch(*args)
    monkeypatch.setattr(runner,"train_epoch",interrupted)
    with pytest.raises(RuntimeError,match="simulated"):
        study.fit(tmp_path/"resume",inputs,spec,None)
    torch.manual_seed(987)
    monkeypatch.setattr(runner,"train_epoch",epoch)
    study.fit(tmp_path/"resume",inputs,spec,None)
    assert states==uninterrupted
    with pytest.raises(ValueError,match="Changed experiment"):
        study.fit(tmp_path/"resume",inputs,dict(spec,epochs=4),None)
