import numpy as np
import pytest
import torch
from portallayout.opening_benchmark.controlled_v2 import ControlledOpeningModel, controlled_candidates, controlled_loss, select_workpoints


def test_seam_independent_branches_and_no_forced_candidate_cap():
    p=np.zeros(16);p[[15,0]]=.9
    c=np.zeros(16);c[4]=.95;c[6]=.9
    w=np.full(16,.04);off=np.zeros(16)
    dense=controlled_candidates(p,c,w,off,.5,None,.8)['candidates']
    assert len(dense)==1 and dense[0]['wraps_seam'] and dense[0]['candidate_source']=='dense_component'
    centers=controlled_candidates(p,c,w,off,None,.8,.8)['candidates']
    assert len(centers)==2 and all(x['candidate_source']=='center_width' for x in centers)
    with pytest.raises(ValueError):controlled_candidates(p,c,w,off,None,None)


def test_budget_infeasible_is_never_reported_as_nearest():
    labels={'i':{'pano_id':'i','house_id':'h','instances':[{'instance_id':'g','category':'door','u_start':.25,'u_end':.5}]}}
    records={'i':{'pano_id':'i','status':'ok','probability':[0,0,.9,.9,0,0,0,0]}}
    salve={'i':{'pano_id':'i','status':'no_candidates','candidates':[]}}
    result=select_workpoints(labels,records,salve,'E1',budgets={'equal_C':-1})
    assert result['workpoints']['equal_C']['status']=='infeasible'
    assert 'joint_recall' not in result['workpoints']['equal_C']


def test_failed_records_are_not_empty_and_no_candidates_is_included():
    labels={u:{'pano_id':u,'house_id':u,'instances':[]} for u in ('a','b')}
    records={u:{'pano_id':u,'status':'ok','probability':[0]*8} for u in labels}
    salve={'a':{'status':'no_candidates','candidates':[]},'b':{'status':'conversion_failed','candidates':[]}}
    result=select_workpoints(labels,records,salve,'E1')
    assert result['images']==1 and result['coverage']['C']['conversion_failed']==1
    assert result['workpoints']['equal_C']['candidates']==0


def test_ablation_gradients_and_empty_target():
    for variant in ('E1','E2','E3'):
        torch.manual_seed(123)
        model=ControlledOpeningModel(variant,feature_dim=8,spatial_dim=16,hidden_dim=16,descriptor_dim=32)
        batch={'feature_1d':torch.randn(1,16,8),'feature_2d':torch.randn(1,16,4,8),'enclosed':torch.ones(1,16),'extended':torch.ones(1,16),'ratio':torch.ones(1),
               'target':torch.zeros(1,16),'center':torch.zeros(1,16),'width':torch.zeros(1,16),'offset':torch.zeros(1,16),'regvalid':torch.zeros(1,16,dtype=torch.bool)}
        loss,_=controlled_loss(model,batch,torch.device('cpu'));assert torch.isfinite(loss);loss.backward()
        assert model.legacy.output.weight.grad is not None
        assert (model.center.weight.grad is not None)==(variant!='E1')
        assert all(p.grad is None for p in model.encoder.parameters())
        if variant!='E3':assert model.residual_logits[0].weight.grad is None


def test_dense_head_preserves_original_a_on_zero_depth():
    for variant in ('E1','E2','E3'):
        model=ControlledOpeningModel(variant,feature_dim=8,spatial_dim=16,hidden_dim=16,descriptor_dim=32).eval()
        feature=torch.randn(1,16,8);spatial=torch.randn(1,16,4,8);enclosed=torch.ones(1,16);extended=torch.ones(1,16)
        enclosed[0,0]=0.;extended[0,1]=0.
        with torch.no_grad():
            expected=model.legacy(feature,enclosed,extended)['opening_logits']
            actual=model(feature,spatial,enclosed,extended,torch.ones(1))['opening_logits']
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)


def test_manual_visibility_uses_only_confirmed_positive_and_retains_missing(tmp_path):
    import json,subprocess,sys
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    manifest={'entries':[{'pano_id':'one','house_id':'h','role':'holdout','instances':[{'instance_id':'g1','category':'door','u_start':.9,'u_end':.1},{'instance_id':'g2','category':'door','u_start':.4,'u_end':.5}]}]}
    review={'pano_id':'one','reviewer':'tester','reviewed_at':'2026-11-15','items':[{'instance_id':'g1','category':'door','u_start':.9,'u_end':.1,'behind':'visible','status':'confirmed'},{'instance_id':'g2','category':'door','u_start':.4,'u_end':.5,'behind':'unknown','status':'unknown'}]}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest));(tmp_path/'reviews.jsonl').write_text(json.dumps(review)+'\n');(tmp_path/'pred').mkdir();(tmp_path/'work').mkdir()
    (tmp_path/'pred/C.jsonl').write_text(json.dumps({'pano_id':'one','status':'ok','candidates':[{'candidate_id':'c','category':'door','u_start':.9,'u_end':.1}]})+'\n')
    subprocess.run([sys.executable,str(root/'tools/evaluate_visible_behind_review_20261115.py'),'--reviews',str(tmp_path/'reviews.jsonl'),'--review-manifest',str(tmp_path/'manifest.json'),'--prediction-dir',str(tmp_path/'pred'),'--workpoints-dir',str(tmp_path/'work'),'--output',str(tmp_path/'out.json')],cwd=str(root),check=True)
    result=json.loads((tmp_path/'out.json').read_text())['results']['C'];assert result['counts']['visible_positive']==1 and result['recall']==1 and result['horizontal_coverage_ge_90_recall']==1


def test_selection_gate_requires_all_conditions_and_does_not_promote_missing(tmp_path,monkeypatch):
    import importlib.util,json
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'tools/run_controlled_openings_20261115.py';spec=importlib.util.spec_from_file_location('controlled_runner',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);monkeypatch.setattr(mod,'ROOT',tmp_path)
    (tmp_path/'diagnostics').mkdir();(tmp_path/'diagnostics/baseline_selection.json').write_text(json.dumps({'workpoints':{'equal_C':{'status':'selected','joint_recall':.6,'narrow_recall':.2,'unmatched_per_image':.5}}}))
    monkeypatch.setattr(mod,'best_selection',lambda v,s:{'status':'selected','joint_recall':.62,'narrow_recall':.1 if v=='E2' else .2,'unmatched_per_image':.4})
    assert mod.gate()=='E3'
    result=json.loads((tmp_path/'gate.json').read_text());assert not result['candidates']['E2']['passed'] and result['candidates']['E3']['passed']


def test_holdout_evaluation_tracks_conversion_failure_and_common_denominator(tmp_path,monkeypatch):
    import importlib.util,json
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'tools/run_controlled_openings_20261115.py';spec=importlib.util.spec_from_file_location('controlled_runner_eval',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);monkeypatch.setattr(mod,'ROOT',tmp_path)
    for x in ('holdout','predictions/holdout','workpoints'):(tmp_path/x).mkdir(parents=True)
    labels=[{'pano_id':u,'house_id':u,'instances':[{'instance_id':u+'#g','category':'door','u_start':.25,'u_end':.5}]} for u in ('a','b')];(tmp_path/'holdout/labels.raw.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in labels)); (tmp_path/'gate.json').write_text(json.dumps({'winner':None}))
    pp=[0,0,.9,.9,0,0,0,0];zero=[0]*8;pred=tmp_path/'predictions/holdout'
    for name in ('A_initial','B','E1_seed123'):
        (pred/(name+'.jsonl')).write_text(''.join(json.dumps({'pano_id':x['pano_id'],'status':'ok','probability':pp,'center_probability':zero,'width':[.1]*8,'offset':zero})+'\n' for x in labels))
    for name in ('C','D'):
        rr=[{'pano_id':x['pano_id'],'status':'conversion_failed' if name=='D' and x['pano_id']=='b' else 'ok','candidates':[{'candidate_id':'c','category':'door','u_start':.25,'u_end':.5}]} for x in labels]
        (pred/(name+'.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in rr))
    point={'status':'selected','dense_threshold':.5,'center_threshold':None,'nms_iou':.8}
    for name in ('A_initial','E1_seed123'):(tmp_path/'workpoints'/(name+'.json')).write_text(json.dumps({'workpoints':{'equal_C':point,'high_recall':point}}))
    mod.evaluate([('E1',123)]);r=json.loads((tmp_path/'holdout/report.json').read_text());assert r['coverage']['D']['conversion_failed']==1
    assert r['results']['equal_C']['common_images']==1 and r['results']['equal_C']['methods']['E1_seed123']['0.5']['joint_recall']==1


def test_calibration_refuses_changed_frozen_inputs(tmp_path,monkeypatch):
    import importlib.util,json
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'tools/run_controlled_openings_20261115.py';spec=importlib.util.spec_from_file_location('controlled_runner_freeze',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    root=tmp_path/'run';orig=tmp_path/'orig';rec=tmp_path/'rec';prior=tmp_path/'prior'
    for x in (root/'workpoints',orig/'frozen_splits',rec/'calibration/predictions',prior/'train'):x.mkdir(parents=True)
    label={'pano_id':'x','house_id':'h','instances':[]};(orig/'frozen_splits/calibration.labels.raw.jsonl').write_text(json.dumps(label)+'\n');(prior/'train/best.pt').write_text('weight')
    pred={'pano_id':'x','status':'ok','probability':[0]*8};salve={'pano_id':'x','status':'no_candidates','candidates':[]}
    (rec/'calibration/predictions/A_initial.jsonl').write_text(json.dumps(pred)+'\n');(rec/'calibration/predictions/C.jsonl').write_text(json.dumps(salve)+'\n')
    (root/'workpoints/A_initial.json').write_text(json.dumps({'checkpoint_sha256':'wrong'}))
    for k,v in [('ROOT',root),('ORIG',orig),('REC',rec),('PRIOR',prior)]:monkeypatch.setattr(mod,k,v)
    with pytest.raises(ValueError,match='frozen calibration provenance changed'):mod.calibrate([])
