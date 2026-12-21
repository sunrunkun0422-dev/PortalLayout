import numpy as np
import pytest
import torch

from portallayout.engine.floor_observation_pipeline import ObservationPredictionSettings, _opening_records
from portallayout.opening_benchmark.controlled_frontend import decode_batch
from portallayout.opening_benchmark.matcher import quantize_interval
from portallayout.opening_benchmark.circular import CircularInterval
from tools.evaluate_controlled_pair_study import oracle_predictions


def test_floor_adapter_preserves_native_candidates_through_seam_and_ignores_legacy_cap():
    prob = torch.tensor([[.9, .9, .1, .9, .9, .1, .1, .9]])
    output = dict(opening_probability=prob, center_logits=torch.zeros_like(prob),
                  width=torch.full_like(prob,.2), center_offset=torch.zeros_like(prob))
    candidates, = decode_batch(output, dict(dense_threshold=.7, center_threshold=None, nms_iou=.8))
    settings = ObservationPredictionSettings(maximum_openings=1)
    geometry = dict(polygon_local=[], valid=False)
    records = _opening_records('a', prob[0].numpy(), geometry, settings, {}, candidates)
    assert len(records) == len(candidates) == 2
    assert len({r['candidate_id'] for r in records}) == 2
    for rec, candidate in zip(records,candidates):
        iv = CircularInterval.from_record(candidate)
        assert CircularInterval.from_record(rec['interval']) == iv
        assert rec['token_interval_inclusive'] == list(quantize_interval(iv,8))
        assert rec['score'] == candidate['score']
    assert any(r['crosses_seam'] for r in records)
    assert _opening_records('a', np.ones(8), geometry, settings, {}, []) == []


def test_controlled_workpoint_rejects_legacy_threshold_override():
    with pytest.raises(ValueError):
        ObservationPredictionSettings(controlled_workpoints='wp.json', opening_threshold=.7)


def test_oracle_requires_complete_review_and_ignores_closed_door():
    view = dict(pano_id='a',house_id='h',floor_id='f',annotation_complete='unknown',instances=[])
    assert oracle_predictions([view])[0]['status'] == 'prediction_missing'
    closed = dict(instance_id='d', category='door', door_state='closed', visibility='visible',review_status='confirmed',
                  u_start=.9,u_end=.1)
    view.update(annotation_complete='confirmed',instances=[closed])
    assert oracle_predictions([view])[0]['status'] == 'no_candidates'
    view['instances'] = [dict(closed,door_state='open')]
    record, = oracle_predictions([view])
    assert record['status'] == 'ok' and record['candidates'][0]['wraps_seam']


def test_development_pairs_cannot_be_used_to_calibrate():
    from tools.calibrate_controlled_matches import calibrate
    protocol = dict(fit=[],selection=['dev'],calibration=['cal'],test_candidate=[])
    with pytest.raises(ValueError, match='calibration houses'):
        calibrate(protocol, [dict(house_id='dev')], [], [], [])
    report = calibrate(protocol, [], [], [], [])
    assert report['workpoint']['status'] == 'calibration_infeasible'


def test_reviewed_calibration_requires_twenty_correct_across_houses():
    from tools.calibrate_controlled_matches import calibrate
    from portallayout.opening_benchmark.adapters import prediction_record
    pairs, views, predictions, decisions = [], [], [], []
    houses = [str(i) for i in range(5)]
    for house in houses:
        for n in range(5):
            shared = n < 4
            ids = [house + str(n) + side for side in ('a','b')]
            for uid in ids:
                opening = dict(instance_id='g', category='opening', u_start=.1, u_end=.2,
                               visibility='visible', review_status='confirmed')
                views.append(dict(pano_id=uid, house_id=house, floor_id='f', instances=[opening],
                                  annotation_complete='confirmed'))
                predictions.append(prediction_record(uid,house,'f','E1_equal_C','ok',
                    [dict(candidate_id='c',u_start=.1,u_end=.2,category='unknown')]))
            pid = ids[0]+ids[1]
            pairs.append(dict(pair_id=pid,pano_a=ids[0],pano_b=ids[1],house_id=house,
                relation_scope='cross_complete_room', review_status='confirmed', correspondence_complete=True,
                label='positive' if shared else 'negative', correspondences=[
                    dict(instance_a='g',instance_b='g',category='opening')] if shared else []))
            decisions.append(dict(pair_id=pid,status='accepted' if shared else 'no_match', candidate_a='c',
                                  candidate_b='c',confidence=.8,threshold=0.,checkpoint_sha256='matcher'))
    protocol = dict(fit=[],selection=[],calibration=houses,test_candidate=['audit'])
    result = calibrate(protocol,pairs,views,predictions,decisions)
    assert result['workpoint']['status'] == 'calibrated'
    assert result['workpoint']['cross_room']['accepted_true'] == 20


def test_reviewed_fine_tune_selects_on_separate_houses(tmp_path):
    from portallayout.models.opening_representation import OpeningRepresentationEncoder
    from portallayout.models.opening_pair_matcher import OpeningPairMatcher
    from portallayout.opening_benchmark.matcher import make_public_pairs
    from portallayout.opening_benchmark.matcher_training import train_common_matcher
    from portallayout.utils.opening_pair_checkpoint import checkpoint_payload
    from portallayout.utils.room_feature_cache import content_hash

    aux_path = tmp_path/'aux.pt'
    torch.save(dict(schema_version='opening-benchmark.head-checkpoint.v1', model_type='A',
                    cache_contract_fingerprint='test'), aux_path)
    initial = tmp_path/'initial.pt'
    torch.save(checkpoint_payload(OpeningRepresentationEncoder(),OpeningPairMatcher(),
                                 training_status='trained'), initial)
    labels, pairs, preds, aux, items = [], [], [], [], []
    for house in ('fit','dev'):
        inputs = []
        for side in ('a','b','c'):
            uid = house+'/panos/'+side
            inputs.append(dict(schema_version='opening-benchmark.input.v1', pano_id=uid, image_relative_path=uid,
                               house_id=house,floor_id='f'))
            labels.append(dict(pano_id=uid, house_id=house,floor_id='f', annotation_complete='confirmed',
                instances=[dict(instance_id='g',visibility='visible',review_status='confirmed',category='opening',
                                u_start=.125,u_end=.25)]))
            arrays = tmp_path/(house+side+'.npz')
            np.savez(arrays, feature_1d=np.ones((8,512),np.float32), feature_2d=np.ones((1024,4,8),np.float32),
                     depth_enclosed=np.ones(8,np.float32), depth_extended=np.ones(8,np.float32),ratio=np.ones(1,np.float32))
            items.append(dict(pano_id=uid,status='ok', feature_file=arrays.name,feature_sha256=content_hash(arrays)))
            aux.append(dict(pano_id=uid,status='ok',source_method='A',checkpoint_sha256=content_hash(aux_path),
                            probability=[.5]*8))
            preds.append(dict(pano_id=uid,source_method='E1_equal_C', status='ok', candidates=[
                dict(candidate_id='c',u_start=.125,u_end=.25,category='unknown')]))
        for pair in make_public_pairs(inputs):
            shared = pair['pano_b'].endswith('b')
            pairs.append(dict(pair, label='positive' if shared else 'negative', relation_scope='cross_complete_room',
                review_status='confirmed', correspondence_complete=True, correspondences=[
                    dict(instance_a='g',instance_b='g',category='opening')] if shared else []))
    train_common_matcher(pairs,labels,{'E1_equal_C':preds},aux,dict(items=items,contract_fingerprint='test'),
                         tmp_path,dict(fit=['fit'],selection=['dev'],calibration=[],test_candidate=[]),
                         aux_path,tmp_path/'train',steps=1,controlled_sources=True,initialization=initial,
                         diagnostic_allow_unverified=True)
    state = torch.load(tmp_path/'train/matcher.pt',map_location='cpu')
    assert state['selected_step'] == 1 and state['selection']['positive_houses'] == 1


def test_local_prior_is_circular_and_masks_missing_depth():
    from portallayout.models.cross_scene_matcher import OpeningSignalHead
    from portallayout.opening_benchmark.geometry_prior import GeometryPriorAblation
    head = GeometryPriorAblation(OpeningSignalHead(8), 'local')
    enc, ext, features = torch.ones(1,12), torch.ones(1,12), torch.zeros(1,12,8)
    enc[0,0] = 0
    ext[0,1] = 3
    score = head(features, enc, ext)['opening_logits']
    rotated = head(torch.roll(features,3,1), torch.roll(enc,3,1), torch.roll(ext,3,1))['opening_logits']
    assert torch.allclose(score.roll(3,1), rotated)
    assert score[0,0] == 0 and score[0,1] > 0
    score.sum().backward()
    assert head.gate.weight.grad.abs().sum() > 0


def test_branch_calibration_precedes_nms_and_refinement_preserves_ids():
    from portallayout.opening_benchmark.candidate_quality import calibrated_candidates
    trace = {'before_dedup': [dict(candidate_id=k, candidate_source=k, score=s, u_start=.9, u_end=.1)
                              for k,s in [('dense',.99),('center',.7)]]}
    branches = {k:dict(x=[0,1],y=[y,y],relative_offsets=[-.1,.1]) for k,y in [('dense',.2),('center',.8)]}
    result, = calibrated_candidates(trace,{'nms_iou':.5},branches,True)
    assert result['candidate_id']=='center' and result['before_refinement']['wraps_seam']
    assert CircularInterval.from_record(result).width == pytest.approx(.24)
