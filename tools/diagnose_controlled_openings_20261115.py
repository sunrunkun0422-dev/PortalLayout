#!/usr/bin/env python3
"""Retrospective diagnosis on prior development splits, never tunes holdout."""
import collections,json,pathlib
from portallayout.opening_benchmark.controlled_v2 import select_workpoints
from portallayout.opening_benchmark.circular import CircularInterval,circular_iou
from portallayout.utils.room_feature_cache import content_hash,write_json_atomic
base=pathlib.Path('outputs/opening_recall_comparison_20261108');out=base/'controlled_round_20261115/diagnostics';out.mkdir(parents=True,exist_ok=True)
load=lambda p:{r['pano_id']:r for r in map(json.loads,p.open())}
selection=base/'opening_A_full_training_20261110';sel_c=base/'comparison_selection_20261110/C.jsonl';cal=base/'fused_A_20261111_recovery/calibration';cal_lab=base/'fused_A_20261110/frozen_splits/calibration.labels.raw.jsonl'
labels=load(selection/'selection.labels.jsonl');a=load(selection/'new_A_validation_probabilities.jsonl');c=load(sel_c)
print('baseline_selection',flush=True);baseline=select_workpoints(labels,a,c,'E1',return_scans=True);baseline['source_sha256']={'labels':content_hash(selection/'selection.labels.jsonl'),'A':content_hash(selection/'new_A_validation_probabilities.jsonl'),'C':content_hash(sel_c)};write_json_atomic(out/'baseline_selection.json',baseline)
print('fused_calibration_development',flush=True);labels=load(cal_lab);a=load(cal/'predictions/full.jsonl');c=load(cal/'predictions/C.jsonl');full=select_workpoints(labels,a,c,'E3',return_scans=True);full['source_sha256']={'labels':content_hash(cal_lab),'full':content_hash(cal/'predictions/full.jsonl'),'C':content_hash(cal/'predictions/C.jsonl')};write_json_atomic(out/'fused_development_independent_thresholds.json',full)
old=base/'fused_A_20261111_recovery/evaluation/report.json';r=json.loads(old.read_text());groups={}
for method in ('A_initial','full','C'):
 count=collections.Counter();errors=collections.defaultdict(list)
 for row in r['results'][method]['0.5']['per_image']:
  mids={m['candidate_id'] for m in row['matches']}; p=row['candidates']
  for x in p:
   s=x.get('candidate_source','native');count[s+'_total']+=1;count[s+'_matched' if x['candidate_id'] in mids else s+'_unmatched']+=1
  for match in row['matches']:
   source=next(x.get('candidate_source','native') for x in p if x['candidate_id']==match['candidate_id']);v=match.get('endpoint_error_degrees');
   if v:errors[source].extend([v['left'],v['right']])
  for i in range(len(p)):
   for j in range(i+1,len(p)):
    if circular_iou(CircularInterval.from_record(p[i]),CircularInterval.from_record(p[j]))>=.5:count['pairs_iou_ge_0.5']+=1
 groups[method]={'counts':dict(count),'mean_endpoint_error_degrees_among_matches':{k:sum(v)/len(v) for k,v in errors.items() if v}}
write_json_atomic(out/'frozen_evaluation_retrospective.json',{'status':'retrospective_not_for_tuning','source_sha256':content_hash(old),'groups':groups,'caveat':'matched endpoint error is conditional on matching; raw annotations unreviewed'})
print(json.dumps({'status':'complete','baseline':baseline['workpoints'],'fused_dev':full['workpoints'],'groups':groups},ensure_ascii=False),flush=True)
