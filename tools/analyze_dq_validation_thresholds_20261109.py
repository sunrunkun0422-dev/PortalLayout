#!/usr/bin/env python
"""Investigate confidence threshold without changing the test workpoint."""
import collections, hashlib, json
from pathlib import Path
from portallayout.opening_benchmark.adapters import dq_candidates
from portallayout.opening_benchmark.metrics import instance_assignment
root=Path('outputs/opening_recall_comparison_20261108/dq_validation_diagnostic_20261109')
labels=Path('outputs/opening_recall_comparison_20261108/dq_subset_seed123_3000_20261109/selection.labels.jsonl')
pred_file=root/'predictions_threshold_005.jsonl';p50=root/'predictions_threshold_050.jsonl';out=root/'threshold_investigation.json'
if out.exists():raise ValueError('refusing overwrite')
gt=[json.loads(x) for x in labels.open() if x.strip()]; preds=[json.loads(x) for x in pred_file.open() if x.strip()];ref=[json.loads(x) for x in p50.open() if x.strip()]
if len(gt)!=500 or len(preds)!=500:raise ValueError('expected 500 selection images')
lookup={x['pano_id']:x for x in preds}; reference={x['pano_id']:x for x in ref}
if len(lookup)!=500 or set(lookup)!={x['pano_id'] for x in gt} or set(reference)!=set(lookup):raise ValueError('manifest mismatch')
rows=[]
for threshold in [.05,.10,.15,.20,.25,.30,.35,.40,.45,.50,.60,.70]:
 c=collections.Counter(); disagreements=0
 for row in gt:
  p=lookup[row['pano_id']];doors=[i for i in row['instances'] if i['category']=='door']; c['gt_all']+=len(doors)
  if p['status']=='conversion_failed':
   peaks=[v for v in p['raw_peaks'] if v['score']>=threshold]
   try:candidates=dq_candidates(peaks); status='ok' if candidates else 'no_candidates'
   except ValueError:status='conversion_failed';candidates=[]
  elif p['status'] in ('ok','no_candidates'):
   candidates=[v for v in p['candidates'] if v['score']>=threshold];status='ok' if candidates else 'no_candidates'
  else:status=p['status'];candidates=[]
  c['status_'+status]+=1
  if threshold==.5:
   r=reference[row['pano_id']]
   if status != r['status'] or sorted((round(x['u_start'],9),round(x['u_end'],9),round(x['score'],9)) for x in candidates)!=sorted((round(x['u_start'],9),round(x['u_end'],9),round(x['score'],9)) for x in r.get('candidates',[])): disagreements+=1
  if status not in ('ok','no_candidates'):c['unavailable_gt']+=len(doors);continue
  matches=instance_assignment(doors,candidates,.5);c['available_images']+=1;c['gt_available']+=len(doors);c['hits']+=len(matches);c['candidate_count']+=len(candidates);c['unmatched_candidates']+=len(candidates)-len(matches)
 def div(a,b):return a/b if b else None
 rows.append({'threshold':threshold,'counts':dict(c),'recall_available':div(c['hits'],c['gt_available']),'recall_lower_assuming_failed_missed':div(c['hits'],c['gt_all']),'precision_proxy':div(c['hits'],c['candidate_count']),'candidates_per_available_image':div(c['candidate_count'],c['available_images']),'threshold_050_prediction_mismatches':disagreements if threshold==.5 else None})
report={'schema_version':'opening-benchmark.dq-threshold-investigation.v1','scope':'exploratory selection set only, model selection and threshold analysis on same data','label':'unreviewed ZInD raw doors','assignment':'1d circular IoU >=0.5, one-to-one','note':'not calibrated, no test data, conversion failures retained; not paper 2D metric','source_sha256':{'low_threshold_predictions':hashlib.sha256(pred_file.read_bytes()).hexdigest(),'labels':hashlib.sha256(labels.read_bytes()).hexdigest()},'rows':rows};out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(rows,ensure_ascii=False,indent=2))
