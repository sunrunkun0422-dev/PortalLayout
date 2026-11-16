#!/usr/bin/env python
"""Offline 1D proxy against unreviewed ZInD door annotations; not paper AP."""
import collections, hashlib, json, pathlib, statistics
from portallayout.opening_benchmark.metrics import instance_assignment
root=pathlib.Path('outputs/opening_recall_comparison_20261108/dq_validation_diagnostic_20261109')
label_file=pathlib.Path('outputs/opening_recall_comparison_20261108/dq_subset_seed123_3000_20261109/selection.labels.jsonl')
pred_file=root/'predictions_threshold_050.jsonl'
output=root/'summary_1d_iou050.json'
if output.exists(): raise ValueError('refusing to overwrite diagnostic')
labels=[json.loads(x) for x in label_file.open() if x.strip()];preds=[json.loads(x) for x in pred_file.open() if x.strip()]
lookup={x['pano_id']:x for x in preds}
if len(labels)!=500 or len(preds)!=500 or len(lookup)!=500 or set(lookup)!={x['pano_id'] for x in labels}:raise ValueError('manifest identity mismatch')
counts=collections.Counter();rows=[]
for row in labels:
 pred=lookup[row['pano_id']]; gt=[x for x in row['instances'] if x['category']=='door'];counts['all_gt']+=len(gt);counts['all_images']+=1;counts['status_'+pred['status']]+=1
 if pred['status'] not in ('ok','no_candidates'):
  counts['unavailable_gt']+=len(gt);rows.append({'pano_id':row['pano_id'],'house_id':row['house_id'],'status':pred['status'],'gt_doors':len(gt),'error':pred.get('error')});continue
 matches=instance_assignment(gt,pred['candidates'],0.5);tp=len(matches);fn=len(gt)-tp;fp=len(pred['candidates'])-tp
 counts.update({'available_images':1,'available_gt':len(gt),'tp':tp,'fn':fn,'unmatched_predictions':fp,'candidates':len(pred['candidates'])})
 rows.append({'pano_id':row['pano_id'],'house_id':row['house_id'],'status':pred['status'],'gt_doors':len(gt),'tp':tp,'fn':fn,'unmatched_predictions':fp,'candidate_count':len(pred['candidates']),'matches':matches})
r=lambda a,b: a/b if b else None
report={'schema_version':'opening-benchmark.dq-raw-1d-diagnostic.v1','role':'selection model-selection set, not independent test','experiment':'adapted DQ, epoch-9 best selection loss checkpoint','candidate_score_threshold':0.5,'candidate_threshold_note':'fixed untuned exploratory threshold, not a selected deployment workpoint','iou':'circular one-dimensional horizontal interval IoU >= 0.5, per-image maximum-cardinality one-to-one assignment','gt':'ZInD projected raw door instances; unreviewed, visibility unknown, potential missing annotations','counts':dict(counts),'recall_among_available':r(counts['tp'],counts['available_gt']),'precision_proxy_among_available':r(counts['tp'],counts['tp']+counts['unmatched_predictions']),'candidates_per_available_image':r(counts['candidates'],counts['available_images']),'failure_aware_recall_bounds_all_gt':[r(counts['tp'],counts['all_gt']),r(counts['tp']+counts['unavailable_gt'],counts['all_gt'])],'limitations':['selection data was used for best epoch selection, so metrics are not independent generalization estimates','original annotations not independently checked for completeness or visibility; precision and recall are proxies','1D horizontal IoU differs from paper 2D projected door-mask IoU; not directly comparable','failed conversions/inference are excluded from available recall; full-denominator bounds shown','threshold has not been calibrated'], 'artifacts_sha256':{'labels':hashlib.sha256(label_file.read_bytes()).hexdigest(),'predictions':hashlib.sha256(pred_file.read_bytes()).hexdigest()},'per_image':rows}
output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='per_image'},ensure_ascii=False,indent=2))
