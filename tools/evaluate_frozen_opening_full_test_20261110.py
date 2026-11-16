#!/usr/bin/env python
"""One offline comparison on frozen test views and frozen workpoints."""
import collections,json,pathlib
from portallayout.opening_benchmark.adapters import probability_candidates
from portallayout.opening_benchmark.metrics import instance_assignment
from portallayout.utils.room_feature_cache import content_hash,write_json_atomic
base=pathlib.Path('outputs/opening_recall_comparison_20261108');root=base/'frozen_test_full_500_20261110';manifest=json.loads((root/'manifest.json').read_text());out=root/'evaluation.json'
if out.exists():raise ValueError('frozen test already evaluated; retain existing report')
def load(path):
 rows=[json.loads(x) for x in path.open() if x.strip()];d={r['pano_id']:r for r in rows}
 if len(d)!=len(rows):raise ValueError('duplicate identities')
 return d
labels=load(root/'labels.raw.jsonl');files={'A_old':root/'A_old_probability.jsonl','A_new':root/'A_new_probability.jsonl','B':root/'B_probability.jsonl','C':root/'C.jsonl','D':root/'D.jsonl'};preds={k:load(v) for k,v in files.items()};ids=set(labels)
if len(ids)!=500 or any(set(x)!=ids for x in preds.values()):raise ValueError('frozen test identity mismatch')
if content_hash(root/'labels.raw.jsonl')!=manifest['outputs_sha256']['labels.raw.jsonl']:raise ValueError('test labels changed')
def available(method,r):return r['status']=='ok' if method in ('A_old','B') else r['status'] in ('ok','no_candidates')
common=sorted(uid for uid in ids if all(available(m,v[uid]) for m,v in preds.items()))
if not common:raise ValueError('no common test images')
def get_candidates(method,row):
 if method in ('A_old','A_new','B'):
  return probability_candidates(row['probability'],manifest['workpoints'][method],2,None)
 return row['candidates'],[]
results={}
for method in files:
 results[method]={}
 for iou in (.5,.7):
  c=collections.Counter();per=[]
  for uid in common:
   row=labels[uid];items,dropped=get_candidates(method,preds[method][uid]);gt=[x for x in row['instances'] if x['category'] in (('door',) if method=='D' else ('door','opening'))];matches=instance_assignment(gt,items,iou);hits=collections.Counter(x['gt_category'] for x in matches);tot=collections.Counter(x['category'] for x in gt);c.update({'images':1,'door_gt':tot['door'],'door_tp':hits['door'],'opening_gt':tot['opening'],'opening_tp':hits['opening'],'candidates':len(items),'unmatched_candidates':len(items)-len(matches),'dropped_candidates':len(dropped)});per.append({'pano_id':uid,'house_id':row['house_id'],'door_gt':tot['door'],'opening_gt':tot['opening'],'matches':matches,'candidates':items,'dropped_candidates':dropped})
  div=lambda a,b:a/b if b else None
  results[method][str(iou)]={'images':c['images'],'house_count':len({labels[u]['house_id'] for u in common}),'door_gt':c['door_gt'],'door_tp':c['door_tp'],'door_recall':div(c['door_tp'],c['door_gt']),'opening_gt':None if method=='D' else c['opening_gt'],'opening_tp':None if method=='D' else c['opening_tp'],'opening_recall':None if method=='D' else div(c['opening_tp'],c['opening_gt']),'joint_recall':None if method=='D' else div(c['door_tp']+c['opening_tp'],c['door_gt']+c['opening_gt']),'candidates':c['candidates'],'candidates_per_image':div(c['candidates'],c['images']),'unmatched_candidates':c['unmatched_candidates'],'dropped_candidates':c['dropped_candidates'],'per_image':per}
report={'schema_version':'opening-benchmark.frozen-test-evaluation.v1','status':'complete_raw_unreviewed_exposure_unknown','manifest_sha256':content_hash(root/'manifest.json'),'method_prediction_sha256':{k:content_hash(v) for k,v in files.items()},'requested_images':500,'common_images':len(common),'coverage':{k:dict(collections.Counter(x['status'] for x in v.values())) for k,v in preds.items()},'workpoints':manifest['workpoints'],'metric':'class-agnostic circular 1D IoU one-to-one, raw unreviewed projected ZInD GT','limitations':['test-house freshness and historical pretrained exposure unknown','raw labels unreviewed and may omit instances','not paper 2D AP','candidate scores for SALVe unavailable','methods have distinct models and training history'],'results':results}
write_json_atomic(out,report);print(json.dumps({'status':report['status'],'common_images':len(common),'coverage':report['coverage'],'results':{k:{'door_recall':v['0.5']['door_recall'],'door_tp':v['0.5']['door_tp'],'door_gt':v['0.5']['door_gt']} for k,v in results.items()}},ensure_ascii=False))
