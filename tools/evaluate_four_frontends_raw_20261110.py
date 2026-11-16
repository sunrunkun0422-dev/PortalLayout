#!/usr/bin/env python
"""Fixed-composition exploratory comparison on original projected ZInD labels."""
import collections, hashlib, json, math, pathlib
from portallayout.opening_benchmark.adapters import probability_candidates
from portallayout.opening_benchmark.metrics import instance_assignment
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic
root=pathlib.Path('outputs/opening_recall_comparison_20261108/comparison_selection_20261110')
labels_path=pathlib.Path('outputs/opening_recall_comparison_20261108/dq_subset_seed123_20000_20261109/selection.labels.jsonl')
files={'A':root/'A_probability.jsonl','B':root/'B_probability.jsonl','C':root/'C.jsonl','D':root/'D_peaks005.jsonl','D3':pathlib.Path('outputs/opening_recall_comparison_20261108/dq_validation_diagnostic_20261109/predictions_threshold_005.jsonl')}
def load(path):
 rows=[json.loads(x) for x in path.open() if x.strip()];d={r['pano_id']:r for r in rows}
 if len(rows)!=len(d):raise ValueError('duplicate image')
 return d
labels=load(labels_path);preds={k:load(v) for k,v in files.items()};ids=set(labels)
if len(ids)!=500 or any(set(p)!=ids for p in preds.values()):raise ValueError('input mismatch')
if any(x.get('label_source')!='zind_layout_raw_projected_not_human_verified' or x.get('source_issues') for x in labels.values()):raise ValueError('unexpected label source')
def available(method,r):return r['status']=='ok' if method in ('A','B') else r['status'] in ('ok','no_candidates')
common=sorted(uid for uid in ids if all(available(method,rows[uid]) for method,rows in preds.items()))
if not common:raise ValueError('no common images')
def candidates(method,r,threshold):
 if method in ('A','B'):return probability_candidates(r['probability'],threshold,2,None)[0]
 if method=='C':return r['candidates']
 return [v for v in r['candidates'] if v['score']>=threshold]
def evaluate(method,threshold,iou,with_rows=False):
 c=collections.Counter();per=[]
 for uid in common:
  label=labels[uid];p=candidates(method,preds[method][uid],threshold);gt=[i for i in label['instances'] if i['category'] in (('door',) if method in ('D','D3') else ('door','opening'))]; matches=instance_assignment(gt,p,iou); hits=collections.Counter(m['gt_category'] for m in matches);targets=collections.Counter(x['category'] for x in gt); c.update({'images':1,'candidates':len(p),'unmatched_candidates':len(p)-len(matches),'door_gt':targets['door'],'door_tp':hits['door'],'opening_gt':targets['opening'],'opening_tp':hits['opening']})
  if with_rows:per.append({'pano_id':uid,'house_id':label['house_id'],'gt_door':targets['door'],'gt_opening':targets['opening'],'matches':matches,'candidate_count':len(p),'unmatched_candidates':len(p)-len(matches),'candidates':p})
 def div(a,b):return a/b if b else None
 result={'method':method,'threshold':threshold if method!='C' else None,'iou':iou,'images':c['images'],'door_gt':c['door_gt'],'door_tp':c['door_tp'],'door_recall':div(c['door_tp'],c['door_gt']),'opening_gt':None if method in ('D','D3') else c['opening_gt'],'opening_tp':None if method in ('D','D3') else c['opening_tp'],'opening_recall':None if method in ('D','D3') else div(c['opening_tp'],c['opening_gt']),'joint_recall':None if method in ('D','D3') else div(c['door_tp']+c['opening_tp'],c['door_gt']+c['opening_gt']),'candidate_count':c['candidates'],'candidates_per_image':div(c['candidates'],c['images']),'unmatched_candidates':c['unmatched_candidates']}
 if with_rows:result['per_image']=per
 return result
budget=evaluate('C',None,.5)['candidates_per_image'];thresholds=[i/100 for i in range(5,100,5)];sweeps={m:[evaluate(m,t,.5) for t in thresholds] for m in ('A','B','D','D3')};selected={}
for method,rows in sweeps.items():
 feasible=[r for r in rows if r['candidates_per_image']<=budget+1e-12]
 if not feasible: selected[method]={'status':'no_feasible_workpoint','closest':min(rows,key=lambda r:(abs(r['candidates_per_image']-budget),-r['door_recall']))}
 else:selected[method]={'status':'selected','result':min(feasible,key=lambda r:(-r['door_recall'],r['candidates_per_image'],-r['threshold']))}
selected['C']={'status':'fixed','result':evaluate('C',None,.5)}
summary={'schema_version':'opening-benchmark.raw-four-comparison.v1','role':'selection exploratory; not independent test','labels':'unreviewed ZInD projected door/opening; class-agnostic joint assignment for A/B/C','gt_enters_inference':False,'min_width_tokens_ab':2,'max_candidates':None,'threshold_grid':thresholds,'iou_thresholds':[.5,.7],'input_images':500,'common_images':len(common),'common_rule':'all methods including D3 available at minimum threshold .05, with SALVe conversion success','common_pano_ids_sha256':hashlib.sha256(('\n'.join(common)+'\n').encode()).hexdigest(),'common_houses':len({labels[x]['house_id'] for x in common}),'coverage':{m:dict(collections.Counter(x['status'] for x in v.values())) for m,v in preds.items()},'source_sha256':{'labels':content_hash(labels_path),**{m:content_hash(p) for m,p in files.items()}},'C_candidate_budget':budget,'selected':selected,'sweeps':sweeps,'caveats':['ZInD raw labels not independently reviewed; unmatched candidate counts are proxies','selection set was used for model selection, not independent test','B is a historic joint model with predicted depth, not a visual-only ablation','C native candidate scores unavailable','historical model training exposure and SALVe pretraining exposure unknown']}
if (root/'summary.json').exists():raise ValueError('refusing overwrite')
for method,choice in selected.items():
 if choice['status'] not in ('fixed','selected'):continue
 t=None if method=='C' else choice['result']['threshold'];results={str(iou):evaluate(method,t,iou,with_rows=True) for iou in (.5,.7)}
 (root/(method+'_selected_matches.json')).write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
 summary['selected'][method]['iou_070']={k:v for k,v in results['0.7'].items() if k!='per_image'}
write_json_atomic(root/'summary.json',summary)
print(json.dumps({'common_images':len(common),'budget':budget,'coverage':summary['coverage'],'selected':summary['selected']},ensure_ascii=False,indent=2))
