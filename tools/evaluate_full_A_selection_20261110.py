#!/usr/bin/env python
"""Select new A candidate workpoint on the frozen selection-only budget."""
import collections,json,pathlib
from portallayout.opening_benchmark.adapters import probability_candidates
from portallayout.opening_benchmark.metrics import instance_assignment
from portallayout.utils.room_feature_cache import content_hash,write_json_atomic
base=pathlib.Path('outputs/opening_recall_comparison_20261108');root=base/'opening_A_full_training_20261110';comp=base/'comparison_selection_20261110';summary=json.loads((comp/'summary.json').read_text());old_matches=json.loads((comp/'A_selected_matches.json').read_text())['0.5'];baseline_ids={r['pano_id'] for r in old_matches['per_image']};load=lambda p:{r['pano_id']:r for r in (json.loads(x) for x in p.open() if x.strip())}
labels=load(base/'opening_A_full_training_20261110/selection.labels.jsonl');new=load(root/'new_A_validation_probabilities.jsonl');old=load(comp/'A_probability.jsonl');c=load(comp/'C.jsonl');common=sorted(uid for uid in baseline_ids if uid in new and new[uid]['status'] in ('ok','no_candidates'))
if not common:raise ValueError('no comparable new predictions')
budget=sum(len(c[u]['candidates']) for u in common)/len(common)
def run(source,threshold,iou,include_rows=False):
 counts=collections.Counter();per=[]
 for uid in common:
  pred=(c[uid]['candidates'] if source=='C' else probability_candidates((new if source=='new_A' else old)[uid]['probability'],threshold,2,None)[0]);gt=[x for x in labels[uid]['instances'] if x['category'] in ('door','opening')];matches=instance_assignment(gt,pred,iou);hits=collections.Counter(x['gt_category'] for x in matches);tot=collections.Counter(x['category'] for x in gt);counts.update({'images':1,'candidates':len(pred),'door_gt':tot['door'],'door_tp':hits['door'],'opening_gt':tot['opening'],'opening_tp':hits['opening'],'unmatched':len(pred)-len(matches)})
  if include_rows:per.append({'pano_id':uid,'house_id':labels[uid]['house_id'],'matches':matches,'candidates':pred,'door_gt':tot['door'],'opening_gt':tot['opening']})
 r=dict(source=source,threshold=threshold,iou=iou,images=counts['images'],door_tp=counts['door_tp'],door_gt=counts['door_gt'],door_recall=counts['door_tp']/counts['door_gt'] if counts['door_gt'] else None,opening_tp=counts['opening_tp'],opening_gt=counts['opening_gt'],opening_recall=counts['opening_tp']/counts['opening_gt'] if counts['opening_gt'] else None,candidates=counts['candidates'],candidates_per_image=counts['candidates']/counts['images'],unmatched=counts['unmatched'])
 if include_rows:r['per_image']=per
 return r
sweep=[run('new_A',t,.5) for t in summary['threshold_grid']];feasible=[r for r in sweep if r['candidates_per_image']<=budget+1e-12]
choice=min(feasible,key=lambda r:(-r['door_recall'],r['candidates_per_image'],-r['threshold'])) if feasible else min(sweep,key=lambda r:(abs(r['candidates_per_image']-budget),-r['door_recall']))
old_t=summary['selected']['A']['result']['threshold'];report={'schema_version':'opening-benchmark.raw-head-selection.v1','status':'selected' if feasible else 'closest_no_feasible','scope':'selection only; labels unreviewed; used in training selection','images':len(common),'original_common_images':len(baseline_ids),'budget_source':'SALVe candidate count on same images','budget':budget,'min_width_tokens':2,'max_candidates':None,'threshold_grid':summary['threshold_grid'],'new_A_threshold':choice['threshold'],'budget_difference':choice['candidates_per_image']-budget,'new_A':{str(t):run('new_A',choice['threshold'],t,True) for t in (.5,.7)},'old_A':{str(t):run('old_A',old_t,t,True) for t in (.5,.7)},'C':{str(t):run('C',None,t,True) for t in (.5,.7)},'sweep':sweep,'checkpoint_sha256':content_hash(root/'train'/'best.pt'),'comparison_sha256':content_hash(comp/'summary.json'),'unverified_exposure':True}
out=root/'new_A_selection_report.json'
if out.exists():
 if json.loads(out.read_text())!=report:raise ValueError('selection report differs')
else:write_json_atomic(out,report)
print(json.dumps({'status':report['status'],'images':len(common),'budget':budget,'threshold':choice['threshold'],'new_A_door_recall':choice['door_recall']}))
