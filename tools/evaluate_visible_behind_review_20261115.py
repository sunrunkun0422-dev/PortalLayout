#!/usr/bin/env python3
"""Evaluate independently reviewed scene visibility on frozen predictions."""
import argparse,collections,json,pathlib
from portallayout.opening_benchmark.adapters import probability_candidates
from portallayout.opening_benchmark.circular import CircularInterval,overlap_length
from portallayout.opening_benchmark.controlled_v2 import controlled_candidates
from portallayout.opening_benchmark.metrics import instance_assignment
from portallayout.utils.room_feature_cache import content_hash,write_json_atomic

def load(path):
 rows=[json.loads(s) for s in open(path) if s.strip()];m={x['pano_id']:x for x in rows}
 if len(m)!=len(rows):raise ValueError('duplicate pano identity: '+str(path))
 return m

def main():
 p=argparse.ArgumentParser();p.add_argument('--reviews',required=True);p.add_argument('--review-manifest',required=True);p.add_argument('--prediction-dir',required=True);p.add_argument('--workpoints-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--budget',choices=('equal_C','high_recall'),default='equal_C');p.add_argument('--role',choices=('holdout','development'),default='holdout');a=p.parse_args()
 manifest=json.load(open(a.review_manifest));allowed={x['pano_id']:x for x in manifest['entries'] if x['role']==a.role};review=load(a.reviews)
 if not set(review)<=set(x['pano_id'] for x in manifest['entries']):raise ValueError('reviews contain unknown images')
 review={k:v for k,v in review.items() if k in allowed};positives={};statuses=collections.Counter()
 for uid,r in review.items():
  if not r.get('reviewer') or not r.get('reviewed_at'):raise ValueError('reviewer and reviewed_at required')
  known={x['instance_id']:x for x in allowed[uid]['instances']};seen=set();pos=[]
  for i,x in enumerate(r['items']):
   state=x.get('behind','unknown');valid=x.get('status','unknown');statuses[(state,valid)]+=1
   if state not in ('visible','partial','not_visible','unknown') or valid not in ('confirmed','rejected','unknown'):raise ValueError('invalid review state')
   if x.get('added'):
    ident=uid+'#review_added:'+str(i)
   else:
    ident=x.get('instance_id')
    if ident not in known or ident in seen:raise ValueError('unknown or duplicate original instance')
    if x['category']!=known[ident]['category']:raise ValueError('category differs from original; record correction explicitly as addition')
    seen.add(ident)
   if x['category'] not in ('door','opening'):raise ValueError('invalid category')
   iv=CircularInterval(float(x['u_start']),float(x['u_end']))
   if state=='visible' and valid=='confirmed':pos.append({'instance_id':ident,'category':x['category'],**iv.as_dict()})
  positives[uid]=pos
 directory=pathlib.Path(a.prediction_dir);out=pathlib.Path(a.output)
 if out.exists():raise ValueError('refusing to overwrite review evaluation')
 results={}
 for path in sorted(directory.glob('*.jsonl')):
  method=path.stem;data=load(path);wp=None
  if method not in ('C','B','D'):
   w=pathlib.Path(a.workpoints_dir)/(method+'.json')
   if not w.exists():results[method]={'status':'workpoint_missing'};continue
   work=json.load(open(w));wp=work.get('workpoints',{}).get(a.budget,{})
   if wp.get('status')!='selected':results[method]={'status':'workpoint_infeasible'};continue
   if work.get('checkpoint_sha256') and any(x.get('checkpoint_sha256')!=work['checkpoint_sha256'] for x in data.values() if x['status'] in ('ok','no_candidates')):raise ValueError('checkpoint mismatch '+method)
  total=collections.Counter();per=[]
  for uid,gt in positives.items():
   row=data.get(uid,{'status':'prediction_missing'});state=row['status'];total['status_'+state]+=1
   if state not in ('ok','no_candidates'):continue
   if method in ('C','D'):cand=row.get('candidates',[])
   elif method=='B':cand=probability_candidates(row['probability'],.85,2)[0]
   else:cand=controlled_candidates(row['probability'],row.get('center_probability'),row.get('width'),row.get('offset'),wp['dense_threshold'],wp['center_threshold'],wp['nms_iou'])['candidates']
   truth=[g for g in gt if method!='D' or g['category']=='door'];matches=instance_assignment(truth,cand,.5);by_id={x['instance_id']:x for x in truth};by_c={x['candidate_id']:x for x in cand};complete=sum(overlap_length(CircularInterval.from_record(by_id[m['instance_id']]),CircularInterval.from_record(by_c[m['candidate_id']]))/CircularInterval.from_record(by_id[m['instance_id']]).width >= .9 for m in matches)
   total.update(available_images=1,visible_positive=len(truth),matched=len(matches),matched_horizontal_coverage_ge_90=complete)
   per.append({'pano_id':uid,'visible_positive':len(truth),'matches':matches,'matched_horizontal_coverage_ge_90':complete})
  denom=total['visible_positive'];results[method]={'status':'complete' if denom else 'no_confirmed_visible_positive','counts':dict(total),'recall':total['matched']/denom if denom else None,'horizontal_coverage_ge_90_recall':total['matched_horizontal_coverage_ge_90']/denom if denom else None,'per_image':per,'prediction_sha256':content_hash(path)}
 out.parent.mkdir(parents=True,exist_ok=True);write_json_atomic(out,{'schema_version':'controlled-opening.visible-behind-eval.v1','reviewer_scope':'human confirmed on blind sampled images; unknown never negative','role':a.role,'budget':a.budget,'reviewed_images':len(review),'review_states':{str(k):v for k,v in statuses.items()},'review_sha256':content_hash(a.reviews),'manifest_sha256':content_hash(a.review_manifest),'results':results,'limitations':['positive-only recall; not precision','1D horizontal coverage is not complete 2D aperture or cross-room reconstruction','sample and old house exposure limit generalization']});print(json.dumps({'status':'complete','reviewed_images':len(review),'results':{k:{x:y for x,y in v.items() if x!='per_image'} for k,v in results.items()}},ensure_ascii=False))
if __name__=='__main__':main()
