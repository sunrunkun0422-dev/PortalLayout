#!/usr/bin/env python3
"""Contract-bound resumable orchestration for opening ablations."""
import collections,datetime,hashlib,json,os,pathlib,random,re,statistics,subprocess,sys,traceback
from portallayout.utils.room_feature_cache import content_hash,write_json_atomic
from portallayout.opening_benchmark.controlled_v2 import select_workpoints,controlled_candidates
from portallayout.opening_benchmark.metrics import instance_assignment
from portallayout.opening_benchmark.circular import CircularInterval

BASE=pathlib.Path('outputs/opening_recall_comparison_20261108'); ROOT=BASE/'controlled_round_20261115'; PRIOR=BASE/'opening_A_full_training_20261110'; ORIG=BASE/'fused_A_20261110'; REC=BASE/'fused_A_20261111_recovery';PY=sys.executable
RAW='/home/feixia/pythonProject/AAAsrk/zind/data'; SALVE='/home/feixia/pythonProject/AAAsrk/salve/data/ZInD_HorizonNet_predictions/horizon_net'

def rows(p):
 with open(p) as f:arr=[json.loads(x) for x in f if x.strip()]
 d={x['pano_id']:x for x in arr}
 if len(d)!=len(arr):raise ValueError('duplicate identities: '+str(p))
 return d

def status(state,phase,**extra):
 write_json_atomic(ROOT/'pipeline_status.json',{'status':state,'phase':phase,'updated_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**extra});print('PIPELINE',state,phase,extra,flush=True)

def call(args,allow_cache_failure=False):
 print('RUN',json.dumps(list(map(str,args)),ensure_ascii=False),flush=True)
 r=subprocess.run(list(map(str,args)))
 if r.returncode:
  if allow_cache_failure:
   info=json.loads((ROOT/'holdout/cache2d/status.json').read_text()) if (ROOT/'holdout/cache2d/status.json').exists() else {}
   if info.get('status')=='complete_with_failures' and (ROOT/'holdout/cache2d/index.json').is_file():return
  raise RuntimeError('command failed: '+str(r.returncode))

def snapshot_contract():
 files=[pathlib.Path(x) for x in ['tools/run_controlled_openings_20261115.py','tools/train_controlled_openings_20261115.py','tools/diagnose_controlled_openings_20261115.py','tools/audit_controlled_splits_20261115.py','tools/freeze_controlled_input_inventory_20261115.py','tools/predict_fused_openings_20261110.py','tools/cache_raw_opening_features_20261110.py','tools/cache_fused_opening_features_20261110.py','tools/predict_legacy_opening_comparison_20261110.py','tools/opening_benchmark.py','portallayout/opening_benchmark/controlled_v2.py','portallayout/opening_benchmark/fused_model.py','portallayout/opening_benchmark/fused_training.py','portallayout/opening_benchmark/fused_inference.py','portallayout/opening_benchmark/adapters.py','portallayout/opening_benchmark/metrics.py','portallayout/opening_benchmark/model.py','portallayout/opening_benchmark/circular.py','portallayout/opening_benchmark/dq_training.py','portallayout/opening_benchmark/dq.py','portallayout/opening_benchmark/features.py','portallayout/opening_benchmark/data.py','portallayout/opening_benchmark/io.py','portallayout/engine/single_view_prediction.py','portallayout/models/bi_layout.py','portallayout/models/cross_scene_matcher.py','portallayout/models/opening_representation.py','portallayout/utils/room_feature_cache.py','configs/layout/zind_all.yaml']]
 inputs=[PRIOR/'fit.labels.jsonl',PRIOR/'selection.labels.jsonl',PRIOR/'source_summary.json',PRIOR/'train/training_report.json',PRIOR/'cache/index.json',PRIOR/'train/best.pt',PRIOR/'new_A_validation_probabilities.jsonl',ORIG/'cache2d/index.json',BASE/'comparison_selection_20261110/C.jsonl',ORIG/'frozen_splits/manifest.json',ORIG/'frozen_splits/calibration.inputs.jsonl',ORIG/'frozen_splits/calibration.labels.raw.jsonl',REC/'calibration/cache1d/index.json',REC/'calibration/cache2d/index.json',REC/'calibration/predictions/C.jsonl',REC/'calibration/predictions/A_initial.jsonl',ROOT/'holdout/manifest.json',ROOT/'holdout/source_inventory.json',ROOT/'holdout/inputs.jsonl',ROOT/'holdout/labels.raw.jsonl',ROOT/'blind_review/manifest.json',ROOT/'split_audit.json',ROOT/'preflight/result.json',ROOT/'preflight/E1_workers8_v2/contract.json',ROOT/'diagnostics/baseline_selection.json',ROOT/'diagnostics/fused_development_independent_thresholds.json',BASE/'comparison_selection_20261110/summary.json',BASE/'dq_source/HorizonNet.py',BASE/'dq_subset_train_seed123_20000_20261109/best.pt',pathlib.Path('checkpoints/Bi_Layout_Net/zind_all/zind_all_best_model.pkl'),pathlib.Path('checkpoints/End_To_End/zind_observable_v1/best1_balanced_seed123_20260910/best.pt')]
 # All sources must exist before the contract is established.
 return {'schema_version':'controlled-opening.pipeline.v1','source_sha256':{str(p):content_hash(p) for p in files+inputs},'settings':{'train_images':54033,'selection_images':500,'device':'cuda:0','batch_size':16,'workers':8,'prefetch_factor':1,'cpu_threads':12,'lr':.0003,'optimizer':'Adam','min_epochs':10,'max_epochs':20,'patience':3,'screen_seed':123,'confirm_seeds':[456,789],'ground_truth':'raw_zind_door_opening_unreviewed'},'selection':'per-epoch selection recall with candidate budget; independent density/center thresholds; no forced cap','exposure':'prior test houses previously accessed; historical backbone and C pretraining exposure unknown'}

def verify_contract():
 p=ROOT/'pipeline_contract.json';current=snapshot_contract()
 source=json.loads((PRIOR/'source_summary.json').read_text())
 if source['roles']['fit']['images']!=54033 or source['roles']['selection']['images']!=500:raise ValueError('unexpected training or selection size')
 if current['source_sha256'][str(PRIOR/'fit.labels.jsonl')]!=source['roles']['fit']['labels_sha256'] or current['source_sha256'][str(PRIOR/'selection.labels.jsonl')]!=source['roles']['selection']['labels_sha256']:raise ValueError('training source labels differ')
 hm=json.loads((ROOT/'holdout/manifest.json').read_text())
 for name,digest in hm['outputs_sha256'].items():
  if content_hash(ROOT/'holdout'/name)!=digest:raise ValueError('holdout artifact changed: '+name)
 info=json.loads((PRIOR/'train/training_report.json').read_text());fit=set(info['training_house_ids']);selection=set(info['selection_house_ids']);cal=set(json.loads((ORIG/'frozen_splits/manifest.json').read_text())['groups']['calibration']['house_ids']);held={x['house_id'] for x in rows(ROOT/'holdout/labels.raw.jsonl').values()}
 if any((a&b) for a,b in ((fit,selection),(fit,cal),(fit,held),(selection,cal),(selection,held),(cal,held))):raise ValueError('house roles overlap')
 if json.loads((ROOT/'preflight/result.json').read_text())['status']!='passed':raise ValueError('resume preflight did not pass')
 eight=json.loads((ROOT/'preflight/E1_workers8_v2/contract.json').read_text())['settings']
 if eight['workers']!=8 or eight['prefetch_factor']!=1:raise ValueError('8-worker preflight missing')
 if p.exists():
  if json.loads(p.read_text())!=current:raise ValueError('pipeline contract or source hash changed; use new output directory')
 else:write_json_atomic(p,current)

def train(variant,seed):
 dest=ROOT/'training'/f'{variant}_seed{seed}';report=dest/'training_report.json'
 if report.exists() and json.loads(report.read_text()).get('status') in ('complete','early_stopped'):
  if not (dest/'last.pt').is_file() or not (dest/'best_loss.pt').is_file():raise ValueError('completed training lacks checkpoint')
  return
 args=[PY,'tools/train_controlled_openings_20261115.py','--train-labels',PRIOR/'fit.labels.jsonl','--selection-labels',PRIOR/'selection.labels.jsonl','--salve-predictions',BASE/'comparison_selection_20261110/C.jsonl','--one-d-index',PRIOR/'cache/index.json','--two-d-index',ORIG/'cache2d/index.json','--initial-head',PRIOR/'train/best.pt','--output',dest,'--variant',variant,'--device','cuda:0','--batch-size','16','--workers','8','--cpu-threads','12','--seed',seed,'--lr','.0003','--epochs','20','--min-epochs','10','--patience','3']
 if (dest/'last.pt').exists():args+=['--resume']
 call(args)

def best_selection(variant,seed):
 d=ROOT/'training'/f'{variant}_seed{seed}';r=json.loads((d/'training_report.json').read_text()); valid=[]
 for row in r['history']:
  x=row.get('workpoints',{}).get('equal_C',{})
  if x.get('status')=='selected' and x.get('joint_recall') is not None:valid.append((x['joint_recall'],-x['unmatched_per_image'],-x['candidates_per_image'],-row['epoch'],row))
 if not valid:return {'status':'infeasible'}
 row=max(valid)[-1];return {'status':'selected','epoch':row['epoch'],**row['workpoints']['equal_C']}

def gate():
 baseline=json.loads((ROOT/'diagnostics/baseline_selection.json').read_text())['workpoints']['equal_C'];records={}
 if baseline.get('status')!='selected' or baseline.get('narrow_recall') is None:raise ValueError('baseline selection unavailable')
 for v in ('E2','E3'):
  x=best_selection(v,123);okay=x.get('status')=='selected' and x.get('narrow_recall') is not None and x['joint_recall']>=baseline['joint_recall']+.01-1e-12 and x['narrow_recall']>=baseline['narrow_recall']-1e-12 and x['unmatched_per_image']<=baseline['unmatched_per_image']+1e-12
  records[v]={'passed':okay,'selection':x}
 candidates=[v for v in records if records[v]['passed']]
 winner=sorted(candidates,key=lambda v:(-records[v]['selection']['joint_recall'],records[v]['selection']['unmatched_per_image'],v))[0] if candidates else None
 obj={'status':'selected' if winner else 'no_candidate_passed','source':'seed 123 selection only; raw labels unreviewed','baseline':baseline,'candidates':records,'winner':winner,'limits':'joint improvement >= .01; narrow recall nondecreasing; unmatched per image nonincreasing; candidate count <= C'};write_json_atomic(ROOT/'gate.json',obj);return winner

def ensure_prediction(path,inputs,cmd):
 expected=rows(inputs)
 if path.exists():
  try:actual=rows(path)
  except (ValueError,json.JSONDecodeError):actual=None
  if actual is None or set(expected)!=set(actual):
   # Preserve interrupted output; non-resumable exporters start over safely.
   old_hash=content_hash(path);archive=path.with_name(path.name+'.incomplete.'+old_hash[:16])
   if archive.exists():raise ValueError('interrupted export archive already exists: '+str(archive))
   data=path.read_bytes();path.rename(archive)
   is_legacy=any(str(x).endswith('predict_legacy_opening_comparison_20261110.py') for x in cmd)
   if is_legacy and actual is not None and set(actual)<=set(expected):path.write_bytes(data)
   call(cmd)
 else:call(cmd)
 actual=rows(path)
 if set(expected)!=set(actual):raise ValueError('prediction export incomplete '+str(path))

def checkpoint(variant,seed):
 p=ROOT/'training'/f'{variant}_seed{seed}/best_recall.pt'
 return p if p.exists() else None

def predict_variant(group,variant,seed):
 cp=checkpoint(variant,seed)
 if cp is None:return None
 groupdir=(REC/'calibration') if group=='calibration' else (ROOT/'holdout')
 inputs=(ORIG/'frozen_splits/calibration.inputs.jsonl') if group=='calibration' else (ROOT/'holdout/inputs.jsonl')
 out=ROOT/'predictions'/group/f'{variant}_seed{seed}.jsonl';out.parent.mkdir(parents=True,exist_ok=True)
 cmd=[PY,'tools/predict_fused_openings_20261110.py','--inputs',inputs,'--one-d-index',groupdir/'cache1d/index.json','--two-d-index',groupdir/'cache2d/index.json','--checkpoint',cp,'--output',out,'--device','cuda:0'];ensure_prediction(out,inputs,cmd)
 expected_checkpoint=content_hash(cp)
 if any(r.get('checkpoint_sha256')!=expected_checkpoint for r in rows(out).values()):raise ValueError('prediction checkpoint changed: '+str(out))
 return out

def calibrate(variants):
 labels=rows(ORIG/'frozen_splits/calibration.labels.raw.jsonl');salve=rows(REC/'calibration/predictions/C.jsonl');original=rows(REC/'calibration/predictions/A_initial.jsonl')
 out=ROOT/'workpoints';out.mkdir(exist_ok=True)
 def frozen(dest,provenance,build):
  if dest.exists():
   existing=json.loads(dest.read_text())
   if any(existing.get(k)!=v for k,v in provenance.items()):raise ValueError('frozen calibration provenance changed: '+str(dest))
   return existing
  value=build();value.update(provenance);write_json_atomic(dest,value);return value
 baseline_prov={'checkpoint_sha256':content_hash(PRIOR/'train/best.pt'),'labels_sha256':content_hash(ORIG/'frozen_splits/calibration.labels.raw.jsonl'),'prediction_sha256':content_hash(REC/'calibration/predictions/A_initial.jsonl'),'salve_prediction_sha256':content_hash(REC/'calibration/predictions/C.jsonl')}
 frozen(out/'A_initial.json',baseline_prov,lambda:select_workpoints(labels,original,salve,'E1',return_scans=True))
 for v,seed in variants:
  dest=out/f'{v}_seed{seed}.json';cp=checkpoint(v,seed)
  if cp is None:
   provenance={'variant':v,'seed':seed,'checkpoint_sha256':None}
   frozen(dest,provenance,lambda:{'status':'no_budget_feasible_selection_checkpoint'});continue
  pred=predict_variant('calibration',v,seed);provenance={'variant':v,'seed':seed,'checkpoint_sha256':content_hash(cp),'prediction_sha256':content_hash(pred),'salve_prediction_sha256':content_hash(REC/'calibration/predictions/C.jsonl'),'labels_sha256':content_hash(ORIG/'frozen_splits/calibration.labels.raw.jsonl')}
  frozen(dest,provenance,lambda:select_workpoints(labels,rows(pred),salve,v,return_scans=True))

def prepare_review_development(variants):
 # The 60 images were fixed independently of model predictions.  Existing
 # calibration exports may contain 500 images; the blind evaluator selects
 # only reviewed identities. B and D are run on the 60-image subset.
 import shutil
 from portallayout.datasets.zind_floor_dataset import safe_path
 manifest=json.loads((ROOT/'blind_review/manifest.json').read_text());selected=[x['pano_id'] for x in manifest['entries'] if x['role']=='development'];full=rows(ORIG/'frozen_splits/calibration.inputs.jsonl')
 if len(selected)!=len(set(selected)) or not set(selected)<=set(full):raise ValueError('invalid blind development identities')
 cached={x['pano_id']:x for x in json.loads((REC/'calibration/cache1d/index.json').read_text())['items']}
 for uid in selected:
  if cached[uid].get('status')=='ok' and content_hash(safe_path(RAW,full[uid]['image_relative_path']))!=cached[uid]['image_sha256']:raise ValueError('blind development RGB differs from cached features: '+uid)
 data=''.join(json.dumps(full[u],ensure_ascii=False,separators=(',',':'))+'\n' for u in selected);inputs=ROOT/'blind_review/development.inputs.jsonl'
 if inputs.exists():
  if inputs.read_text()!=data:raise ValueError('blind development inputs changed')
 else:inputs.write_text(data)
 out=ROOT/'predictions/development';out.mkdir(parents=True,exist_ok=True)
 sources={'C':REC/'calibration/predictions/C.jsonl','A_initial':REC/'calibration/predictions/A_initial.jsonl'}
 for v,s in variants:
  source=ROOT/'predictions/calibration'/f'{v}_seed{s}.jsonl'
  if source.exists():sources[f'{v}_seed{s}']=source
 for name,src in sources.items():
  dst=out/(name+'.jsonl')
  if dst.exists():
   if content_hash(dst)!=content_hash(src):raise ValueError('blind review prediction differs: '+name)
  else:
   try:os.link(src,dst)
   except OSError:shutil.copyfile(src,dst)
 ensure_prediction(out/'B.jsonl',inputs,[PY,'tools/predict_legacy_opening_comparison_20261110.py','--method','B','--inputs',inputs,'--raw-root',RAW,'--output',out/'B.jsonl','--device','cuda:0'])
 ensure_prediction(out/'D.jsonl',inputs,[PY,'-m','portallayout','openings','benchmark','predict-dq','--inputs',inputs,'--raw-root',RAW,'--upstream-model',BASE/'dq_source/HorizonNet.py','--checkpoint',BASE/'dq_subset_train_seed123_20000_20261109/best.pt','--output',out/'D.jsonl','--threshold','.05','--device','cuda:0'])

def holdout_caches():
 d=ROOT/'holdout';inputs=d/'inputs.jsonl'
 if not (d/'cache1d/index.json').exists():call([PY,'tools/cache_raw_opening_features_20261110.py','--inputs',inputs,'--output',d/'cache1d','--raw-root',RAW,'--device','cuda:0'])
 if not (d/'cache2d/index.json').exists():call([PY,'tools/cache_fused_opening_features_20261110.py','--inputs',inputs,'--one-d-index',d/'cache1d/index.json','--output',d/'cache2d','--raw-root',RAW,'--device','cuda:0'],allow_cache_failure=True)

def holdout_predictions(variants):
 d=ROOT/'holdout';inputs=d/'inputs.jsonl';out=ROOT/'predictions/holdout';out.mkdir(parents=True,exist_ok=True)
 ensure_prediction(out/'C.jsonl',inputs,[PY,'-m','portallayout','openings','benchmark','salve','--inputs',inputs,'--prediction-root',SALVE,'--raw-root',RAW,'--output',out/'C.jsonl'])
 ensure_prediction(out/'A_initial.jsonl',inputs,[PY,'-m','portallayout','openings','benchmark','predict-head','--inputs',inputs,'--cache-index',d/'cache1d/index.json','--checkpoint',PRIOR/'train/best.pt','--output',out/'A_initial.jsonl','--threshold','.05','--device','cuda:0'])
 ensure_prediction(out/'B.jsonl',inputs,[PY,'tools/predict_legacy_opening_comparison_20261110.py','--method','B','--inputs',inputs,'--raw-root',RAW,'--output',out/'B.jsonl','--device','cuda:0'])
 ensure_prediction(out/'D.jsonl',inputs,[PY,'-m','portallayout','openings','benchmark','predict-dq','--inputs',inputs,'--raw-root',RAW,'--upstream-model',BASE/'dq_source/HorizonNet.py','--checkpoint',BASE/'dq_subset_train_seed123_20000_20261109/best.pt','--output',out/'D.jsonl','--threshold','.05','--device','cuda:0'])
 for variant,seed in variants:predict_variant('holdout',variant,seed)

def metric(labels,pred,ids,method,wp,iou):
 from portallayout.opening_benchmark.adapters import probability_candidates
 counts=collections.Counter();per=[]
 for uid in ids:
  row=pred[uid]
  if method in ('C','D','D_joint_diagnostic'):cand=row.get('candidates',[])
  elif method=='B':cand=probability_candidates(row['probability'],.85,2)[0]
  else:cand=controlled_candidates(row['probability'],row.get('center_probability'),row.get('width'),row.get('offset'),wp['dense_threshold'],wp['center_threshold'],wp['nms_iou'])['candidates']
  gt=[g for g in labels[uid]['instances'] if g['category'] in (('door',) if method=='D' else ('door','opening'))];matches=instance_assignment(gt,cand,iou);hits={x['instance_id'] for x in matches};counts.update(images=1,candidates=len(cand),unmatched=len(cand)-len(matches),no_candidates_images=int(not cand));c=collections.Counter()
  for g in gt:
   cat=g['category'];counts[cat+'_gt']+=1;counts[cat+'_tp']+=int(g['instance_id'] in hits);c[cat+'_gt']+=1;c[cat+'_tp']+=int(g['instance_id'] in hits)
   iv=CircularInterval.from_record(g)
   if iv.width*360<5.625:counts['narrow_gt']+=1;counts['narrow_tp']+=int(g['instance_id'] in hits)
  per.append({'pano_id':uid,'house_id':labels[uid]['house_id'],'matches':matches,'candidates':cand,'counts':dict(c)})
 ratio=lambda a,b:a/b if b else None
 return {**counts,'joint_recall':None if method=='D' else ratio(counts['door_tp']+counts['opening_tp'],counts['door_gt']+counts['opening_gt']),'door_recall':ratio(counts['door_tp'],counts['door_gt']),'opening_recall':None if method=='D' else ratio(counts['opening_tp'],counts['opening_gt']),'narrow_recall':ratio(counts['narrow_tp'],counts['narrow_gt']),'candidates_per_image':ratio(counts['candidates'],counts['images']),'unmatched_per_image':ratio(counts['unmatched'],counts['images']),'per_image':per}

def evaluate(variants):
 labels=rows(ROOT/'holdout/labels.raw.jsonl');d=ROOT/'predictions/holdout';models={name:rows(d/(name+'.jsonl')) for name in ('A_initial','B','C','D')}
 for v,s in variants:
  p=d/f'{v}_seed{s}.jsonl'
  if p.exists():models[f'{v}_seed{s}']=rows(p)
 missing_models={}
 for v,s in variants:
  name=f'{v}_seed{s}'
  if name not in models:
   wp=ROOT/'workpoints'/f'{name}.json';missing_models[name]=json.loads(wp.read_text()).get('status','workpoint_missing') if wp.exists() else 'workpoint_missing'
 if any(set(v)!=set(labels) for v in models.values()):raise ValueError('evaluation identities mismatch')
 coverage={k:dict(collections.Counter(x['status'] for x in v.values())) for k,v in models.items()};available=('ok','no_candidates');wpfiles={n:json.loads((ROOT/'workpoints'/f'{n}.json').read_text()) for n in models if n not in ('B','C','D')}
 report={'schema_version':'controlled-opening.holdout-evaluation.v1','status':'heldout_images_in_previously_accessed_houses','requested_images':len(labels),'coverage':coverage,'not_evaluated':missing_models,'source_labels_sha256':content_hash(ROOT/'holdout/labels.raw.jsonl'),'prediction_sha256':{k:content_hash(d/(k+'.jsonl')) for k in models},'workpoint_sha256':{n:content_hash(ROOT/'workpoints'/f'{n}.json') for n in wpfiles},'results':{},'limitations':['raw ZInD door/opening annotations unreviewed','background scene visibility unknown','old houses previously accessed, historical model exposure unknown','D trained only on door; D_joint_diagnostic is supplementary and not an opening-supervised model','unmatched candidates not verified false positives']}
 for budget in ('equal_C','high_recall'):
  active={};skipped=dict(missing_models)
  for name in models:
   if name in ('B','C','D'):active[name]=None;continue
   w=wpfiles[name].get('workpoints',{}).get(budget,{})
   if w.get('status')!='selected':skipped[name]=w.get('status','unavailable');continue
   active[name]=w
  common=sorted(u for u in labels if all(models[n][u]['status'] in available for n in active))
  if not common:report['results'][budget]={'status':'no_common_images','skipped':skipped};continue
  result={}
  for name,wp in active.items():result[name]={str(t):metric(labels,models[name],common,name if name in ('A_initial','B','C','D') else 'variant',wp,t) for t in (.5,.7)}
  if 'D' in active:
   result['D_joint_diagnostic']={str(t):metric(labels,models['D'],common,'D_joint_diagnostic',None,t) for t in (.5,.7)}
  # House bootstrap pairs every model with original A on identical images.
  comparisons={};seed_groups=collections.defaultdict(dict)
  for name in result:
   match=re.fullmatch(r'(E[123])_seed(\d+)',name)
   if match:seed_groups[match.group(1)][match.group(2)]=result[name]['0.5']['joint_recall']
  multi_seed={k:{'per_seed':v,'mean_joint_recall':statistics.mean(v.values()),'sample_std':statistics.stdev(v.values()) if len(v)>1 else None} for k,v in seed_groups.items()}
  if 'A_initial' in result:
   reference=result['A_initial']['0.5']['per_image']
   for name in result:
    if name in ('A_initial','D','D_joint_diagnostic'):continue
    trial=result[name]['0.5']['per_image'];house=collections.defaultdict(lambda:[0,0])
    for first,second in zip(reference,trial):
     if first['pano_id']!=second['pano_id']:raise ValueError('paired bootstrap identities differ')
     key=first['house_id'];gt=first['counts'].get('door_gt',0)+first['counts'].get('opening_gt',0)
     house[key][0]+=len(second['matches'])-len(first['matches']);house[key][1]+=gt
    names=sorted(house);rng=random.Random(20261115);dist=[]
    for _ in range(10000):
     sample=[house[rng.choice(names)] for _ in names];den=sum(x[1] for x in sample)
     if den:dist.append(sum(x[0] for x in sample)/den)
    dist.sort();comparisons[name]={'direction':'method_minus_A_initial','house_bootstrap_95':[dist[int(.025*len(dist))],dist[int(.975*len(dist))-1]],'bootstrap_replicates':len(dist)} if dist else {'status':'no_ground_truth'}
  acceptance={'status':'not_applicable_to_secondary_budget'}
  if budget=='equal_C':
   winner=json.loads((ROOT/'gate.json').read_text()).get('winner')
   names=[f'{winner}_seed{s}' for s in (123,456,789)] if winner else []
   if not winner:acceptance={'status':'no_development_winner'}
   elif 'A_initial' not in result or 'C' not in result or not all(n in result for n in names):acceptance={'status':'inconclusive_missing_seed_or_baseline','winner':winner}
   else:
    base=result['A_initial']['0.5'];cbudget=result['C']['0.5']['candidates_per_image'];trials=[result[n]['0.5'] for n in names];houses=collections.defaultdict(lambda:[0,0]);reference=base['per_image']
    for idx,first in enumerate(reference):
     h=first['house_id'];gt=first['counts'].get('door_gt',0)+first['counts'].get('opening_gt',0);delta=0.
     for trial in trials:
      row=trial['per_image'][idx]
      if row['pano_id']!=first['pano_id']:raise ValueError('multi-seed paired identities differ')
      delta+=(len(row['matches'])-len(first['matches']))/len(trials)
     houses[h][0]+=delta;houses[h][1]+=gt
    hn=sorted(houses);rng=random.Random(20261115);dist=[]
    for _ in range(10000):
     s=[houses[rng.choice(hn)] for _ in hn];den=sum(x[1] for x in s)
     if den:dist.append(sum(x[0] for x in s)/den)
    dist.sort();interval=[dist[int(.025*len(dist))],dist[int(.975*len(dist))-1]] if dist else None
    checks={'all_seeds_within_heldout_C_budget':all(x['candidates_per_image']<=cbudget+1e-12 for x in trials),'mean_recall_improved':statistics.mean(x['joint_recall'] for x in trials)>base['joint_recall'],'at_least_two_seeds_improved':sum(x['joint_recall']>base['joint_recall'] for x in trials)>=2,'mean_narrow_not_lower':base['narrow_recall'] is not None and all(x['narrow_recall'] is not None for x in trials) and statistics.mean(x['narrow_recall'] for x in trials)>=base['narrow_recall'],'mean_unmatched_not_higher':statistics.mean(x['unmatched_per_image'] for x in trials)<=base['unmatched_per_image'],'house_bootstrap_lower_above_zero':interval is not None and interval[0]>0}
    acceptance={'status':'passed' if all(checks.values()) else 'not_passed','winner':winner,'checks':checks,'house_bootstrap_95_mean_winner_minus_original_A':interval,'evidence_scope':'raw labels; previously accessed holdout houses; not independently human-verified'}
  report['results'][budget]={'status':'complete','common_images':len(common),'common_houses':len({labels[u]['house_id'] for u in common}),'skipped':skipped,'methods':result,'multi_seed':multi_seed,'paired_vs_A_initial':comparisons,'acceptance':acceptance}
 write_json_atomic(ROOT/'holdout/report.json',report)


def main():
 ROOT.mkdir(parents=True,exist_ok=True);phase='contract';status('running',phase)
 try:
  verify_contract()
  for variant in ('E1','E2','E3'):
   phase='train_'+variant+'_seed123';status('running',phase);verify_contract();train(variant,123)
  phase='selection_gate';status('running',phase);winner=gate();variants=[(v,123) for v in ('E1','E2','E3')]
  if winner:
   for seed in (456,789):
    for variant in ('E1',winner):
     phase=f'train_{variant}_seed{seed}';status('running',phase);verify_contract();train(variant,seed);variants.append((variant,seed))
  phase='calibration';status('running',phase);verify_contract();calibrate(variants)
  phase='blind_review_development_predictions';status('running',phase);verify_contract();prepare_review_development(variants)
  phase='holdout_feature_cache';status('running',phase);verify_contract();call([PY,'tools/freeze_controlled_input_inventory_20261115.py','--verify']);holdout_caches()
  phase='holdout_predictions';status('running',phase);verify_contract();call([PY,'tools/freeze_controlled_input_inventory_20261115.py','--verify']);holdout_predictions(variants)
  phase='heldout_image_evaluation';status('running',phase);verify_contract();evaluate(variants)
  status('complete','complete',gate_winner=winner,visibility_review='pending_manual_review')
 except BaseException as e:
  status('failed',phase,error=repr(e));traceback.print_exc();raise
if __name__=='__main__':main()
