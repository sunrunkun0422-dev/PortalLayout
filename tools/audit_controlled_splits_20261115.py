#!/usr/bin/env python3
"""Freeze role identities and audit leakage without reading model outputs."""
import itertools,json,pathlib
from portallayout.utils.room_feature_cache import content_hash,write_json_atomic
base=pathlib.Path('outputs/opening_recall_comparison_20261108');root=base/'controlled_round_20261115';prior=base/'opening_A_full_training_20261110';old=base/'frozen_test_full_500_20261110/inputs.jsonl';cal=base/'fused_A_20261110/frozen_splits/calibration.labels.raw.jsonl'
paths={'fit':prior/'fit.labels.jsonl','selection':prior/'selection.labels.jsonl','calibration':cal,'holdout':root/'holdout/labels.raw.jsonl','old_test_images':old};roles={}
for name,path in paths.items():
 ids=set();houses=set();duplicates=[];count=0
 for line in path.open():
  if not line.strip():continue
  r=json.loads(line);count+=1;uid=r['pano_id']
  if uid in ids:duplicates.append(uid)
  ids.add(uid);houses.add(r['house_id'])
 if duplicates:raise ValueError('duplicate images in '+name)
 roles[name]={'ids':ids,'houses':houses,'count':count,'sha256':content_hash(path)}
if roles['fit']['count']!=54033 or roles['selection']['count']!=500:raise ValueError('training/selection counts differ')
for a,b in itertools.combinations(('fit','selection','calibration','holdout'),2):
 if roles[a]['ids']&roles[b]['ids'] or roles[a]['houses']&roles[b]['houses']:raise ValueError('house/image overlap: '+a+' / '+b)
if roles['holdout']['ids']&roles['old_test_images']['ids']:raise ValueError('previously selected test image reused')
report={'schema_version':'controlled-opening.split-audit.v1','status':'passed','roles':{k:{'images':v['count'],'house_count':len(v['houses']),'house_ids':sorted(v['houses']),'file_sha256':v['sha256']} for k,v in roles.items()},'house_disjoint_within_new_protocol':True,'previously_selected_test_images_excluded':True,'limitations':['old test houses were already used in prior experiments','backbone, SALVe and B/D pretraining exposure unknown']};out=root/'split_audit.json'
if out.exists():
 if json.loads(out.read_text())!=report:raise ValueError('existing audit differs')
else:write_json_atomic(out,report)
print(json.dumps({'status':report['status'],'roles':{k:{'images':v['images'],'houses':v['house_count']} for k,v in report['roles'].items()}},ensure_ascii=False))
