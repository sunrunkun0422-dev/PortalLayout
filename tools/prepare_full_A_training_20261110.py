#!/usr/bin/env python
"""Freeze usable raw-label training rows after resumable RGB feature extraction."""
import collections,json,pathlib
from portallayout.utils.room_feature_cache import content_hash,write_json_atomic
base=pathlib.Path('outputs/opening_recall_comparison_20261108');root=base/'opening_A_full_training_20261110';cache=root/'cache';idx=json.loads((cache/'index.json').read_text());lookup={r['pano_id']:r for r in idx['items']}
if len(lookup)!=len(idx['items']):raise ValueError('duplicate cached identity')
src=base/'opening_A_full_training_20261110';dest=root/'training_sources';dest.mkdir(exist_ok=True);report={'schema_version':'opening-benchmark.raw-head-training-inputs.v1','cache_index_sha256':content_hash(cache/'index.json'),'roles':{}}
for role in ('fit','selection'):
 path=src/(role+'.labels.jsonl');rows=[json.loads(x) for x in path.open() if x.strip()];valid=[];skipped=[]
 for row in rows:
  entry=lookup.get(row['pano_id'])
  if row.get('label_source')!='zind_layout_raw_projected_not_human_verified' or row.get('source_issues'):skipped.append({'pano_id':row['pano_id'],'reason':'invalid_raw_label'});continue
  if entry is None or entry['status']!='ok':skipped.append({'pano_id':row['pano_id'],'reason':'cache_missing' if entry is None else entry['status']});continue
  valid.append(row)
 if not valid:raise ValueError('no valid '+role+' training examples')
 data=''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in valid);out=dest/(role+'.labels.jsonl')
 if out.exists():
  if out.read_text()!=data:raise ValueError('existing training labels differ')
 else:out.write_text(data)
 report['roles'][role]={'source_sha256':content_hash(path),'selected_sha256':content_hash(out),'source_images':len(rows),'included_images':len(valid),'houses':len({x['house_id'] for x in valid}),'skipped':skipped}
rp=dest/'summary.json'
if rp.exists() and json.loads(rp.read_text())!=report:raise ValueError('training source report differs')
write_json_atomic(rp,report);print(json.dumps({r:{k:v for k,v in x.items() if k!='skipped'} for r,x in report['roles'].items()}))
