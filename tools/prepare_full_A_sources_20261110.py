#!/usr/bin/env python
"""Freeze all valid ZInD fit annotations and the existing selection subset."""
import collections,json,pathlib
from portallayout.opening_benchmark.data import public_input
from portallayout.opening_benchmark.model import raw_zind_supervised_tokens
from portallayout.datasets.zind_floor_dataset import safe_path
from portallayout.utils.room_feature_cache import content_hash,write_json_atomic
base=pathlib.Path('outputs/opening_recall_comparison_20261108');out=base/'opening_A_full_training_20261110';raw='/home/feixia/pythonProject/AAAsrk/zind/data';source={'fit':base/'dq_raw_fit_selection_v2_20261108/fit.labels.unreviewed.jsonl','selection':base/'dq_subset_seed123_20000_20261109/selection.labels.jsonl'};protocol_path=pathlib.Path('experiments/opening_recall_comparison_20261108/protocol_conservative.json');protocol=json.loads(protocol_path.read_text())
if out.exists():raise ValueError('refusing overwrite')
out.mkdir(parents=True);reports={};all_ids=set()
for role,path in source.items():
 records=[];excluded=[]
 for line in path.open():
  r=json.loads(line)
  if r['house_id'] not in protocol[role]:raise ValueError('house role mismatch')
  if r.get('source_issues'):excluded.append({'pano_id':r['pano_id'],'reason':'source_issues','details':r['source_issues']});continue
  try:raw_zind_supervised_tokens(r,256)
  except (ValueError,KeyError,TypeError) as e:excluded.append({'pano_id':r['pano_id'],'reason':'invalid_projection','details':str(e)});continue
  if not safe_path(raw,r['image_relative_path']).is_file():excluded.append({'pano_id':r['pano_id'],'reason':'missing_image'});continue
  if r['pano_id'] in all_ids:raise ValueError('duplicate or overlapping identity')
  all_ids.add(r['pano_id']);records.append(r)
 for kind,rows in [('labels',records),('inputs',[public_input(x) for x in records])]:
  with (out/(role+'.'+kind+'.jsonl')).open('x') as f:
   for row in rows:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
 reports[role]={'source_sha256':content_hash(path),'images':len(records),'houses':len({r['house_id'] for r in records}),'door_instances':sum(i['category']=='door' for r in records for i in r['instances']),'opening_instances':sum(i['category']=='opening' for r in records for i in r['instances']),'excluded':excluded,'labels_sha256':content_hash(out/(role+'.labels.jsonl')),'inputs_sha256':content_hash(out/(role+'.inputs.jsonl'))}
with (out/'combined.inputs.jsonl').open('x') as f:
 for role in ('fit','selection'):
  with (out/(role+'.inputs.jsonl')).open() as x:
   for line in x:f.write(line)
old=base/'opening_A_raw_training_20261110/backbone_provenance.json';(out/'backbone_provenance.json').write_text(old.read_text())
report={'schema_version':'opening-benchmark.A-full-source.v1','status':'prepared','label_semantics':'raw ZInD door+opening unreviewed','selection_same_as_previous_500':True,'test_data_read':False,'source_protocol_sha256':content_hash(protocol_path),'roles':reports,'combined_inputs_sha256':content_hash(out/'combined.inputs.jsonl')};write_json_atomic(out/'source_summary.json',report);print(json.dumps({'fit':reports['fit']['images'],'selection':reports['selection']['images'],'excluded':len(reports['fit']['excluded'])},ensure_ascii=False))
