#!/usr/bin/env python
"""Freeze 500 test candidate views without reading model predictions."""
import hashlib,json,pathlib,datetime
from portallayout.opening_benchmark.data import public_input
from portallayout.datasets.zind_floor_dataset import safe_path
from portallayout.utils.room_feature_cache import content_hash,write_json_atomic
from tools.opening_benchmark import get_house_labels
base=pathlib.Path('outputs/opening_recall_comparison_20261108');run=base/'opening_A_full_training_20261110';selection=run/'new_A_selection_report.json';comparison=base/'comparison_selection_20261110/summary.json';protocol_path=pathlib.Path('experiments/opening_recall_comparison_20261108/protocol_conservative.json');protocol=json.loads(protocol_path.read_text());sel=json.loads(selection.read_text());cmp=json.loads(comparison.read_text())
if sel['status'] not in ('selected','closest_no_feasible') or not (run/'train/best.pt').is_file():raise ValueError('A workpoint/checkpoint must be frozen first')
if any(cmp['selected'][m]['status']!='selected' for m in ('A','B','D')):raise ValueError('existing workpoints not selected')
out=base/'frozen_test_full_500_20261110';manifest=out/'manifest.json'
if manifest.exists():
 data=json.loads(manifest.read_text())
 if data['selection_report_sha256']!=content_hash(selection) or data['comparison_sha256']!=content_hash(comparison):raise ValueError('frozen test workpoints changed')
 for file,h in data['outputs_sha256'].items():
  if content_hash(out/file)!=h:raise ValueError('frozen test artifact changed')
 print('existing frozen test verified');raise SystemExit
if out.exists() and any(out.iterdir()):
 archive=out.with_name(out.name+'.incomplete.'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
 out.rename(archive)
out.mkdir(parents=True,exist_ok=True)
raw='/home/feixia/pythonProject/AAAsrk/zind/data';salve=pathlib.Path('/home/feixia/pythonProject/AAAsrk/salve/data/ZInD_HorizonNet_predictions/horizon_net');labels,missing,hashes=get_house_labels(raw,protocol['test_candidate']);eligible=[];excluded={'source_issues':0,'missing_image':0,'missing_salve_file':0}
for row in labels:
 if row.get('source_issues'):excluded['source_issues']+=1;continue
 if not safe_path(raw,row['image_relative_path']).is_file():excluded['missing_image']+=1;continue
 if not (salve/row['house_id']/(pathlib.Path(row['pano_id']).stem+'.json')).is_file():excluded['missing_salve_file']+=1;continue
 key=hashlib.sha256(('123\0test\0'+row['pano_id']).encode()).digest();eligible.append((key,row['pano_id'],row))
eligible.sort(key=lambda x:(x[0],x[1]));selected=[x[2] for x in eligible[:500]]
if len(selected)!=500 or len({r['pano_id'] for r in selected})!=500:raise ValueError('not enough unique eligible test views')
for name,rows in (('labels.raw.jsonl',selected),('inputs.jsonl',[public_input(x) for x in selected])):
 with (out/name).open('x') as f:
  for row in rows:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
data={'schema_version':'opening-benchmark.frozen-test.v1','seed':123,'role':'test_candidate','exposure':'unknown; historical backbone and SALVe training source cannot be proven disjoint','labels':'ZInD raw projected door/opening; unreviewed','sampling':'ascending SHA256 seed 123, test, full pano id; eligible by source validity and image/SALVe filename presence only, not model outputs','candidate_houses':len(protocol['test_candidate']),'missing_houses':missing,'eligible_images':len(eligible),'exclusions':excluded,'selected_images':500,'selected_houses':len({r['house_id'] for r in selected}),'source_annotations_sha256':hashes,'protocol_sha256':content_hash(protocol_path),'selection_report_sha256':content_hash(selection),'comparison_sha256':content_hash(comparison),'new_A_checkpoint_sha256':content_hash(run/'train/best.pt'),'workpoints':{'A_old':cmp['selected']['A']['result']['threshold'],'B':cmp['selected']['B']['result']['threshold'],'C':None,'D':cmp['selected']['D']['result']['threshold'],'A_new':sel['new_A_threshold']},'min_width_tokens':2,'max_candidates':None,'outputs_sha256':{name:content_hash(out/name) for name in ('labels.raw.jsonl','inputs.jsonl')}};write_json_atomic(manifest,data);print(json.dumps({'status':'frozen','selected_images':500,'houses':data['selected_houses'],'eligible':len(eligible),'workpoints':data['workpoints']}))
