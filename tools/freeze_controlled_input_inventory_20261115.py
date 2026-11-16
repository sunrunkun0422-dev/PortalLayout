#!/usr/bin/env python3
"""Freeze/check every held-out RGB/SALVe source and its raw house annotation."""
import json,pathlib,sys
from portallayout.datasets.zind_floor_dataset import safe_path
from portallayout.utils.room_feature_cache import content_hash,write_json_atomic
base=pathlib.Path('outputs/opening_recall_comparison_20261108/controlled_round_20261115/holdout');raw=pathlib.Path('/home/feixia/pythonProject/AAAsrk/zind/data');salve=pathlib.Path('/home/feixia/pythonProject/AAAsrk/salve/data/ZInD_HorizonNet_predictions/horizon_net');manifest=json.loads((base/'manifest.json').read_text());items=[]
for line in (base/'inputs.jsonl').open():
 row=json.loads(line);uid=row['pano_id'];rgb=safe_path(str(raw),row['image_relative_path']);sp=salve/row['house_id']/(pathlib.Path(uid).stem+'.json')
 if not rgb.is_file() or not sp.is_file():raise ValueError('missing frozen source '+uid)
 items.append({'pano_id':uid,'image_relative_path':row['image_relative_path'],'image_sha256':content_hash(rgb),'salve_sha256':content_hash(sp)})
annotations={}
for house,sha in manifest['source_annotations_sha256'].items():
 path=safe_path(str(raw),house+'/zind_data.json');actual=content_hash(path)
 if actual!=sha:raise ValueError('raw house annotation changed: '+house)
 annotations[house]=actual
result={'schema_version':'controlled-opening.source-inventory.v1','holdout_manifest_sha256':content_hash(base/'manifest.json'),'images':len(items),'source_annotations_sha256':annotations,'items':items};out=base/'source_inventory.json'
if out.exists():
 if json.loads(out.read_text())!=result:raise ValueError('heldout image or SALVe content changed')
else:write_json_atomic(out,result)
print(json.dumps({'status':'verified' if '--verify' in sys.argv else 'frozen','images':len(items),'houses':len(annotations)}))
