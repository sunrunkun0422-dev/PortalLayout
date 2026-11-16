#!/usr/bin/env python
"""Resumable RGB-only layout features for raw opening-head training."""
import argparse, hashlib, json, os, pathlib, tempfile
import numpy as np
import torch
from PIL import Image
from portallayout.engine.single_view_prediction import load_bi_layout
from portallayout.models.cross_scene_matcher import resolve_enclosed_extended_depth
from portallayout.datasets.zind_floor_dataset import safe_path
from portallayout.opening_benchmark.data import validate_public_input
from portallayout.utils.room_feature_cache import content_hash, fingerprint, write_json_atomic

p=argparse.ArgumentParser();p.add_argument('--inputs',required=True);p.add_argument('--output',required=True);p.add_argument('--raw-root',required=True);p.add_argument('--device',default='cuda:0');args=p.parse_args()
out=pathlib.Path(args.output).resolve();inputs=[validate_public_input(json.loads(x)) for x in open(args.inputs) if x.strip()];ids=[v['pano_id'] for v in inputs]
if len(set(ids))!=len(ids):raise ValueError('duplicate image identity')
cfg=pathlib.Path('configs/layout/zind_all.yaml');backbone=pathlib.Path('checkpoints/Bi_Layout_Net/zind_all/zind_all_best_model.pkl');files=[cfg,backbone,pathlib.Path(__file__),pathlib.Path('portallayout/models/bi_layout.py'),pathlib.Path('portallayout/models/cross_scene_matcher.py')];contract={'inputs_sha256':content_hash(args.inputs),'backbone_checkpoint_sha256':content_hash(backbone),'files_sha256':{str(x.resolve()):content_hash(x) for x in files},'preprocess':'RGB PIL bicubic 1024x512, 0..1','branch_order':'extended_first','uses_gt':False,'dtype':'float32','device':args.device}
out.mkdir(parents=True,exist_ok=True);(out/'features').mkdir(exist_ok=True);cf=out/'contract.json';rf=out/'records.jsonl';idx=out/'index.json'
if cf.exists():
 if json.loads(cf.read_text())!=contract:raise ValueError('cache contract mismatch')
elif any(out.iterdir()) and (rf.exists() or idx.exists()):raise ValueError('cache requires contract')
else:write_json_atomic(cf,contract)
records={}
if rf.exists():
 data=rf.read_bytes();lines=data.splitlines(keepends=True)
 if lines and not lines[-1].endswith(b'\n'):
  archive=out/('records.partial.'+hashlib.sha256(data).hexdigest()[:16]+'.jsonl')
  if not archive.exists():archive.write_bytes(data)
  data=b''.join(lines[:-1]);tmp=out/'records.recovered.tmp';tmp.write_bytes(data);os.replace(str(tmp),str(rf));lines=data.splitlines(keepends=True)
 lookup={v['pano_id']:v for v in inputs}
 for line in lines:
  r=json.loads(line);uid=r['pano_id']
  if uid in records:raise ValueError('duplicate cache record')
  if r['status']=='ok' and (not (out/r['feature_file']).is_file() or content_hash(out/r['feature_file'])!=r['feature_sha256']):raise ValueError('corrupt prior cache entry')
  if r['status']=='ok' and (uid not in lookup or content_hash(safe_path(args.raw_root,lookup[uid]['image_relative_path']))!=r['image_sha256']):raise ValueError('cached input image changed')
  records[uid]=r
if not set(records)<=set(ids):raise ValueError('cache input mismatch')
if len(records)<len(inputs):
 torch.set_num_threads(4);device=torch.device(args.device);model,_=load_bi_layout(str(cfg),str(backbone),device,True,strict_checkpoint=True);model.eval()
 with rf.open('a') as f:
  for v in inputs:
   if v['pano_id'] in records:continue
   rec={'pano_id':v['pano_id'],'status':'ok'}
   try:
    path=safe_path(args.raw_root,v['image_relative_path'])
    if not path.is_file():rec.update(status='input_missing')
    else:
     sha=content_hash(path)
     with Image.open(path) as image:arr=np.asarray(image.convert('RGB').resize((1024,512),Image.BICUBIC),dtype=np.float32)/255
     x=torch.from_numpy(arr.transpose(2,0,1).copy()).unsqueeze(0).to(device)
     with torch.inference_mode():
      pred=model(x,return_features=True);enc,ext=resolve_enclosed_extended_depth(pred,'extended_first')
     arrays={'feature_1d':pred['layout_feature'][0].float().cpu().numpy(),'depth_enclosed':enc[0].float().cpu().numpy(),'depth_extended':ext[0].float().cpu().numpy()}
     if not all(np.isfinite(a).all() for a in arrays.values()):raise ValueError('nonfinite feature')
     name=hashlib.sha256(v['pano_id'].encode()).hexdigest()+'.npz';dest=out/'features'/name
     with tempfile.NamedTemporaryFile(dir=str(dest.parent),suffix='.npz',delete=False) as temp:tmp=pathlib.Path(temp.name)
     try:np.savez(tmp,**arrays);os.replace(str(tmp),str(dest))
     finally:
      if tmp.exists():tmp.unlink()
     rec.update(feature_file='features/'+name,feature_sha256=content_hash(dest),image_sha256=sha)
   except (OSError,ValueError,RuntimeError,KeyError) as e:rec.update(status='inference_failed',error=str(e))
   f.write(json.dumps(rec,separators=(',',':'))+'\n');f.flush();records[v['pano_id']]=rec
   if len(records)%25==0:write_json_atomic(out/'status.json',{'status':'running','completed':len(records),'total':len(inputs),'failures':sum(x['status']!='ok' for x in records.values())})
feature_contract={k:v for k,v in contract.items() if k != 'inputs_sha256'}
index={'schema_version':'opening-benchmark.features.v1','contract':contract,'contract_fingerprint':fingerprint(feature_contract),'backbone_checkpoint_sha256':contract['backbone_checkpoint_sha256'],'items':[records[x] for x in ids]};write_json_atomic(idx,index);write_json_atomic(out/'status.json',{'status':'complete','completed':len(records),'total':len(inputs),'failures':sum(x['status']!='ok' for x in records.values())});print(json.dumps({'status':'complete','completed':len(records),'failures':sum(x['status']!='ok' for x in records.values())}))
