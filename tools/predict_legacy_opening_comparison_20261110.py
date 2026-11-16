#!/usr/bin/env python
"""RGB-only legacy A/B probabilities; preserves identity and failures."""
import argparse, hashlib, json, pathlib, os, time
import numpy as np
from PIL import Image
import torch
from portallayout.engine.single_view_prediction import load_bi_layout
from portallayout.models.cross_scene_matcher import OpeningSignalHead, resolve_enclosed_extended_depth
from portallayout.datasets.zind_floor_dataset import safe_path
from portallayout.opening_benchmark.data import validate_public_input
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic

p=argparse.ArgumentParser();p.add_argument('--method',choices=('A','B'),required=True);p.add_argument('--inputs',required=True);p.add_argument('--output',required=True);p.add_argument('--raw-root',required=True);p.add_argument('--device',default='cuda:0');args=p.parse_args()
root=pathlib.Path('.').resolve();cfg=root/'configs/layout/zind_all.yaml';backbone=root/'checkpoints/Bi_Layout_Net/zind_all/zind_all_best_model.pkl';acp=root/'checkpoints/Opening_Head/zind_bipair_v1/best.pt';bcp=root/'checkpoints/End_To_End/zind_observable_v1/best1_balanced_seed123_20260910/best.pt';cp=acp if args.method=='A' else bcp
inputs=[validate_public_input(json.loads(x)) for x in open(args.inputs) if x.strip()];assert len({x['pano_id'] for x in inputs})==len(inputs)
out=pathlib.Path(args.output);out.parent.mkdir(parents=True,exist_ok=True);contract_file=out.with_suffix('.contract.json');status_file=out.with_suffix('.status.json');contract={'method':args.method,'inputs_sha256':content_hash(args.inputs),'config_sha256':content_hash(cfg),'backbone_init_sha256':content_hash(backbone),'opening_checkpoint_sha256':content_hash(cp),'script_sha256':content_hash(__file__),'branch_order':'extended_first','preprocess':'RGB PIL bicubic 1024x512 0..1','device':args.device,'uses_gt':False}
if contract_file.exists():
 if json.loads(contract_file.read_text())!=contract:raise ValueError('prediction contract differs')
else: write_json_atomic(contract_file,contract)
seen={}
if out.exists():
 for line in out.open():
  r=json.loads(line);uid=r['pano_id'];
  if uid in seen:raise ValueError('duplicate previous prediction')
  seen[uid]=r
if not set(seen)<={x['pano_id'] for x in inputs}:raise ValueError('existing predictions differ')
torch.set_num_threads(4);device=torch.device(args.device); model,model_report=load_bi_layout(str(cfg),str(backbone),device,True,strict_checkpoint=True); payload=torch.load(str(cp),map_location='cpu')
if args.method=='A':
 mc=payload['model'];head=OpeningSignalHead(mc['feature_dim'],mc['hidden_dim'],mc['kernel_size'],mc['prior_strength'],mc['prior_relative_scale']);head.load_state_dict(payload['opening_head_state_dict'],strict=True)
else:
 if payload['model_contract']['depth_branch_order']!='extended_first':raise ValueError('unexpected branch order')
 model.load_state_dict(payload['bi_layout_state_dict'],strict=True);mc=payload['initialization']['opening_head']['model'];head=OpeningSignalHead(mc['feature_dim'],mc['hidden_dim'],mc['kernel_size'],mc['prior_strength'],mc['prior_relative_scale']);prefix='opening_head.';state={k[len(prefix):]:v for k,v in payload['matcher_state_dict'].items() if k.startswith(prefix)};head.load_state_dict(state,strict=True)
head.to(device).eval();model.eval();del payload
with out.open('a') as f:
 for index,view in enumerate(inputs):
  if view['pano_id'] in seen:continue
  record={'schema_version':'opening-benchmark.legacy-probability.v1','pano_id':view['pano_id'],'house_id':view['house_id'],'floor_id':view['floor_id'],'source_method':args.method,'status':'ok','checkpoint_sha256':contract['opening_checkpoint_sha256']}
  try:
   image_path=safe_path(args.raw_root,view['image_relative_path'])
   if not image_path.is_file():record.update(status='input_missing')
   else:
    with Image.open(image_path) as image:arr=np.asarray(image.convert('RGB').resize((1024,512),Image.BICUBIC),dtype=np.float32)/255
    image_tensor=torch.from_numpy(arr.transpose(2,0,1).copy()).unsqueeze(0).to(device)
    with torch.inference_mode():
     result=model(image_tensor,return_features=True);enc,ext=resolve_enclosed_extended_depth(result,'extended_first');prob=head(result['layout_feature'],enc,ext)['opening_probability'][0].cpu().numpy()
    if not np.isfinite(prob).all():raise ValueError('nonfinite probabilities')
    record['probability']=prob.tolist()
  except (OSError,ValueError,RuntimeError,KeyError) as e:record.update(status='inference_failed',error=str(e))
  f.write(json.dumps(record,separators=(',',':'))+'\n');f.flush()
  if (index+1)%25==0:write_json_atomic(status_file,{'status':'running','method':args.method,'completed':index+1,'total':len(inputs)})
write_json_atomic(status_file,{'status':'complete','method':args.method,'completed':len(inputs),'total':len(inputs)});print(json.dumps({'status':'complete','method':args.method,'total':len(inputs)}))
