#!/usr/bin/env python
"""Profile real DQ steps at a single batch size; output does not save trained weights."""
import argparse, json, pathlib, time
import torch
from torch.utils.data import DataLoader
from portallayout.opening_benchmark.dq import dq_loss, load_architecture
from portallayout.opening_benchmark.dq_training import DoorDataset, collate_dq
p=argparse.ArgumentParser();p.add_argument('--batch-size',type=int,required=True);p.add_argument('--output',required=True);args=p.parse_args()
output=pathlib.Path(args.output)
if output.exists():raise ValueError('refusing overwrite')
labels=pathlib.Path('outputs/opening_recall_comparison_20261108/dq_subset_seed123_20000_20261109/fit.labels.jsonl')
rows=[]
with labels.open() as f:
 for line in f:
  rows.append(json.loads(line))
  if len(rows)>=args.batch_size*5:break
if len(rows)<args.batch_size*5:raise ValueError('not enough real samples')
report={'batch_size':args.batch_size,'status':'unknown','real_training_images':len(rows),'iterations':3,'warmup_iterations':1,'precision':'FP32','note':'hardware/throughput preflight; weights and results are not a trained model'}
try:
 data=DoorDataset(rows,'/home/feixia/pythonProject/AAAsrk/zind/data','BGR',raw_zind=True);loader=iter(DataLoader(data,batch_size=args.batch_size,collate_fn=collate_dq,num_workers=0));model=load_architecture('outputs/opening_recall_comparison_20261108/dq_source/HorizonNet.py','/home/feixia/.cache/torch/hub/checkpoints/resnet50-19c8e357.pth').cuda().train();optim=torch.optim.Adam(model.parameters(),lr=.00035,betas=(.9,.999));torch.cuda.reset_peak_memory_stats();times=[]
 for step in range(4):
  t=time.perf_counter();batch=next(loader);im=batch['image'].cuda();valid=batch['valid'].cuda();optim.zero_grad();logits,boxes=model(im);loss=dq_loss(logits,boxes,batch['targets'],valid,29)['loss_total'];loss.backward();optim.step();torch.cuda.synchronize();duration=time.perf_counter()-t
  if step:times.append(duration)
  if not torch.isfinite(loss):raise ValueError('nonfinite loss')
 report.update(status='ok',seconds=times,images_per_second=args.batch_size*len(times)/sum(times),peak_allocated_mib=torch.cuda.max_memory_allocated()/1048576,peak_reserved_mib=torch.cuda.max_memory_reserved()/1048576,final_loss=float(loss.detach().cpu()))
except Exception as exc:
 report.update(status='oom' if 'out of memory' in str(exc).lower() else 'failed',error=type(exc).__name__+': '+str(exc)[:600])
output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False),flush=True)
