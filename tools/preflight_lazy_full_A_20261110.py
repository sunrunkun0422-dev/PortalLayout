#!/usr/bin/env python
"""Compare full and interrupted-resumed training on four real cached views."""
import json,pathlib,torch
from portallayout.opening_benchmark import training
from tools.train_raw_full_A_lazy_20261110 import LazyRawDataset
training.FrozenFeatureDataset=LazyRawDataset
from portallayout.utils.room_feature_cache import content_hash
root=pathlib.Path('outputs/opening_recall_comparison_20261108/opening_A_raw_training_20261110');cache=root/'smoke_cache_v3';idx=json.loads((cache/'index.json').read_text());read=lambda p:[json.loads(x) for x in p.open() if x.strip()];train=read(root/'smoke_fit.labels.jsonl');val=read(root/'smoke_selection.labels.jsonl');protocol=json.load(open('experiments/opening_recall_comparison_20261108/protocol_conservative.json'));provenance=json.loads((root/'backbone_provenance.json').read_text());init=pathlib.Path('checkpoints/Opening_Head/zind_matching_v1/best.pt');torch.set_num_threads(1);args=(train,val,idx,cache,protocol,provenance);kw=dict(model_type='A',seed=123,epochs=2,batch_size=2,lr=.001,device='cpu',diagnostic_allow_unverified=True,raw_zind=True,initial_head_path=init,early_stop_patience=3,min_epochs=1)
full=training.train_head(*args,output_dir=root/'smoke_lazy_full',**kw);original=training._epoch;calls=[]
def interrupt(*args,**kwargs):
 calls.append(1)
 if len(calls)==3:raise RuntimeError('expected interruption')
 return original(*args,**kwargs)
training._epoch=interrupt
try:training.train_head(*args,output_dir=root/'smoke_lazy_resumed',**kw)
except RuntimeError as exc:
 if str(exc)!='expected interruption':raise
else:raise ValueError('interruption not triggered')
training._epoch=original;res=training.train_head(*args,output_dir=root/'smoke_lazy_resumed',resume=True,**kw)
a=torch.load(str(root/'smoke_lazy_full/last.pt'),map_location='cpu');b=torch.load(str(root/'smoke_lazy_resumed/last.pt'),map_location='cpu')
def equals(x,y):
 if torch.is_tensor(x):return torch.equal(x,y)
 if isinstance(x,dict):return x.keys()==y.keys() and all(equals(x[k],y[k]) for k in x)
 if isinstance(x,(list,tuple)):return len(x)==len(y) and all(equals(i,j) for i,j in zip(x,y))
 return x==y
result={'status':'passed','train_images':2,'selection_images':2,'actual_annotations':'unreviewed raw ZInD','full_vs_resumed_exact_model':equals(a['state_dict'],b['state_dict']),'full_vs_resumed_optimizer':equals(a['optimizer_state'],b['optimizer_state']),'history_equal':full['history']==res['history'],'initial_checkpoint_sha256':content_hash(init),'cache_index_sha256':content_hash(cache/'index.json'),'limitations':'CPU smoke only; not a performance evaluation'}
if not all(result[k] for k in ('full_vs_resumed_exact_model','full_vs_resumed_optimizer','history_equal')):raise ValueError('resume mismatch')
out=root/'preflight_lazy_full_report.json';out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
