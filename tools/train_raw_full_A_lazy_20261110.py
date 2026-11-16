#!/usr/bin/env python
"""Full-fit A trainer with bounded CPU memory and the existing resume contract."""
import pathlib,sys
import numpy as np
import torch
from torch.utils.data import Dataset
from portallayout.opening_benchmark.model import raw_zind_supervised_tokens
from portallayout.utils.room_feature_cache import content_hash

class LazyRawDataset(Dataset):
 def __init__(self, labels, cache_index, cache_root, raw_zind=False):
  if not raw_zind:raise ValueError('lazy trainer requires raw ZInD mode')
  self.cache_root=pathlib.Path(cache_root).resolve();mapping={x['pano_id']:x for x in cache_index['items']};self.rows=[];self.skipped_no_supervision=[];shapes=set()
  for label in labels:
   entry=mapping[label['pano_id']];path=(self.cache_root/entry['feature_file']).resolve();path.relative_to(self.cache_root)
   if not path.is_file() or content_hash(path)!=entry['feature_sha256']:raise ValueError('missing or corrupt cached feature '+str(path))
   with np.load(path,allow_pickle=False) as data:
    feature=np.asarray(data['feature_1d'],dtype=np.float32);enclosed=np.asarray(data['depth_enclosed'],dtype=np.float32);extended=np.asarray(data['depth_extended'],dtype=np.float32)
    if feature.ndim!=2 or enclosed.shape!=(len(feature),) or extended.shape!=(len(feature),) or not all(np.isfinite(v).all() for v in (feature,enclosed,extended)):raise ValueError('invalid feature '+str(path))
    shape=feature.shape
   target,valid=raw_zind_supervised_tokens(label,shape[0]);shapes.add(shape);self.rows.append((label['pano_id'],path,target,valid))
  if not self.rows or len(shapes)!=1:raise ValueError('empty or incompatible cached features')
  self.token_count,self.feature_dim=next(iter(shapes))
 def __len__(self):return len(self.rows)
 def __getitem__(self,index):
  uid,path,target,valid=self.rows[index]
  with np.load(path,allow_pickle=False) as data:
   feature=torch.from_numpy(np.asarray(data['feature_1d'],dtype=np.float32).copy());enclosed=torch.from_numpy(np.asarray(data['depth_enclosed'],dtype=np.float32).copy());extended=torch.from_numpy(np.asarray(data['depth_extended'],dtype=np.float32).copy())
  return {'pano_id':uid,'feature':feature,'enclosed':enclosed,'extended':extended,'target':torch.from_numpy(target),'valid':torch.from_numpy(valid)}

def main():
 from portallayout.opening_benchmark import training
 from tools.opening_benchmark import main as benchmark_main
 original=training.train_head;training.FrozenFeatureDataset=LazyRawDataset
 def wrapped(*args,**kwargs):
  hashes=dict(kwargs.get('artifact_hashes') or {});hashes['lazy_full_dataset_code']=content_hash(__file__);kwargs['artifact_hashes']=hashes
  return original(*args,**kwargs)
 training.train_head=wrapped
 return benchmark_main()

if __name__=='__main__':sys.exit(main())
