#!/usr/bin/env python
"""Reject a changed immutable opening-comparison pipeline contract."""
import json,pathlib,sys,torch,torchvision
from portallayout.utils.room_feature_cache import content_hash
p=pathlib.Path('experiments/opening_recall_comparison_20261108/opening_A_full_pipeline_contract_20261110.json');d=json.loads(p.read_text())
if d['environment']!={'python':sys.version.split()[0], 'torch':torch.__version__, 'torchvision':torchvision.__version__, 'cuda':torch.version.cuda}:
 raise ValueError('pipeline Python or CUDA environment differs')
for name,expected in d['source_sha256'].items():
 path=pathlib.Path(name)
 if not path.is_file() or content_hash(path)!=expected:raise ValueError('pipeline source differs: '+name)
print('pipeline contract verified',len(d['source_sha256']),'files')
