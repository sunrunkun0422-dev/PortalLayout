"""Train one geometry-prior ablation with the same raw labels, initialization and lazy loader."""
import argparse
from pathlib import Path

from tools.train_raw_full_A_lazy_20261110 import LazyRawDataset
from portallayout.opening_benchmark.io import read_json, read_jsonl
from portallayout.opening_benchmark.training import train_head
from portallayout.utils.room_feature_cache import content_hash


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('train-labels','val-labels','cache-index','protocol','provenance','initial-head','output'):
        p.add_argument('--'+field, type=Path, required=True)
    p.add_argument('--prior', choices=('fixed','off','local'), required=True)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    source = Path(__file__).resolve().parents[1]
    training_code = [source/'portallayout/opening_benchmark'/name for name in
                     ('geometry_prior.py','training.py','model.py','resume.py')]
    training_code += [source/'tools/train_raw_full_A_lazy_20261110.py', Path(__file__)]
    train_head(read_jsonl(a.train_labels),read_jsonl(a.val_labels),read_json(a.cache_index),a.cache_index.parent,
               read_json(a.protocol),read_json(a.provenance),a.output,'A',seed=a.seed,raw_zind=True,
               device=a.device,diagnostic_allow_unverified=True,initial_head_path=a.initial_head,
               geometry_prior=a.prior,dataset_type=LazyRawDataset,early_stop_patience=3,min_epochs=10,epochs=20,
               artifact_hashes={p.name:content_hash(p) for p in training_code},resume=a.resume)
