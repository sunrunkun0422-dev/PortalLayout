"""Run the existing RGB frontend on exactly one frozen feasibility cohort role."""
import argparse
from collections import defaultdict
from pathlib import Path

from portallayout.opening_benchmark.io import read_json, read_jsonl
from tools.predict_floor_observations import main as predict
from tools.prepare_floor_feasibility import DEFAULT


def run(root,role,device,dry_run=False):
    if role=='audit':
        from tools.review_floor_feasibility import verified_lock
        verified_lock(root)
    cohort=read_json(root/'cohort.json')
    grouped=defaultdict(list)
    for f in cohort['floors']:
        if f['role']==role:
            grouped[f['dataset']].append(f['floor_uid'])
    if not grouped: raise ValueError('empty feasibility role')
    dest=root/(role+'_cache')
    for dataset,ids in grouped.items():
        source=read_jsonl(Path(dataset)/'samples/all_panoramas.jsonl')
        splits=defaultdict(list)
        for row in source:
            if row['floor_uid'] in ids: splits[row['official_split']].append(row['floor_uid'])
        if sorted(v for vv in splits.values() for v in vv)!=sorted(ids):
            raise ValueError('frozen cohort does not match the public sample inventory')
        split=next(iter(splits)) if len(splits)==1 else 'all'
        args=['--dataset',dataset,'--raw-root',cohort['raw_root'],'--official-split',split,
              '--config','configs/controlled_floor_frontend_e3.json','--output',str(dest),
              '--device',device,'--torch-threads','2','--floor-uids',*ids]
        if dry_run: args.append('--dry-run')
        if (dest/'cache_contract.json').exists(): args.append('--resume')
        if predict(args): raise RuntimeError('floor frontend reported incomplete predictions')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--role',choices=('development','calibration','audit'),required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    run(a.root,a.role,a.device,a.dry_run)
