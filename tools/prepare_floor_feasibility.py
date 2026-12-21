"""Freeze the house-level feasibility cohort and prepare prediction-blind review packages."""
import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import os

import torch

from portallayout.datasets.zind_floor_builder import build_dataset
from portallayout.opening_benchmark.data import iter_house_panos, public_input, stable_order
from portallayout.opening_benchmark.io import read_json, read_jsonl, write_jsonl
from portallayout.opening_benchmark.matcher import make_public_pairs
from portallayout.opening_benchmark.review import make_review_package
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic

R01 = Path('experiments/portallayout_design10_20261105/R01')
MATCHER = R01.parent/'R04/pipeline_seed123/diagnostic_pairs/checkpoint.pt'
CONTROL = Path('outputs/opening_recall_comparison_20261108/controlled_round_20261115')
AUX = CONTROL.parent/'opening_A_full_training_20261110/train/best.pt'
STUDY = Path('outputs/controlled_pair_study_20261122')
DEFAULT = Path('outputs/floor_feasibility_20261123')


def freeze(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with TemporaryDirectory(dir=path.parent) as tmp:
            new=Path(tmp)/'record.json'
            write_json_atomic(new,value)
            try:
                os.link(new,path)
            except FileExistsError:
                pass
    if read_json(path) != value:
        raise ValueError('frozen record differs: '+str(path))


def select_roles(partition, excluded, exposure, raw, size=10):
    roles = {'calibration': [], 'audit': []}
    for split in ('val', 'train'):
        strata = defaultdict(list)
        for house in sorted(set(partition[split])-excluded):
            if (raw/house/'zind_data.json').is_file():
                strata[exposure.get(house, 'other')].append(house)
        for houses in strata.values():
            houses.sort(key=lambda h: stable_order(123, h))
        # Round-robin through the exposure strata. Alternate roles *within* each stratum.
        counts = defaultdict(lambda: defaultdict(int))
        while any(strata.values()) and sum(map(len, roles.values())) < 2*size:
            for group in sorted(strata):
                if not strata[group]:
                    continue
                available = [r for r in roles if len(roles[r]) < size]
                if not available:
                    break
                role = min(available, key=lambda r: (counts[group][r], len(roles[r]), r))
                roles[role].append(strata[group].pop(0))
                counts[group][role] += 1
    return roles


def prepare(out, raw):
    raw = raw.resolve()
    old = read_json(R01/'cohort.json')
    previous = Path('experiments/research1_main_20261024/cohort/cohort.json')
    state = torch.load(MATCHER, map_location='cpu')['training_contract']
    if state['initialization_sha256'] is not None:
        raise ValueError('new matcher ancestor requires an exposure audit')
    excluded = {f['house_id'] for f in old['cohort']+read_json(previous)['cohort']}
    excluded.update(state['fit_houses'])
    for role in ('fit', 'selection', 'calibration', 'audit'):
        excluded.update(state['house_protocol'][role])
    partition_file = raw.parent/'zind_partition.json'
    partition = read_json(partition_file)
    exposure = {h: r for r, v in read_json(CONTROL/'split_audit.json')['roles'].items()
                for h in v['house_ids']}
    roles = select_roles(partition, excluded, exposure, raw)
    fresh=roles['calibration']+roles['audit']
    if len(set(fresh))!=20 or len(fresh)!=20 or set(fresh)&excluded:
        raise ValueError('cannot fill two disjoint ten-house downstream roles')
    sources = [partition_file, R01/'cohort.json', previous, MATCHER, CONTROL/'split_audit.json',
               Path('configs/zind_floorset_v1.json')]
    freeze(out/'house_protocol.json', dict(seed=123, fit=state['fit_houses'],
           development=old['roles']['selection'], selection=old['roles']['selection'], **roles,
           excluded_downstream=sorted(excluded), matcher_initialization='from_scratch',
           learned_pose_and_room_weights=None, backbone_exposure='unknown', source_sha256={
               str(p):content_hash(p) for p in sources}))
    new_data = (out/'floorset').resolve()
    houses = sorted(roles['calibration']+roles['audit'])
    if not houses:
        raise ValueError('no eligible calibration or audit houses')
    splits = [s for s in ('val','train') if set(houses) & set(partition[s])]
    build_dataset(raw, partition_file, new_data, read_json(sources[-1]), splits=splits,
                  houses=houses, workers=4, resume=True)
    old_root = Path(old['dataset_root'])
    records = []
    for dataset, group in ((old_root, {'development':old['roles']['selection']}), (new_data, roles)):
        inventory = read_jsonl(dataset/'index/floors.jsonl')
        for role, members in group.items():
            for house in members:
                options = [f for f in inventory if f['house_id']==house]
                if role=='development':
                    planned = next(f for f in old['cohort'] if f['house_id']==house)
                    options = [f for f in options if f['floor_uid']==planned['floor_uid']]
                if not options:
                    raise ValueError('house has no floor inventory: '+house)
                row = min(options, key=lambda f: stable_order(123, f['floor_uid']))
                path = dataset/row['input_manifest']
                if role=='development' and content_hash(path)!=old['input_manifest_sha256'][row['floor_uid']]:
                    raise ValueError('development input changed')
                records.append(dict(role=role, house_id=house, floor_id=row['floor_id'],
                    floor_uid=row['floor_uid'], dataset=str(dataset), manifest=str(path),
                    manifest_sha256=content_hash(path), observations=row['observation_count'],
                    annotated_observations=row['annotated_observation_count'], pairs=row['pair_count'],
                    frontend_exposure=exposure.get(house,'outside_controlled_manifest')))
    freeze(out/'cohort.json', dict(seed=123, raw_root=str(raw), floors=records,
           protocol_sha256=content_hash(out/'house_protocol.json')))
    return records


def review_pack(out, raw, floors, role, sample_size=400):
    dest = out/'review'/role
    members, pairs = {}, []
    for floor in floors:
        manifest = read_json(floor['manifest'])
        paths = {v['rgb']['relative_path'] for v in manifest['observations']}
        labels = [v for v in iter_house_panos(floor['house_id'], read_json(raw/floor['house_id']/'zind_data.json'))
                  if v['pano_id'] in paths]
        if {v['pano_id'] for v in labels} != paths:
            raise ValueError('incomplete review image inventory')
        pairs.extend(make_public_pairs([public_input(v) for v in labels]))
        members.update({v['pano_id']:v for v in labels})
    sample = sorted(pairs, key=lambda p:stable_order(123,p['pair_id']))[:sample_size]
    used = sorted({p[k] for p in sample for k in ('pano_a','pano_b')})
    about = dict(role=role, design='uniform unordered pairs without replacement', population=len(pairs),
                 images=len(used), sample=len(sample), cohort_sha256=content_hash(out/'cohort.json'))
    if dest.exists():
        receipt = read_json(dest/'sampling.json')
        if receipt['design_contract'] != about or content_hash(dest/'pairs.jsonl') != receipt['pairs_sha256']:
            raise ValueError('review package binding mismatch')
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)/'package'
        labels = [members[u] for u in used]
        write_jsonl(work/'pairs.jsonl', sample)
        write_jsonl(work/'inputs.jsonl', [public_input(v) for v in labels])
        write_jsonl(work/'labels.raw.jsonl', labels)
        make_review_package(labels, raw, work/'view_review')
        write_json_atomic(work/'sampling.json', dict(design_contract=about, pairs_sha256=content_hash(work/'pairs.jsonl'),
                          inputs_sha256=content_hash(work/'inputs.jsonl'), labels_sha256=content_hash(work/'labels.raw.jsonl')))
        work.rename(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--raw-root', type=Path, default=Path('../zind/data'))
    args = parser.parse_args()
    floors = prepare(args.output, args.raw_root)
    for role in ('calibration', 'audit'):
        review_pack(args.output, args.raw_root, [f for f in floors if f['role']==role], role)
        print(role, read_json(args.output/'review'/role/'sampling.json')['design_contract'], flush=True)
