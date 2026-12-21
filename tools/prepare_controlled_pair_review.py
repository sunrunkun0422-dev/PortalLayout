"""Freeze a prediction-blind development sample for controlled opening matching."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from portallayout.datasets.zind_floor_dataset import safe_path
from portallayout.opening_benchmark.circular import CircularInterval
from portallayout.opening_benchmark.data import iter_house_panos, public_input, stable_order
from portallayout.opening_benchmark.io import read_json, write_jsonl
from portallayout.opening_benchmark.matcher import make_public_pairs
from portallayout.opening_benchmark.pair_labels import pair_review_template
from portallayout.opening_benchmark.review import make_review_package
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic


def door_histograms(label, raw):
    """Cheap appearance proxy for sampling only. Physical identity stays unknown."""
    intervals = [CircularInterval.from_record(x) for x in label['instances'] if x['category'] == 'door']
    if not intervals:
        return []
    with Image.open(safe_path(raw, label['image_relative_path'])) as image:
        rgb = np.asarray(image.convert('RGB').resize((512, 256)))[80:200]
    u = (np.arange(512) + .5) / 512
    features = []
    for interval in intervals:
        patch = rgb[:, (u - interval.start) % 1 < interval.width]
        if patch.size:
            counts = np.concatenate([np.bincount((patch[..., c] // 32).ravel(), minlength=8) for c in range(3)])
            features.append(counts / np.linalg.norm(counts))
    return features


def prepare(cohort_file, cases_file, output, per_group=20, seed=123, role="selection"):
    cohort = read_json(cohort_file)
    cases = read_json(cases_file)['cases']
    shared = {tuple(sorted((c['image_a_relative'], c['image_b_relative'])))
              for c in cases if c['role'] == role}
    labels, pairs, hist = {}, [], {}
    for floor in cohort['cohort']:
        if floor['role'] != role:
            continue
        house = floor['house_id']
        manifest = safe_path(cohort['dataset_root'], floor['input_manifest'])
        if content_hash(manifest) != cohort['input_manifest_sha256'][floor['floor_uid']]:
            raise ValueError('floor manifest changed')
        ids = {x['rgb']['relative_path'] for x in read_json(manifest)['observations']}
        house_labels = [v for v in iter_house_panos(house, read_json(Path(cohort['raw_root']) / house / 'zind_data.json'))
                        if v['pano_id'] in ids]
        if {v['pano_id'] for v in house_labels} != ids:
            raise ValueError('missing source labels')
        labels.update({v['pano_id']: v for v in house_labels})
        hist.update({v['pano_id']: door_histograms(v, cohort['raw_root']) for v in house_labels})
        pairs.extend(make_public_pairs([public_input(v) for v in house_labels]))
    order = lambda p: stable_order(seed, p['pair_id'])
    pairs.sort(key=order)
    proxy, similar = [], []
    for p in pairs:
        a, b = p['pano_a'], p['pano_b']
        if (a, b) in shared:
            proxy.append(p)
        elif labels[a]['complete_room_id'] != labels[b]['complete_room_id'] and hist[a] and hist[b]:
            similar.append((max(float(x @ y) for x in hist[a] for y in hist[b]), p))
    similar.sort(key=lambda v: (-v[0], order(v[1])))
    groups = {'shared_proxy': proxy[:per_group], 'similar_door_proxy': [p for _, p in similar[:per_group]]}
    selected = {p['pair_id'] for group in groups.values() for p in group}
    groups['same_floor_random'] = [p for p in pairs if p['pair_id'] not in selected][:per_group]
    if per_group < 1 or any(len(v) != per_group for v in groups.values()):
        raise ValueError('insufficient distinct pairs for requested strata')
    selected = sorted([p for group in groups.values() for p in group], key=order)
    used = sorted({p[k] for p in selected for k in ('pano_a', 'pano_b')})
    views = [labels[u] for u in used]
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output/'inputs.jsonl', map(public_input, views))
    write_jsonl(output/'pairs.jsonl', selected)
    write_jsonl(output/'labels.raw.jsonl', views)
    write_jsonl(output/'pairs.unreviewed.jsonl', pair_review_template(selected, views))
    make_review_package(views, cohort['raw_root'], output/'view_review')
    write_json_atomic(output/'sampling.json', dict(role='development_' + role + '_only', seed=seed,
        cohort_sha256=content_hash(cohort_file), proxy_pack_sha256=content_hash(cases_file),
        input_sha256=content_hash(output/'inputs.jsonl'), pairs_sha256=content_hash(output/'pairs.jsonl'),
        groups={k:[p['pair_id'] for p in v] for k,v in groups.items()}, images=len(views),
        houses=len({p['house_id'] for p in selected}), human_confirmed_pairs=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--role', choices=('fit','selection'), default='selection')
    parser.add_argument('--per-group', type=int, default=20)
    args = parser.parse_args()
    prepare(args.cohort, args.cases, args.output, per_group=args.per_group, role=args.role)
