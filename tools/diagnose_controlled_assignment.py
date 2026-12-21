"""Replay the frozen E2 matcher and audit the final directional No Match choice."""
import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from portallayout.opening_benchmark.io import read_json, read_jsonl, write_jsonl
from portallayout.opening_benchmark.matcher import match_external_pairs
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic


def mutual_choices(ids_a, ids_b, ab, ba, include_bin):
    """Use the production confidence and index tie breaks on fixed transport probabilities."""
    m, n = len(ids_a), len(ids_b)
    left = (ab if include_bin else ab[:, :n]).argmax(1)
    right = (ba if include_bin else ba[:, :m]).argmax(1)
    cells = [(i, int(j)) for i, j in enumerate(left) if j < n and right[j] == i]
    cells.sort(key=lambda ij: (-min(ab[ij], ba[ij[::-1]]), *ij))
    return [(ids_a[i], ids_b[j]) for i, j in cells], left, right


def trace_decision(decision, target_cells):
    targets = set(map(tuple, target_cells))
    assignment = decision.get('assignment')
    if assignment is None:
        if decision['status'] in ('accepted', 'no_match'):
            raise ValueError('missing assigned matrices')
        return dict(selected=None, ablated=None, target_ranks=[], target_directions=[], mutual_target=False)
    a, b = assignment['ids_a'], assignment['ids_b']
    ab, ba, scores = (np.asarray(assignment[k]) for k in ('conditional_ab', 'conditional_ba', 'scores'))
    choices, left, right = mutual_choices(a, b, ab, ba, True)
    alternative, _, _ = mutual_choices(a, b, ab, ba, False)
    selected = choices[0] if choices else None
    recorded = (decision['candidate_a'], decision['candidate_b']) if decision['status'] == 'accepted' else None
    if recorded != selected or len(choices) != decision.get('mutual_match_count', 0):
        raise ValueError('transport replay disagrees with production decoder')
    order = sorted(np.ndindex(scores.shape), key=lambda ij: (-scores[ij], a[ij[0]], b[ij[1]]))
    ranks = [k for k, (i, j) in enumerate(order, 1) if (a[i], b[j]) in targets]
    directions = []
    for ca, cb in sorted(targets):
        if ca not in a or cb not in b:
            directions.append(['masked', 'masked'])
            continue
        i, j = a.index(ca), b.index(cb)
        directions.append(['target' if left[i] == j else 'bin' if left[i] == len(b) else 'other',
                           'target' if right[j] == i else 'bin' if right[j] == len(a) else 'other'])
    return dict(selected=selected, ablated=alternative[0] if alternative else None, target_ranks=ranks,
                target_directions=directions, mutual_target=bool(set(choices) & targets))


def summarize(rows):
    known = [r for r in rows if r['label'] == 'positive']
    entered = [r for r in known if r['targets']]
    negatives = [r for r in rows if r['label'] == 'negative']
    def correct(row, key):
        return row[key] is not None and list(row[key]) in row['targets']
    return dict(pairs=len(rows), positives=len(known), entered=len(entered), negatives=len(negatives),
                top_k={k:sum(bool(r['target_ranks']) and min(r['target_ranks']) <= k for r in entered)
                       for k in (1, 3, 5)}, cells_at_most_three=sum(r['real_cells'] <= 3 for r in entered),
                mutually_linked=sum(r['mutual_target'] for r in entered),
                selected_hit=sum(correct(r, 'selected') for r in known),
                ablated_hit=sum(correct(r, 'ablated') for r in known),
                gained=sum(correct(r, 'ablated') and not correct(r, 'selected') for r in known),
                lost=sum(correct(r, 'selected') and not correct(r, 'ablated') for r in known),
                negative_accepted=sum(r['selected'] is not None for r in negatives),
                negative_ablated_accepted=sum(r['ablated'] is not None for r in negatives),
                target_cell_direction_counts=dict(Counter('/'.join(d) for r in entered for d in r['target_directions'])))


def run(study, geometry, matcher, device, out):
    torch.set_num_threads(2)
    previous = read_json(geometry/'summary.json')
    previous_hashes = {Path(p).resolve(): digest for p, digest in previous['source_sha256'].items()}
    evidence = read_jsonl(geometry/'per_pair.jsonl')
    excluded = set(previous['excluded_pair_ids'])
    pairs = read_jsonl(study/'review/pairs.jsonl')
    cache = study/'cache'
    index = read_json(cache/'index.json')
    checkpoint_hash = content_hash(matcher)
    hashes = {str(p): content_hash(p) for p in (geometry/'summary.json', geometry/'per_pair.jsonl',
              study/'review/pairs.jsonl', cache/'index.json', matcher)}
    rows, reports = [], []
    for seed in previous['seeds']:
        base = study/'frozen'/('seed' + str(seed))
        spec = read_json(base/'summary.json')
        aux = read_jsonl(base/'auxiliary.jsonl')
        if (checkpoint_hash != spec['matcher_sha256'] or content_hash(cache/'index.json') != spec['cache_index_sha256']
                or content_hash(study/'review/pairs.jsonl') != spec['pairs_sha256']
                or any(p['checkpoint_sha256'] != spec['auxiliary_sha256'] for p in aux)):
            raise ValueError('frozen configuration mismatch')
        hashes[str(base/'auxiliary.jsonl')] = content_hash(base/'auxiliary.jsonl')
        for method in ('E2_equal_C', 'E2_high_recall'):
            pred, frozen = (base/(method + ext) for ext in ('.predictions.jsonl', '.decisions.jsonl'))
            for p in (pred, frozen, base/'summary.json'):
                hashes[str(p)] = content_hash(p)
                if hashes[str(p)] != previous_hashes[p.resolve()]:
                    raise ValueError('geometry result and replay input differ: ' + str(p))
            replay = match_external_pairs(pairs, read_jsonl(pred), aux, index, cache, matcher, 0., device,
                diagnostic_allow_unverified=True, report_assignment=True, report_rankings=True)
            traces = {d['pair_id']: d for d in replay}
            for d in read_jsonl(frozen):
                replayed = traces[d['pair_id']]
                if any(d.get(k) != replayed.get(k) for k in ('status', 'candidate_a', 'candidate_b', 'mutual_match_count')):
                    raise ValueError('frozen mutual decision changed')
                for k, v in d.get('forced_rankings', {}).items():
                    if any(replayed['forced_rankings'][k][s] != v[s] for s in ('candidate_a', 'candidate_b')):
                        raise ValueError('frozen ranking changed')
            write_jsonl(out/('seed%d_%s.jsonl' % (seed, method)), replay)
            for mode in ('one_to_one', 'unique_overlap'):
                group = []
                for e in evidence:
                    if e['iou'] != .5 or e['seed'] != seed or e['method'] != method or e['pair_id'] in excluded:
                        continue
                    d = traces[e['pair_id']]
                    targets = (e.get('unique_overlap', {}) if mode == 'unique_overlap' else e).get('target_candidate_pairs', [])
                    data = trace_decision(d, targets)
                    raw_top = d.get('forced_rankings', {}).get('matcher', {})
                    if (1 in data['target_ranks']) != ([raw_top.get('candidate_a'), raw_top.get('candidate_b')] in targets):
                        raise ValueError('raw ranking disagrees with frozen decoder')
                    group.append(dict(seed=seed, method=method, mode=mode, pair_id=e['pair_id'], label=e['label'],
                                      status=d['status'], targets=targets, real_cells=raw_top.get('scorable_cells', 0), **data))
                if len(group) != previous['common_pairs'] or any(r['status'] not in ('no_candidates','no_match','accepted') for r in group):
                    raise ValueError('invalid common coverage')
                rows.extend(group)
                reports.append(dict(seed=seed, method=method, mode=mode, **summarize(group)))
    write_jsonl(out/'per_pair.jsonl', rows)
    write_json_atomic(out/'summary.json', dict(role='selection_geometry_proxy', device=device,
                      iou=.5, threshold=0., source_sha256=hashes, results=reports))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('study', 'geometry', 'matcher', 'output'):
        parser.add_argument('--'+arg, required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('use a fresh output directory')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        temp = Path(staging)/'report'
        run(args.study, args.geometry, args.matcher, args.device, temp)
        temp.rename(args.output)
