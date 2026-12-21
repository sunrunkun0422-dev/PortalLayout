"""Measure recovery of FloorSet physical links in already frozen development predictions."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from portallayout.datasets.zind_floor_dataset import iter_floor_pairs, safe_path
from portallayout.opening_benchmark.circular import CircularInterval, circular_iou
from portallayout.opening_benchmark.io import read_json, read_jsonl, write_jsonl
from portallayout.opening_benchmark.metrics import AVAILABLE, TARGETS, instance_assignment, ratio
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic


RANKERS = ('mutual', 'matcher', 'cosine', 'width_ratio')
DECIDED = {'accepted', 'no_match', 'no_candidates'}


def indexed(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError('duplicate ' + key)
    return result


def view_crosswalk(view, observation):
    """Bind each FloorSet ID to the same raw source triplet and longitude interval."""
    raw = {(i['source']['field'], str(i['source']['index'])): i for i in view['instances']
           if i['category'] in TARGETS}
    mapping = {}
    for interface in observation['interfaces_by_layout']['layout_raw']:
        if interface['kind'] not in TARGETS:
            continue
        key = tuple(interface['source'].split('/')[-2:])
        projected = interface['projection']
        item = raw.pop(key)
        start = projected['start_u']
        span = CircularInterval(start, (start + projected['length_u']) % 1.)
        if (interface['kind'] != item['category'] or interface['local_endpoints'] != item['local_endpoints']
                or circular_iou(span, CircularInterval.from_record(item)) < 1 - 1e-8):
            raise ValueError('inconsistent interval in ' + view['pano_id'])
        mapping[interface['interface_observation_id']] = item['instance_id']
    if raw:
        raise ValueError('unmapped source annotations in ' + view['pano_id'])
    return mapping


def pair_truth(pair, floor_pair, path_a, crosswalk_a, crosswalk_b):
    links = []
    for link in floor_pair['portal_correspondences']:
        if link['type'] not in TARGETS:
            continue
        a, b = crosswalk_a[link['source_interface_a']], crosswalk_b[link['source_interface_b']]
        if path_a != pair['pano_a']:
            a, b = b, a
        links.append(dict(instance_a=a, instance_b=b, kind=link['type'],
                          side=link['side_relation'], physical_id=link['physical_interface_uid']))
    if not floor_pair['supervision_masks']['room_membership']:
        label = 'room_unconfirmed'
    elif floor_pair['same_room_gt']:
        label = 'same_room'
    elif links:
        label = 'positive'
    elif floor_pair['physical_portal_label'] == 'no_shared' and floor_pair['evidence']:
        label = 'negative'
    else:
        label = 'unknown'
    return dict(**pair, label=label, links=links, floor_pair_id=floor_pair['pair_id'],
                physical_label=floor_pair['physical_portal_label'], room_scope=floor_pair['relation_scope'],
                ambiguous_links=floor_pair['ambiguous_portal_links'], negative_certificate=floor_pair['evidence'])


def load_truth(cohort, pairs, views, hashes):
    dataset = Path(cohort['dataset_root'])
    requested = {(p['pano_a'], p['pano_b']): p for p in pairs.values()}
    truth, seen = {}, set()
    for floor in cohort['cohort']:
        if floor['role'] != 'selection':
            continue
        manifest = safe_path(dataset, floor['input_manifest'])
        if content_hash(manifest) != cohort['input_manifest_sha256'][floor['floor_uid']]:
            raise ValueError('selection manifest changed')
        paths = {o['observation_id']: o['rgb']['relative_path'] for o in read_json(manifest)['observations']
                 if o['rgb']['relative_path'] in views}
        if not paths:
            continue
        if seen.intersection(paths.values()):
            raise ValueError('public view assigned to multiple floors')
        seen.update(paths.values())
        base = safe_path(dataset, 'labels/' + floor['floor_uid'])
        for name in ('floor_gt.json', 'observations_gt.jsonl', 'portal_links.jsonl'):
            hashes[str(base/name)] = content_hash(base/name)
        ids = {o['observation_id']: view_crosswalk(views[paths[o['observation_id']]], o)
               for o in read_jsonl(base/'observations_gt.jsonl') if o['observation_id'] in paths}
        for fp in iter_floor_pairs(base, list(paths)):
            a, b = fp['observation_a'], fp['observation_b']
            pair = requested.get(tuple(sorted((paths[a], paths[b]))))
            if pair is not None:
                truth[pair['pair_id']] = pair_truth(pair, fp, paths[a], ids[a], ids[b])
    if seen != set(views) or set(truth) != set(pairs):
        raise ValueError('fixed study does not align with selection floors')
    return truth


def unique_overlaps(annotations, candidates, threshold):
    """Allow duplicate proposals for one physical target, exclude candidates spanning several targets at the cutoff."""
    gt = [(x['instance_id'], CircularInterval.from_record(x)) for x in annotations]
    result = defaultdict(list)
    for item in candidates:
        span = CircularInterval.from_record(item)
        hits = [uid for uid, box in gt if circular_iou(box, span) >= threshold]
        if len(hits) == 1:
            result[hits[0]].append(item['candidate_id'])
    return dict(result)


def score_pair(truth, maps, predictions, decision):
    a, b = truth['pano_a'], truth['pano_b']
    frontend = all(predictions[k]['status'] in AVAILABLE for k in (a, b))
    row = dict(pair_id=truth['pair_id'], stratum=truth['stratum'], label=truth['label'],
               decision=decision['status'], frontend_available=frontend,
               decision_available=frontend and decision['status'] in DECIDED)
    if not frontend or truth['label'] != 'positive':
        return row
    ma, mb = maps[a], maps[b]
    targets = [(link['instance_a'], link['instance_b']) for link in truth['links']]
    cells = {(a, b) for x, y in targets for a in ma.get(x, ()) for b in mb.get(y, ())}
    row.update(side_a=any(x in ma for x, _ in targets), side_b=any(y in mb for _, y in targets),
               entry=bool(cells), target_candidate_pairs=sorted(cells))
    if row['decision_available']:
        top = dict(decision.get('forced_rankings', {}))
        if decision['status'] == 'accepted':
            top['mutual'] = decision
        ids_a, ids_b = ({v['candidate_id'] for v in predictions[k]['candidates']} for k in (a, b))
        hits = {}
        for ranker in RANKERS:
            choice = top.get(ranker)
            if choice is None:
                hits[ranker] = None
            else:
                selected = (choice['candidate_a'], choice['candidate_b'])
                if selected[0] not in ids_a or selected[1] not in ids_b:
                    raise ValueError('decision refers to a missing candidate')
                hits[ranker] = selected in cells
        row['hits'] = hits
    return row


def fraction(n, d):
    return dict(n=n, d=d, rate=ratio(n, d))


def summarize(rows):
    positives = [r for r in rows if r['label'] == 'positive' and r['frontend_available']]
    decisions = [r for r in positives if r['decision_available']]
    entered = [r for r in decisions if r['entry']]
    negatives = [r for r in rows if r['label'] == 'negative' and r['decision_available']]
    ranking = {}
    for name in RANKERS:
        hits = sum(r['hits'][name] is True for r in entered)
        ranking[name] = dict(conditional=fraction(hits, len(entered)), end_to_end=fraction(hits, len(decisions)),
                             no_choice_after_entry=sum(r['hits'][name] is None for r in entered))
    return dict(pairs=len(rows), labels=dict(Counter(r['label'] for r in rows)),
                decisions=dict(Counter(r['decision'] for r in rows)),
                frontend_available=sum(r['frontend_available'] for r in rows),
                decision_available=sum(r['decision_available'] for r in rows),
                side_hits=fraction(sum(r['side_a'] + r['side_b'] for r in positives), 2 * len(positives)),
                entry=fraction(sum(r['entry'] for r in positives), len(positives)), ranking=ranking,
                decisions_after_entry=dict(Counter(r['decision'] for r in entered)),
                accepted_on_certified_negative=fraction(sum(r['decision'] == 'accepted' for r in negatives), len(negatives)))


def paired_changes(rows, common_pairs, truth, views, out):
    """Compare budgets on identical positives. Export just the image IDs and positions for reviewers."""
    index = {(r['seed'], r['iou'], r['method'], r['pair_id']): r for r in rows}
    positives = sorted(k for k in common_pairs if truth[k]['label'] == 'positive')
    flagged, comparisons = set(), []
    for seed in sorted({r['seed'] for r in rows}):
        for iou in (.5, .7):
            for before in ('E1_equal_C', 'E2_equal_C'):
                transitions = {k: Counter() for k in ('entry', 'mutual_hit')}
                for pid in positives:
                    tight = index[seed, iou, before, pid]
                    high = index[seed, iou, 'E2_high_recall', pid]
                    for metric, a, b in [('entry', tight['entry'], high['entry']),
                                         ('mutual_hit', bool(tight['hits']['mutual']), bool(high['hits']['mutual']))]:
                        status = ('kept' if a else 'gained') if b else ('lost' if a else 'neither')
                        transitions[metric][status] += 1
                        if a != b and iou == .5:
                            flagged.add(pid)
                comparisons.append(dict(seed=seed, iou=iou, before=before, after='E2_high_recall',
                                        positive_pairs=len(positives), transitions=transitions))
    write_json_atomic(out/'paired_changes.json', comparisons)
    page = {uid: n for n, uid in enumerate(views, 1)}
    with (out/'disagreement_pairs.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['pair_id', 'house_id', 'view_number_a', 'view_number_b', 'pano_a', 'pano_b'])
        for pid in sorted(flagged):
            p = truth[pid]
            a, b = p['pano_a'], p['pano_b']
            writer.writerow([pid, p['house_id'], page[a], page[b], a, b])


def run(study, cohort_path, out):
    review = study/'review'
    hashes = {}

    def read(path, reader):
        hashes[str(path)] = content_hash(path)
        return reader(path)

    cohort = read(cohort_path, read_json)
    sampling = read(review/'sampling.json', read_json)
    views = indexed(read(review/'labels.raw.jsonl', read_jsonl), 'pano_id')
    inputs = indexed(read(review/'inputs.jsonl', read_jsonl), 'pano_id')
    pairs = indexed(read(review/'pairs.jsonl', read_jsonl), 'pair_id')
    if (sampling['role'] != 'development_selection_only' or sampling['cohort_sha256'] != hashes[str(cohort_path)]
            or sampling['pairs_sha256'] != hashes[str(review/'pairs.jsonl')]
            or sampling['input_sha256'] != hashes[str(review/'inputs.jsonl')] or set(views) != set(inputs)
            or {p[k] for p in pairs.values() for k in ('pano_a', 'pano_b')} != set(views)):
        raise ValueError('study and frozen selection manifests differ')
    truth = load_truth(cohort, pairs, views, hashes)
    strata = [(p, group) for group, ids in sampling['groups'].items() for p in ids]
    if len(strata) != len(pairs) or set(dict(strata)) != set(pairs):
        raise ValueError('invalid frozen sampling strata')
    for pid, group in strata:
        truth[pid]['stratum'] = group

    rows = []
    common_views, common_pairs = set(views), set(pairs)
    runs = []
    for seed in (123, 456, 789):
        folder = study/'frozen'/('seed' + str(seed))
        spec = read(folder/'summary.json', read_json)
        if (spec['inputs_sha256'] != sampling['input_sha256'] or spec['pairs_sha256'] != sampling['pairs_sha256']
                or spec['seed'] != seed or spec['threshold'] != 0):
            raise ValueError('frozen run and sample differ')
        runs.append(spec)
        for name in spec['methods']:
            predictions = indexed(read(folder/(name+'.predictions.jsonl'), read_jsonl), 'pano_id')
            decisions = indexed(read(folder/(name+'.decisions.jsonl'), read_jsonl), 'pair_id')
            detector = spec['detectors'].get(name, {})
            if (set(predictions) != set(views) or set(decisions) != set(pairs)
                    or any(p['source_method'] != name or any(p.get(k) != v for k, v in detector.items())
                           for p in predictions.values())
                    or (name == 'C' and hashes[str(folder/(name+'.predictions.jsonl'))] != spec['salve_sha256'])
                    or any(d['checkpoint_sha256'] != spec['matcher_sha256'] or d['ground_truth_read'] is not False
                           or d['threshold'] != 0 for d in decisions.values())):
                raise ValueError('inconsistent frozen export')
            available = {k for k, p in predictions.items() if p['status'] in AVAILABLE}
            common_views &= available
            common_pairs &= {pid for pid, p in pairs.items() if p['pano_a'] in available and p['pano_b'] in available
                             and decisions[pid]['status'] in DECIDED}
            for iou in (.5, .7):
                maps, overlaps = {}, {}
                for uid in available:
                    annotations = [v for v in views[uid]['instances'] if v['category'] in TARGETS]
                    assignments = instance_assignment(annotations, predictions[uid]['candidates'], iou)
                    maps[uid] = {v['instance_id']: [v['candidate_id']] for v in assignments}
                    overlaps[uid] = unique_overlaps(annotations, predictions[uid]['candidates'], iou)
                for pid, p in truth.items():
                    row = score_pair(p, maps, predictions, decisions[pid])
                    if p['label'] == 'positive' and row['frontend_available']:
                        alt = score_pair(p, overlaps, predictions, decisions[pid])
                        row['unique_overlap'] = {k: alt[k] for k in ('entry', 'target_candidate_pairs', 'side_a',
                                                                      'side_b', 'hits') if k in alt}
                    rows.append(dict(seed=seed, method=name, iou=iou, **row))
    for field in ('matcher_sha256', 'cache_index_sha256', 'auxiliary_sha256', 'salve_sha256', 'methods'):
        values = [set(s[field]) if field == 'methods' else s[field] for s in runs]
        if any(v != values[0] for v in values):
            raise ValueError('run controls differ: ' + field)

    summary = []
    for s in runs:
        for method in s['methods']:
            for iou in (.5, .7):
                full = [r for r in rows if (r['seed'], r['method'], r['iou']) == (s['seed'], method, iou)]
                common = [r for r in full if r['pair_id'] in common_pairs]
                alternate = [dict(r, **r.get('unique_overlap', {})) for r in common]
                summary.append(dict(seed=s['seed'], method=method, iou=iou, all_pairs=summarize(full),
                                    common=summarize(common), common_unique_overlap=summarize(alternate),
                                    common_by_stratum={
                                        group: summarize([r for r in common if r['stratum'] == group])
                                        for group in sampling['groups']}))
    write_jsonl(out/'pair_truth.jsonl', (truth[k] for k in pairs))
    write_jsonl(out/'per_pair.jsonl', rows)
    paired_changes(rows, common_pairs, truth, views, out)
    write_json_atomic(out/'summary.json', dict(role='development_selection_physical_geometry_proxy',
        seeds=[s['seed'] for s in runs], matcher_sha256=runs[0]['matcher_sha256'], threshold=0.,
        source_sha256=hashes, views=len(views), pairs=len(pairs), houses=len({p['house_id'] for p in pairs.values()}),
        common_views=len(common_views), common_pairs=len(common_pairs), excluded_pair_ids=sorted(set(pairs)-common_pairs),
        source_door_opening_intervals=sum(i['category'] in TARGETS for v in views.values() for i in v['instances']),
        results=summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('study', 'cohort', 'output'):
        parser.add_argument('--' + arg, required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('use a new output directory')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        temp = Path(staging)/'report'
        run(args.study, args.cohort, temp)
        temp.rename(args.output)
