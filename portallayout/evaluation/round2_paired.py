"""Offline, room-matched scores for fixed camera counts. No prediction runtime required."""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from portallayout.continuation import inputs
from portallayout.evaluation import benchmark_cases as bc, benchmark_geometry, benchmark_runner, round2_poly
from portallayout.evaluation.round2_metrics import room_stats


@lru_cache(maxsize=16)
def _read_version(path, mtime_ns):
    return bc.read(path)


def _read_index(path):
    # Poly publishes a growing inventory and aggregate via atomic replacements.
    return _read_version(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=1)
def _posed_counts():
    with (bc.ZIND / 'index/rooms.csv').open(encoding='utf-8-sig') as f:
        return {'/'.join(row[k] for k in ('house', 'floor', 'room')): int(row['posed'])
                for row in csv.DictReader(f) if row['split'] in ('val', 'test')}


@lru_cache(maxsize=1)
def _splits():
    return inputs.groups()


@lru_cache(maxsize=1024)
def _frozen_room(uid):
    return inputs.old.read_room(inputs.old.ROOT, uid, ('polygon', 'view_ids'))


def paired_truth(split, group, uids):
    """Score in native metres, using the exact planar labels from the previous paired run."""
    return _paired_truth(split, group, tuple(uids))


@lru_cache(maxsize=1024)
def _paired_truth(split, group, uids):
    if split == 'stanford':
        return benchmark_geometry.truth(dict(dataset='stanford', group=group, rooms=uids))
    names = {u: u.rsplit('/', 1)[1] for u in uids}
    labels = benchmark_geometry.truth(dict(dataset='zind', group=group, rooms=list(names.values())))
    result = {}
    for uid, name in names.items():
        label = labels[name]
        polygon = _frozen_room(uid)['polygon']
        # The archived paired polygons include the closing point.
        if np.array_equal(polygon[0], polygon[-1]):
            polygon = polygon[:-1]
        bc.check(len(label['xy']) == len(polygon)
                 and np.allclose(label['xy'], polygon, rtol=0, atol=1e-6),
                 'Different metric labels for ' + uid)
        result[uid] = dict(label, xy=polygon.tolist())
    return result


def _stanford_case(group, budget):
    return _read_index(bc.DEFAULT_ROOT / 'inputs/stanford' / group / (budget + '.json'))


def stanford_baselines(group, ids):
    """The historical adaptive C1 and stock area-wide PolyLayout use the official pairs."""
    case = _stanford_case(group, 'two_1')
    for uid, cameras in ids.items():
        bc.check([v['uid'] for v in case['rooms'][uid]] == cameras, 'Different pair ' + uid)
    frozen = {}
    for kind, engine in (('portal', 'portal'), ('stock', 'poly')):
        path = benchmark_runner.checkpoint(bc.DEFAULT_ROOT, case, kind)
        contract = _read_index(bc.DEFAULT_ROOT / (engine + '_contract.json'))
        data = benchmark_runner.checked_result(path, case, bc.signature(contract))['predictions']
        if kind == 'portal':
            for seed in bc.SEEDS:
                frozen['C', 'C1', int(seed)] = {u: data[seed]['C'][u] for u in ids}
        else:
            frozen['Poly', 'stock', 0] = {u: data[u] for u in ids}
    return frozen


def poly_rooms(root, split, views, ids):
    """Return validated single-room predictions. Keep unfinished rooms as None."""
    store = root / 'poly'
    name = f'{split}_{views}.json'
    replay = root / 'replay/poly'
    if name == 'test_4.json' and not (store / name).exists() and (replay / name).exists():
        if (store / 'contract.json').exists():
            bc.check(_read_index(store / 'contract.json') == _read_index(replay / 'contract.json'),
                     'B0 replay used a different PolyLayout configuration')
        store = replay
    index = store / 'inputs' / (split + '.json')
    aggregate = _read_index(store / name) if (store / name).exists() else {}
    rooms = _read_index(index) if index.exists() else {}
    spec = bc.signature(_read_index(store / 'contract.json')) if rooms else None
    output = {}
    for uid, cameras in ids.items():
        pred = None
        if uid in rooms:
            room = rooms[uid]
            bc.check(room['ids'][:int(views)] == cameras, 'Different PolyLayout views ' + uid)
            pred = round2_poly.restore(store, split, uid, int(views), room, spec)
        if uid in aggregate:
            bc.check(pred is not None and aggregate[uid] == pred, 'Unverified PolyLayout row ' + uid)
        output[uid] = pred
    return output


def _validated(root, split, views, group):
    bc.check(int(views) in round2_poly.VIEWS[split], 'Unexpected view budget')
    path = root / 'predictions' / f'{split}_{views}' / (group + '.json')
    contract = _read_index(root / 'predictions/contract.json')
    result = bc.read(path)
    ids, predictions = result['ids'], result['predictions']
    bc.check(result['run'] == bc.signature(contract) and result['checksum'] == bc.signature(predictions),
             'Invalid paired checkpoint ' + str(path))
    limit = contract['limit']
    if split == 'stanford':
        pairs = _stanford_case(group, 'two_1')['rooms']
        expected = {u: [v['uid'] for v in rows] for u, rows in pairs.items()}
        if limit:
            ordered = (u for path in sorted((bc.DEFAULT_ROOT / 'inputs/stanford').glob('area_*'))
                       for u in _stanford_case(path.name, 'two_1')['rooms'])
            expected = {u: expected[u] for u in list(ordered)[:limit] if u in expected}
        available = {u: len(rows) for u, rows in _stanford_case(group, 'all')['rooms'].items()}
    else:
        expected = {u: _frozen_room(u)['view_ids'][:int(views)].tolist()
                    for u in _splits()[split][:limit] if u.rsplit('/', 1)[0] == group}
        available = _posed_counts()
    bc.check(ids and ids == expected, 'Different paired room or view IDs ' + str(path))
    bc.check(predictions and all(rows.keys() == ids.keys() for rows in predictions.values()),
             'Incomplete paired room coverage ' + str(path))
    return ids, predictions, available


def _score(root, split, views, group, only_poly):
    views = str(views)
    ids, predictions, available = _validated(root, split, views, group)
    truth = paired_truth(split, group, list(ids))
    methods = {}
    if not only_poly:
        for key, by_room in predictions.items():
            experiment, arm = key.split('/')
            model, seed = experiment.split('_')
            methods[model, arm, int(seed)] = by_room
        if split == 'stanford':
            methods.update(stanford_baselines(group, ids))
    methods['Poly', 'room', 0] = poly_rooms(root, split, views, ids)
    rows = []
    for (model, arm, seed), by_room in methods.items():
        for uid in ids:
            pred = by_room[uid]
            meta = pred if pred is not None else {'status': 'pending'}
            base_ms = meta.get('base_ms')
            if base_ms is None and meta.get('seconds') is not None:
                base_ms = 1000. * meta['seconds']
            rows.append(dict(split=split, views=views, group=group, draw=0, uid=uid,
                             available=available[uid], model=model, arm=arm, seed=seed,
                             status=meta['status'], base_ms=base_ms, refine_ms=meta.get('refine_ms'),
                             choice=meta.get('choice'), **room_stats(pred, truth[uid])))
    return rows


def score_group(root: Path, split: str, views: str, group: str) -> list[dict]:
    """One row per arm, training seed and room for the same ordered camera set."""
    return _score(root, split, views, group, only_poly=False)


def score_poly_rooms(root: Path, split: str, views: str, group: str) -> list[dict]:
    """Refresh just the single-room Poly rows after more baselines complete."""
    return _score(root, split, views, group, only_poly=True)
