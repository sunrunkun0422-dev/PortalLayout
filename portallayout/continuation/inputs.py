"""Adapters to the immutable first study. Labels never enter prediction windows."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.polylayout_continuation import common as old
from experiments.polylayout_four_view import dataset

ROOT = dataset.PROJECT / "experiments/spatial_continuation/runs/frozen"
read = lambda path: json.loads(path.read_text())
save = old.save_json
digest = old.digest
SEEDS = old.SEEDS


def groups():
    g = old.manifest(old.ROOT)
    homes = sorted({u.split('/')[0] for u in g['val']},
                   key=lambda h: hashlib.sha256(('continuation/'+h).encode()).digest())
    assert len(homes) == 118
    for name, subset in [('selection', homes[:59]), ('calibration', homes[59:])]:
        g[name] = [u for u in g['val'] if u.split('/')[0] in subset]
    return g


def inventory():
    g = groups()
    floors = {u.rsplit('/', 1)[0] for u in g['test']}
    rooms = {}
    with (dataset.MANIFEST/'all_rooms.jsonl').open('rb') as stream:
        for row in map(json.loads, (dataset.MANIFEST/'room_index.jsonl').read_text().splitlines()):
            uid = row['uid']
            if uid.rsplit('/', 1)[0] in floors or uid in g['val']:
                stream.seek(row['offset'])
                r = json.loads(stream.read(row['length']))
                assert r['uid'] == uid
                rooms[uid] = r
    return rooms


def public(sample):
    return {k:sample[k] for k in old.OBSERVATIONS}


def load(uid, mode):
    if mode == 'four':
        return old.read_room(old.ROOT, uid)
    with np.load(ROOT/'all'/(uid+'.npz'), allow_pickle=False) as data:
        return dict(data)


def windows(obs):
    centers = obs['centers']
    if len(centers) < 2:
        raise ValueError('Missing independent station')
    if len(centers) <= 4:
        return np.arange(len(centers))[None]
    return np.argsort(np.linalg.norm(centers[:,None]-centers[None],axis=-1),
                      axis=1,kind='stable')[:,:4]
