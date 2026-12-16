"""Freeze observations for both full-view room recovery and floor diagnostics."""
import torch
if __name__ == '__main__':
    torch.cuda.init()

from pathlib import Path
import json
import numpy as np

from portallayout.continuation.inputs import ROOT, groups, inventory, old, dataset, read, save, digest
from experiments.polylayout_four_view import frontend
from experiments.polylayout_continuation import data


def run():
    g = groups()
    rows = inventory()
    source = read(old.ROOT/'data_audit.json')['inputs']
    assert frontend.CHECKPOINT_SHA256 == source['weights']
    for name in ('all_rooms.jsonl','room_index.jsonl'):
        assert digest(dataset.MANIFEST/name) == source['files'][name]
    contract = dict(inputs=source, split=g, files={p.name:digest(p) for p in [
        Path(__file__), Path(frontend.__file__), Path(dataset.__file__), Path(data.__file__),
        Path(__file__).resolve().parents[1]/'portallayout/continuation/inputs.py']})
    lock = ROOT/'inputs.json'
    if lock.exists() and read(lock)!=contract:
        raise RuntimeError('Input source changed')
    save(lock,contract)
    ordered = g['calibration'] + g['selection'] + g['test']
    ordered += sorted(set(rows)-set(ordered))
    cache, entries = {}, {}
    for idx,uid in enumerate(ordered,1):
        room = rows[uid]
        views = sorted(dataset._views(room),key=lambda v:int(v['id'].split('_')[-1]))
        ids = [v['id'] for v in views]
        dst = ROOT/'all'/(uid+'.npz')
        entry = dict(views=ids, total=len(room['panos']), status='insufficient_views')
        entries[uid] = entry
        if len(views)<2:
            continue
        if not dst.exists():
            fixed = old.ROOT/'rooms'/(uid+'.npz')
            obs = {}
            if fixed.exists():
                prev = old.read_room(old.ROOT,uid)
                for i,pid in enumerate(prev['view_ids']):
                    obs[pid] = {k:prev[k][i] for k in old.OBSERVATIONS}
            pending = [v for v in views if v['id'] not in obs]
            for i in range(0,len(pending),4):
                chunk = pending[i:i+4]
                pack = (chunk+views*2)[:4]
                rgb = frontend.predict([{k:v[k] for k in ('image_path','center','rotation','camera_height_m')}
                                        for v in pack], 'cuda')
                batch = data._inputs(pack,rgb)
                for j,v in enumerate(chunk):
                    obs[v['id']] = {k:batch[k][j] for k in old.OBSERVATIONS}
            sample = {k:np.stack([obs[p][k] for p in ids]) for k in old.OBSERVATIONS}
            assert np.allclose(sample['centers'],[v['center'] for v in views])
            sample['view_ids'] = np.array(ids)
            if uid in g['test'] or uid in g['val']:
                sample.update(data._targets(room,ids,sample['centers'],sample['rays'],False))
                truth = dataset._truth(room,views)
                sample.update(polygon=np.array(room['room_polygon']),
                              regions_json=json.dumps(room['region_polygons']),
                              height_m=truth['height_m'] or np.nan)
            dst.parent.mkdir(parents=True,exist_ok=True)
            data._atomic_npz(dst,sample)
        entry.update(status='ok',sha256=digest(dst))
        if idx%30==0 or idx in (1,len(g['calibration']),210,572):
            print(idx,len(rows),uid,flush=True)
    save(ROOT/'views.json',entries)
    print('complete',len(rows),sum(len(r['views']) for r in entries.values()))


if __name__ == '__main__':
    run()
