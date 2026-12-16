"""Fixed single-camera star polygons for the full-input floor diagnostic only."""
import torch
if __name__ == '__main__':
    torch.cuda.init()
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon

from portallayout.continuation.inputs import ROOT,inventory,dataset,groups,save,digest,read
from experiments.polylayout_four_view import frontend


def main():
    rows=inventory()
    val=set(groups()['val'])
    views={uid:v[0] for uid,r in rows.items() if uid not in val
           for v in [dataset._views(r)] if len(v)==1}
    keys=sorted(views)
    path=ROOT/'single.json'
    contract=dict(inputs=digest(ROOT/'inputs.json'),code=digest(Path(__file__)),ids=keys)
    data=read(path) if path.exists() else dict(contract=contract,results={})
    if data['contract']!=contract:
        raise ValueError('Mismatch in single-view input contract')
    for i in range(0,len(keys),4):
        pack=keys[i:i+4]
        if all(u in data['results'] for u in pack):
            continue
        predictions=frontend.predict([views[u] for u in (pack+keys)[:4]],'cuda')
        for u,p in zip(pack,predictions):
            points=np.array(p['center'])+np.array(p['rays'])*np.array(p['extended'])[:,None]
            poly=Polygon(points)
            data['results'][u]=dict(polygon=points.tolist() if poly.is_valid else None,
                                    view_id=views[u]['id'],center=p['center'])
        if i%80==0:
            print(i,len(keys),flush=True)
            save(path,data)
    save(path,data)
    print('complete',len(data['results']))


if __name__=='__main__':
    main()
