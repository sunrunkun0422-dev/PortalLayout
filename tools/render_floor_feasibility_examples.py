"""Render inspectable development examples from frozen RGB, E3 candidates and offline links."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

from portallayout.datasets.zind_floor_dataset import iter_floor_pairs
from portallayout.opening_benchmark.circular import CircularInterval
from portallayout.opening_benchmark.data import stable_order
from portallayout.opening_benchmark.io import read_json, read_jsonl
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic
from tools.evaluate_floor_feasibility import prediction_barrier
from tools.prepare_floor_feasibility import DEFAULT


def examples(root, house=None):
    floors,barrier=prediction_barrier(root,'development')
    base=root/'evaluation/development'
    out=base/'examples'
    if house is not None:
        floors=[f for f in floors if f['house_id']==house]
        if not floors:
            raise ValueError(f'house {house!r} is outside the frozen development cohort')
        out=out/'by_house'/house
    out.mkdir(exist_ok=True,parents=True)
    cases={}
    for f in floors:
        for row in read_jsonl(base/f['floor_uid']/'pairs.jsonl'):
            s=row['ranking_zero_threshold']['E3_floor']['0.5']
            if row['proxy']=='positive' and s['top1_hit'] and row['pose']['selected']['metric_hit']:
                kind='correct_opening_and_pose'
            elif row['proxy']=='positive' and s['entered'] and not s['matched']:
                kind='true_candidates_rejected'
            elif row['proxy']=='negative' and row['matches_at_floor_threshold']:
                kind='negative_pair_accepted'
            else: continue
            rank=stable_order(123,row['pair_id'])
            if kind not in cases or rank<cases[kind][0]: cases[kind]=(rank,f,row)
    catalog={}
    raw_root=Path(read_json(root/'cohort.json')['raw_root'])
    for kind,(_,f,r) in cases.items():
        src=root/'predictions/development'/f['floor_uid']
        obs={o['observation_id']:o for o in read_jsonl(src/'observations.jsonl')}
        raw=next(p for p in read_jsonl(src/'pairs.jsonl') if p['pair_id']==r['pair_id'])
        a,b=raw['observation_a'],raw['observation_b']
        labels=Path(f['dataset'])/'labels'/f['floor_uid']
        pair=next(iter_floor_pairs(labels,[a,b]))
        links=[l for l in pair['portal_correspondences'] if l['type'] in ('door','opening')]
        ann={o['observation_id']:o for o in read_jsonl(labels/'observations_gt.jsonl')}
        chosen=max(raw['matches'],key=lambda m:m['confidence'],default={})
        fig,axes=plt.subplots(1,2,figsize=(15,4.5))
        for ax,uid,side in zip(axes,(a,b),'ab'):
            o=obs[uid]
            with Image.open(raw_root/o['image_path']) as rgb: ax.imshow(rgb,extent=(0,1,0,.5),aspect='equal')
            def draw_span(span,y,color,height):
                for lo,hi in span.pieces(): ax.add_patch(Rectangle((lo,y),hi-lo,height,color=color,linewidth=0))
            for item in o['candidates']['E3_floor']:
                interval=CircularInterval.from_record(item)
                draw_span(interval,-.025,'#456b8a',.012)
                if item['candidate_id']==chosen.get('candidate_id_'+side):
                    draw_span(interval,-.047,'#cb5e1b',.016)
            truth={l['source_interface_'+side] for l in links}
            for item in ann[uid]['interfaces_by_layout']['layout_raw']:
                if item['interface_observation_id'] in truth:
                    span=item['projection']
                    draw_span(CircularInterval(span['start_u'],(span['start_u']+span['length_u'])%1),.508,'#087a50',.016)
            ax.set(xlim=(0,1),ylim=(-.06,.535),title=Path(o['image_path']).name,yticks=[],xlabel='Panorama longitude (turns)')
        title={'correct_opening_and_pose':'Correct mutual match and relative pose',
               'true_candidates_rejected':'Both portal candidates present; no mutual match',
               'negative_pair_accepted':'Certified geometry-proxy negative with a tentative mutual match'}[kind]
        fig.suptitle(f['house_id']+' | '+title)
        fig.legend([Line2D([0],[0],color=c,lw=4) for c in ('#087a50','#456b8a','#cb5e1b')],
            ['Linked source interval (offline geometry)','All E3 candidates','Highest-confidence mutual match'],
            loc='lower center',ncol=3)
        fig.tight_layout(rect=(0,.13,1,.94))
        fig.savefig(out/(kind+'.png'),dpi=145)
        plt.close(fig)
        catalog[kind]=dict(house_id=f['house_id'],floor_uid=f['floor_uid'],pair_id=r['pair_id'],
            source_images=[obs[u]['image_path'] for u in (a,b)],source_sha256=[content_hash(raw_root/obs[u]['image_path']) for u in (a,b)],
            matches=raw['matches'],target_cells=r['ranking_zero_threshold']['E3_floor']['0.5']['target_cells'],
            weak_links=links,negative_certificate=pair['evidence'],selected_pose=r['pose']['selected'],
            evaluation_evidence='development_geometry_proxy',image=kind+'.png')
    metadata=dict(prediction_barrier=barrier,selection='lowest seed-123 hash within each stated condition',examples=catalog)
    if house is not None:
        metadata['house_id']=house
    write_json_atomic(out/'catalog.json',metadata)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--house',help='restrict examples to this development house')
    args=p.parse_args()
    examples(args.root,args.house)
