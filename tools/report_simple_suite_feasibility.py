"""Publish geometry-only selection sheets and separately scored simple-floor strata."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from portallayout.evaluation.floor_metrics import aggregate_metrics
from portallayout.opening_benchmark.io import read_json, read_jsonl
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic
from tools.evaluate_floor_feasibility import MODES, prediction_barrier
from tools.prepare_simple_suite_feasibility import (DEFAULT, LOW_CORNER, REGULAR, STRICT, VERTICAL_SPACE,
                                                   WHOLE, floor_room_labels)
from tools.summarize_floor_feasibility import pair_table, pose_table, single_table

TITLES={STRICT:'全部房间规则，所有全景均标为简单',REGULAR:'全部房间规则，部分全景存在较复杂的墙角遮挡',
        WHOLE:'完整单层住宅，仅一个房间超出规则条件',LOW_CORNER:'完整单层住宅，每房最多十个有效转角'}
ROLE_NAMES={'development':'开发','calibration':'校准','audit':'审核'}


def bound_selection(root):
    cohort=read_json(root/'cohort.json')
    selection=read_json(root/'selection.json')
    if (cohort['selection_sha256']!=content_hash(root/'selection.json') or
        selection['inventory_sha256']!=content_hash(root/selection.get('inventory_path','inventory.json')) or
        cohort['protocol_sha256']!=content_hash(root/'house_protocol.json')):
        raise ValueError('simple-suite selection no longer matches the frozen cohort')
    details={(r['house_id'],r['floor_id']):r for rows in selection['assignments'].values() for r in rows}
    return cohort['floors'],details


def render_source_views(floor, raw_root, destination):
    from PIL import Image, ImageDraw

    manifest=read_json(floor['manifest'])
    paths=sorted((Path(o['rgb']['relative_path']) for o in manifest['observations']),
                 key=lambda path:int(path.stem.rsplit('_',1)[1]))
    resampling=getattr(Image,'Resampling',Image)
    columns=min(3,len(paths))
    width,height=512,256
    rows=(len(paths)+columns-1)//columns
    sheet=Image.new('RGB',(width*columns,(height+24)*rows),'white')
    draw=ImageDraw.Draw(sheet)
    for index,path in enumerate(paths):
        x=index%columns*width
        y=index//columns*(height+24)
        with Image.open(raw_root/path) as panorama:
            sheet.paste(panorama.convert('RGB').resize((width,height),resampling.LANCZOS),(x,y))
        draw.text((x+5,y+height+4),f"{floor['house_id']} / {path.stem}",fill='black')
    sheet.save(destination,quality=90)


def selection_sheets(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import numpy as np

    floors,details=bound_selection(root)
    raw_root=Path(read_json(root/'cohort.json')['raw_root'])
    record=read_json(root/'selection.json')
    source_inventory=read_json(root/record.get('inventory_path','inventory.json'))
    source_hashes={item['house']:item['source_sha256'] for item in source_inventory['houses'] if item['status']=='scanned'}
    dest=root/'selection_sheets'
    dest.mkdir(exist_ok=True)
    palette={'regular':'#c9d8dd','occluded':'#86b6d1','exception':'#e99d67'}
    catalog=[]
    with plt.rc_context({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False}):
        for group,title in TITLES.items():
            members=sorted((f for f in floors if f['stratum']==group),key=lambda f:f['house_id'])
            if not members: continue
            columns=min(len(members),3)
            rows=(len(members)+columns-1)//columns
            fig,axes=plt.subplots(rows,columns,squeeze=False,figsize=(4.2*columns,3.3*rows+1.1))
            for ax in axes.flat: ax.axis('off')
            for ax,f in zip(axes.flat,members):
                meta=details[f['house_id'],f['floor_id']]
                source=raw_root/f['house_id']/'zind_data.json'
                if content_hash(source)!=source_hashes[f['house_id']]:
                    raise ValueError('source room labels changed: '+f['house_id'])
                rooms=read_json(source)['merger'][f['floor_id']]
                labels=floor_room_labels(rooms)
                if group==LOW_CORNER and f['role']=='development':
                    render_source_views(f,raw_root,dest/(f['house_id']+'_views.jpg'))
                room_meta={r['room']:r for r in meta['details']}
                inventory=read_json(Path(f['dataset'])/'labels'/f['floor_uid']/'floor_gt.json')
                if len(inventory['complete_rooms'])!=len(room_meta): raise ValueError('source room catalog differs')
                for r in inventory['complete_rooms']:
                    source_rooms={s.split('#/merger/')[1].split('/')[1] for s in r['source_refs']}
                    if len(source_rooms)!=1: raise ValueError('room identity is ambiguous')
                    m=room_meta[source_rooms.pop()]
                    xy=r.get('polygon_floor_native')
                    if not xy: continue
                    color='exception' if m['complex_reasons'] else 'occluded' if m['occluded_views'] else 'regular'
                    ax.fill(*np.asarray(xy).T,color=palette[color],edgecolor='#283d46',linewidth=1)
                ax.set_aspect('equal',adjustable='datalim' if rows==1 else 'box')
                ax.margins(.08)
                ax.set_title(f"{f['house_id']}  ·  {f['floor_id']}  ·  {ROLE_NAMES[f['role']]}\n"
                             f"{f['rooms']} 间房 / {f['observations']} 张全景",fontsize=11)
                exceptions=[r for r in meta['details'] if r['complex_reasons']]
                catalog.append(dict(house_id=f['house_id'],floor_id=f['floor_id'],floor_uid=f['floor_uid'],
                    role=f['role'],stratum=group,official_split=meta['split'],frontend_exposure=f['frontend_exposure'],
                    annotated_house_floors=meta['annotated_floors_in_house'],rooms=f['rooms'],
                    views=f['observations'],pairs=f['pairs'],multi_view_rooms=meta['multi_view_rooms'],
                    structural_complex_rooms=meta['structural_complex_rooms'],complex_label_views=meta['occluded_views'],
                    unknown_rooms=meta['unknown_rooms'],unconfirmed_inside_views=meta['unconfirmed_inside_views'],
                    source_room_labels=' | '.join(labels),vertical_space_labels=' | '.join(s for s in labels if VERTICAL_SPACE.search(s)),
                    metric_valid=meta['metric_valid'],exception_rooms=' '.join(r['room'] for r in exceptions),
                    exception_max_corners=max((r['max_corners'] for r in exceptions),default=''),
                    exception_max_partial_spaces=max((r['parts'] for r in exceptions),default='')))
            fig.suptitle(f'{title}（{len(members)} 户）',fontsize=15,y=.985)
            fig.legend([Patch(facecolor=palette[k],edgecolor='#283d46') for k in ('regular','occluded','exception')],
                       ['规则房间，全部视角简单','规则房间，含复杂视角','保留的结构例外房间'],
                       loc='lower center',ncol=3,frameon=False)
            fig.subplots_adjust(left=.035,right=.965,bottom=.095,top={1:.76,2:.84}.get(rows,.89),wspace=.16,hspace=.68)
            fig.savefig(dest/(group+'.png'),dpi=155)
            plt.close(fig)
    with (dest/'floors.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        fields=list(catalog[0])
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(catalog)


def evaluate_groups(root,role):
    if role=='audit':
        from tools.review_floor_feasibility import verified_lock
        verified_lock(root)
    floors,barrier=prediction_barrier(root,role)
    bound_selection(root)
    base=root/'evaluation'/role
    overall=read_json(base/'summary.json')
    if overall['planned_floors']!=len(floors): raise ValueError('evaluation denominator mismatch')
    human=read_json(base/'human_grades.json') if role=='audit' and (base/'human_grades.json').is_file() else {}
    result=dict(role=role,selection_sha256=content_hash(root/'selection.json'),prediction_barrier=barrier,
                evaluation_sha256=content_hash(base/'summary.json'),diagnostic_threshold=.5,groups={})
    for name in TITLES:
        members=[f for f in floors if f['stratum']==name]
        if not members:
            continue
        pairs,singles,per_floor=[],[],[]
        metrics={m:[] for m in MODES}
        for f in members:
            uid=f['floor_uid']
            d=base/uid
            receipt=read_json(d/'receipt.json')
            if receipt['binding']['predictions']!=barrier: raise ValueError('evaluation prediction barrier mismatch')
            batch=read_jsonl(d/'pairs.jsonl')
            views=read_jsonl(d/'single.jsonl')
            if len(batch)!=f['pairs'] or len(views)!=f['observations']: raise ValueError('incomplete evaluation rows')
            pairs.extend(batch)
            singles.extend(views)
            for m in MODES: metrics[m].append(read_json(d/m/'metrics.json'))
            all_views=receipt['comparisons']['all_robust']
            grade=human.get(uid,{}).get('all_robust',all_views['grade'])
            positives=[p for p in batch if p['proxy']=='positive']
            per_floor.append(dict(house_id=f['house_id'],floor_uid=uid,floor_id=f['floor_id'],rooms=f['rooms'],
                views=len(views),pairs=len(batch),metric_valid=receipt['metric_scale_available'],grade=grade,
                cross_proxy_positive=len(positives),cross_proxy_entered=sum(p['ranking_zero_threshold']['E3_floor']['0.5']['entered'] for p in positives),
                cross_selected_50cm_10deg=sum(p['pose']['selected']['metric_hit'] is True for p in positives),
                cross_metric_evaluable=sum(p['pose']['selected']['metric_hit'] is not None for p in positives),
                iou={m:metrics[m][-1]['metrics']['overall_iou'] for m in MODES},
                true_cross_pose_edges=all_views['correct_cross_pose_edges'],correct_room_connections=all_views['correct_room_connections']))
        poses=pose_table([p for p in pairs if p['proxy']=='positive'])
        methods=sorted({k for p in pairs for k in p['ranking_zero_threshold']})
        negative=[p for p in pairs if p['proxy']=='negative']
        result['groups'][name]=dict(floors=per_floor,images=len(singles),pairs=len(pairs),
            proxy_labels=dict(Counter(p['proxy'] for p in pairs)),
            single=single_table(singles),pair_table={m:pair_table(pairs,m,'0.5') for m in methods},cross_pose=poses,
            negative_accepted_at_floor_threshold=sum(p['matches_at_floor_threshold']>0 for p in negative),
            grades=dict(Counter(row['grade']['status'] for row in per_floor)),
            floor_metrics={m:aggregate_metrics(rows) for m,rows in metrics.items()})
    write_json_atomic(base/'by_complexity.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('selection','results'))
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--role',choices=('development','audit'),default='development')
    a=p.parse_args()
    if a.action=='selection':
        selection_sheets(a.root)
    else:
        evaluate_groups(a.root,a.role)
