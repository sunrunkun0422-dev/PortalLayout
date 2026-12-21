"""Prediction-blind floor inventory and direct-adjacency review for the held-out audit."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from portallayout.opening_benchmark.io import read_json, read_jsonl
from portallayout.utils.room_feature_cache import content_hash, fingerprint, write_json_atomic
from tools.prepare_floor_feasibility import DEFAULT


def floor_catalog(root):
    floors=[]
    cohort=read_json(root/'cohort.json')
    for f in cohort['floors']:
        if f['role']!='audit': continue
        base=Path(f['dataset'])/'labels'/f['floor_uid']
        source=read_json(base/'floor_gt.json')
        annotations={x['observation_id']:x for x in read_jsonl(base/'observations_gt.jsonl')}
        rgb={v['observation_id']:v['rgb']['relative_path'] for v in read_json(f['manifest'])['observations']}
        rooms=[]
        for r in sorted(source['complete_rooms'], key=lambda v:v['room_uid']):
            views=[dict(id=u,path=rgb.get(u),name=annotations[u]['room_label']) for u in r['observation_ids']]
            rooms.append(dict(uid=r['room_uid'],polygon=r['polygon_floor_native'],views=views))
        floors.append(dict(uid=f['floor_uid'],house=f['house_id'],floor=f['floor_id'],rooms=rooms))
    return floors


def validate_export(root,record):
    bound=read_json(root/'review/audit_floor/catalog.json')
    if (bound['cohort']!=content_hash(root/'cohort.json') or
        record.get('catalog')!=fingerprint(bound) or
        not str(record.get('reviewer','')).strip() or not str(record.get('reviewed_at','')).strip()):
        raise ValueError('floor review requires the frozen catalog, reviewer and timestamp')
    floors={v['uid']:v for v in bound['floors']}
    rows=record['floors']
    if len(rows)!=len(floors) or {r['floor_uid'] for r in rows}!=set(floors):
        raise ValueError('floor review must account for every planned floor')
    for r in rows:
        if r.get('inventory_status') not in ('confirmed','disputed','unknown'):
            raise ValueError('explicit floor inventory decision required')
        ids=sorted(v['uid'] for v in floors[r['floor_uid']]['rooms'])
        relations=r['relations']
        edges={tuple(sorted(e['room_uids'])) for e in relations}
        if len(relations)!=len(edges) or edges!=set(combinations(ids,2)):
            raise ValueError('floor adjacency review must cover each unordered room pair exactly once')
        if any(e.get('label') not in ('direct','not_direct','unknown') for e in relations):
            raise ValueError('invalid or unreviewed direct adjacency')
    return {r['floor_uid']:r for r in rows}


HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>整层房间与邻接审核</title>
<style>body{font:16px system-ui;max-width:1050px;margin:2rem auto;padding:0 1rem;color:#192c32}select,input,button{font:inherit;margin:.25rem;padding:.25rem} details{border-block-start:1px solid #bbb;padding:.5rem}svg{max-width:100%;height:17rem}img{max-width:21rem}table{border-collapse:collapse}td{border-bottom:1px solid #ddd;padding:.1rem .8rem}label{display:block}</style>
<h1>整层房间与直接邻接审核</h1><p>逐层核对完整房间目录和全景归属。结合房间轮廓与全景原图，判断两个房间之间是否有直接相通的门或开口。隔窗可见、经走廊或经第三个房间到达，均不算直接相邻。证据不足时选择「无法确定」。目录有遗漏或归属错误时，在备注写明房间与图像。</p>
<label>审核人 <input id="person"></label><label>楼层 <select id="pick"></select></label><main id="main"></main>
<button id="save">导出全部楼层</button><span id="msg"></span>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
const data=JSON.parse(document.querySelector('#payload').textContent), key='floor-review-'+data.hash;
const el=(tag,parent,text)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;parent.append(e);return e};
const memory=JSON.parse(localStorage.getItem(key)||'{}'), decisions=memory.decisions||{}, pick=document.querySelector('#pick'), main=document.querySelector('#main'), person=document.querySelector('#person');
person.value=memory.person||'';function store(){localStorage.setItem(key,JSON.stringify({person:person.value,decisions}));}person.oninput=store;
const inv=[['','请选择'],['confirmed','目录与归属完整'],['disputed','存在遗漏或错误'],['unknown','无法确定']];
const adjacency=[['','请选择'],['direct','直接相邻'],['not_direct','无直接邻接'],['unknown','无法确定']];
function select(parent,items,value,change){const s=el('select',parent);for(const [v,t] of items){const o=el('option',s,t);o.value=v;} s.value=value||'';s.onchange=()=>{change(s.value);store()};}
function draw(){const f=data.floors[pick.selectedIndex], rec=decisions[f.uid]||(decisions[f.uid]={edges:{}}); main.replaceChildren();
el('h2',main,f.house+' / '+f.floor);const map=el('img',main);map.src='maps/'+f.uid+'.png';map.style.maxWidth='32rem';map.alt='带房间编号的标注平面图';
el('h3',main,'房间与全景目录');f.rooms.forEach((r,i)=>{const d=el('details',main),names=[...new Set(r.views.map(v=>v.name).filter(Boolean))].join(' / ');
el('summary',d,'R'+(i+1)+'　'+names+'　'+r.views.length+' 张全景');for(const v of r.views){const a=el('a',d);a.href=v.original;a.target='_blank';const img=el('img',a);img.src='images/'+v.id+'.jpg';img.alt=v.id;img.loading='lazy';el('small',d,v.id);}});
const il=el('label',main,'房间目录及归属 ');select(il,inv,rec.inventory_status,v=>rec.inventory_status=v);
const note=el('label',main,'备注 '),input=el('input',note);input.value=rec.note||'';input.oninput=()=>{rec.note=input.value;store()};
el('h3',main,'逐对核对直接邻接');const tab=el('table',main);for(let i=0;i<f.rooms.length;i++)for(let j=i+1;j<f.rooms.length;j++){const edge=[f.rooms[i].uid,f.rooms[j].uid].join('|'),tr=el('tr',tab);el('td',tr,'R'+(i+1)+' ↔ R'+(j+1));select(el('td',tr),adjacency,rec.edges[edge],v=>rec.edges[edge]=v);}}
data.floors.forEach(f=>el('option',pick,f.house+' / '+f.floor));pick.onchange=draw;draw();
document.querySelector('#save').onclick=()=>{const rows=[];if(!person.value.trim()){document.querySelector('#msg').textContent='请填写审核人';return;}
for(const f of data.floors){const r=decisions[f.uid]||{},edges=[];for(let i=0;i<f.rooms.length;i++)for(let j=i+1;j<f.rooms.length;j++){const ids=[f.rooms[i].uid,f.rooms[j].uid];edges.push({room_uids:ids,label:(r.edges||{})[ids.join('|')]||''});}
if(!r.inventory_status||edges.some(e=>!e.label)){document.querySelector('#msg').textContent=f.house+' 仍有未填写项';return;}
rows.push({floor_uid:f.uid,inventory_status:r.inventory_status,note:r.note||'',relations:edges});}
const url=URL.createObjectURL(new Blob([JSON.stringify({catalog:data.hash,reviewer:person.value,reviewed_at:new Date().toISOString(),floors:rows},null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='floor-review.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};</script></html>"""


def prepare(root):
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=root/'review/audit_floor'
    floors=floor_catalog(root)
    about=dict(cohort=content_hash(root/'cohort.json'),floors=floors)
    raw=Path(read_json(root/'cohort.json')['raw_root'])
    if dest.exists():
        if read_json(dest/'catalog.json')!=about: raise ValueError('floor review catalog changed')
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        d=Path(temp)/'package'
        (d/'maps').mkdir(parents=True)
        (d/'images').mkdir()
        write_json_atomic(d/'catalog.json',about)
        binding=fingerprint(about)
        for f in floors:
            fig,ax=plt.subplots(figsize=(6,5))
            for i,r in enumerate(f['rooms'],1):
                xy=r['polygon']
                if xy:
                    x,y=zip(*(xy+xy[:1]))
                    ax.plot(x,y,linewidth=1)
                    from shapely.geometry import Polygon
                    point=Polygon(xy).representative_point()
                    ax.text(point.x,point.y,'R'+str(i),ha='center',va='center',fontsize=9)
                for v in r['views']:
                    if not v['path']: continue
                    source=raw/v['path']
                    v['original']=os.path.relpath(source,dest.resolve())
                    with Image.open(source) as rgb:
                        rgb.thumbnail((650,325))
                        rgb.convert('RGB').save(d/'images'/(v['id']+'.jpg'),quality=81)
            ax.axis('equal');ax.axis('off')
            fig.savefig(d/'maps'/(f['uid']+'.png'),dpi=140,bbox_inches='tight')
            plt.close(fig)
        payload=json.dumps(dict(hash=binding,floors=floors),ensure_ascii=False).replace('<',r'\u003c')
        (d/'index.html').write_text(HTML.replace('__PAYLOAD__',payload),encoding='utf-8')
        d.rename(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT)
    prepare(p.parse_args().root)
