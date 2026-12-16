import json
import random
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from common import CFG, OUT, digest, save, write_rows
from geometry import polygon
from sampling import visibility


def fill(ax,geom,color,alpha=1):
    if geom is None or geom.is_empty:
        return
    if geom.geom_type!='Polygon':
        for g in getattr(geom,'geoms',[]):
            fill(ax,g,color,alpha)
        return
    g=orient(geom)
    paths=[MplPath(np.asarray(ring.coords),closed=True) for ring in [g.exterior,*list(g.interiors)]]
    ax.add_patch(PathPatch(MplPath.make_compound_path(*paths),facecolor=color,edgecolor='none',alpha=alpha))


def write_pair(fig,folder,name):
    folder.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf'):
        fig.savefig(folder/(name+'.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)


def draw_case(r,tags):
    uid=r['uid']; g=Polygon(r['room_polygon'])
    folder=OUT/'cases'; name=uid.replace('/','_')
    exps=r['sampling']['experiments']
    e=next((q for k in [4,2,3,6] for source in ['official','ray'] for q in exps if q['source']==source and q['k']==k),None)
    panos=r['panos']
    source=e['source'] if e else 'official'
    ids=e['pool'] if e else [i for i in r['valid_pano_ids'] if panos[i]['image_status']=='readable' and panos[i].get('visible')]
    if not ids and not e:
        ids=[i for i in r['valid_pano_ids'] if panos[i]['image_status']=='readable']
        source='ray'
    rng=random.Random(CFG['seed']+int(digest(uid.encode())[:8],16))
    selected=e['example'] if e else {'random':rng.sample(sorted(ids),min(4,len(ids))),'opening':[]}
    fig,axes=plt.subplots(2,2,figsize=(13,9),sharex=True,sharey=True)
    colors=plt.cm.Set3.colors
    pxy=np.array(g.exterior.coords)
    for idx,ax in enumerate(axes.flat):
        ax.set_aspect('equal')
        ax.plot(*pxy.T,'k-',lw=1.7,zorder=4)
        ax.set_xlabel(r['xy_unit'])
        if idx==0:
            ax.set_title('Complete-room ground truth')
        if idx==1:
            for j,(reg,xy) in enumerate(r['region_polygons'].items()):
                poly=polygon(xy)
                if poly:
                    fill(ax,poly,colors[j%len(colors)],.65)
                    pt=poly.representative_point()
                    ax.text(pt.x,pt.y,reg.replace('partial_room_','R'),fontsize=9,weight='bold',ha='center',va='center',bbox=dict(facecolor='white',edgecolor='none',alpha=.65,pad=1))
            for cat,color in [('doors','#e48619'),('openings','#d62331')]:
                for ob in r['raw_wdo'][cat]:
                    ax.plot(*np.array(ob['xy']).T,c=color,lw=3 if cat=='openings' else 2.2,zorder=5)
            ax.set_title('Partial rooms, annotated openings and stations')
        chosen=[]
        if idx>=2:
            method='random' if idx==2 else 'opening'
            chosen=selected[method]
            views=[]
            for i in chosen:
                p=panos[i]
                geom=polygon(p.get('visible')) if source=='official' else visibility(g,p['center'],[])
                if geom is not None: views.append(geom.intersection(g))
            if views:
                union=unary_union(views)
                fill(ax,g,'#f4c2b2')
                fill(ax,union,'#b4ded7')
                mean_label=f"  (mean {e['scores'][method][0]:.1%})" if e else ''
                ax.set_title(f'{method.title()}   K={len(chosen)}   area {union.area/g.area:.1%}'+mean_label)
            else:
                ax.set_title(method.title()+'   unavailable')
        if idx>0:
            for i,p in panos.items():
                if p['center'] is None: continue
                x,y=p['center']; is_selected=i in chosen
                ax.scatter(x,y,color='#1268bb' if is_selected else '#84878b',s=38 if is_selected else 15,zorder=5)
                ax.annotate(i.split('_')[-1],(x,y),xytext=(3,2),textcoords='offset points',fontsize=7,zorder=6)
    x,y,u,v=g.bounds
    camera=[p['center'] for p in panos.values() if p['center'] is not None]
    if camera:
        cam=np.array(camera); x=min(x,cam[:,0].min()); u=max(u,cam[:,0].max()); y=min(y,cam[:,1].min()); v=max(v,cam[:,1].max())
    pad=.1*max(u-x,v-y)
    axes.flat[0].set(xlim=(x-pad,u+pad),ylim=(y-pad,v+pad))
    area=r['room_area']
    area='metric unavailable' if area is None else f'{area:.2f} m²'
    readable_tags={'two_2plus2':'2+2 stations','two_3plus2':'3+2 stations','unbalanced':'unequal station counts',
        'three_or_more':'multiple regions','gain_positive':'higher guided coverage','gain_negative':'lower guided coverage',
        'gain_tie':'similar coverage','shared_axes':'shared axes','nonshared_axes':'no shared axes',
        'complex_no_opening':'complex outline without an annotated opening'}
    fig.suptitle(f"{uid}   |   {area}   |   {r['corner_count']} corners   |   {len(r['opening_ids'])} matched openings\n"+
                 f"Valid stations {list(r['region_pano_counts'].values())}   |   {source} visibility   |   "+', '.join(readable_tags[t] for t in tags),fontsize=12)
    fig.legend(handles=[Line2D([],[],color='#d62331',label='Opening'),Line2D([],[],color='#e48619',label='Door'),
        Patch(color='#b4ded7',label='Covered'),Patch(color='#f4c2b2',label='Uncovered')],loc='lower center',ncol=4)
    fig.tight_layout(rect=(0,.04,1,.91))
    write_pair(fig,folder,name)
    return name,source


def case_gallery(candidates):
    categories=['two_2plus2','two_3plus2','unbalanced','three_or_more','gain_positive','gain_tie','gain_negative',
                'shared_axes','nonshared_axes','complex_no_opening']
    rng=random.Random(CFG['seed']); ordered=sorted(candidates,key=lambda v:v['uid']);rng.shuffle(ordered)
    selected={};available=[]
    for tag in categories:
        pool=[v for v in ordered if tag in v['tags']]
        available.append(dict(category=tag,available=len(pool)))
        for v in sorted((v for v in pool if v['uid'] not in selected),key=lambda v:not v['k4'])[:4]:
            selected[v['uid']]=v
    for v in ordered:
        if len(selected)>=CFG['case_count']:break
        selected.setdefault(v['uid'],v)
    save(OUT/'cases/selection.json',dict(eligible_rooms=len(ordered),selected_rooms=len(selected),seed=CFG['seed']))
    entries=[]
    with (OUT/'manifests/all_rooms.jsonl').open('rb') as f:
        for uid,ref in selected.items():
            f.seek(ref['offset']); r=json.loads(f.read(ref['length']))
            name,source=draw_case(r,ref['tags'])
            entries.append(dict(uid=uid,tags=' '.join(ref['tags']),source=source,png=name+'.png',pdf=name+'.pdf'))
    for row in available:
        row['shown']=sum(row['category'] in ref['tags'] for ref in selected.values())
    write_rows(OUT/'cases/index.csv',entries);write_rows(OUT/'cases/categories.csv',available)
    (OUT/'cases/index.md').write_text('# 完整房间案例\n\n'+'\n\n'.join(f"- [{v['uid']}]({v['png']}) · {v['tags']}" for v in entries)+'\n')


def plots(df,exp,gains):
    folder=OUT/'figures'
    def start():
        return plt.subplots(figsize=(8,5))
    def done(fig,ax,name,title,x,y):
        ax.set(title=title,xlabel=x,ylabel=y)
        write_pair(fig,folder,name)
    for name,col,title in [('01_regions','parts','Partial rooms per complete room'),('02_stations','valid','Distinct usable stations')]:
        fig,ax=start(); dist=df[col].value_counts().sort_index()
        ax.bar(dist.index,dist.values,color='#28637a');ax.set_yscale('log')
        done(fig,ax,name,title,'Count per room','Rooms (log scale)')
    fig,ax=start()
    matrix=pd.read_csv(OUT/'statistics/d2_matrix.csv')
    q=matrix.query("split=='overall' and cohort=='two'").pivot(index='b',columns='a',values='rooms').fillna(0)
    arr=np.zeros((int(max(q.index))+1,int(max(q.columns))+1))
    for b in q.index:
        for a in q.columns:arr[int(b),int(a)]=q.loc[b,a]
    im=ax.imshow(np.log1p(arr),origin='lower',cmap='YlGnBu',aspect='auto')
    for b,a in zip(*np.where(arr>0)):
        if a<=12:ax.text(a,b,str(int(arr[b,a])),ha='center',va='center',fontsize=7,color='white' if arr[b,a]>50 else 'black')
    fig.colorbar(im,ax=ax,label='log(1 + rooms)')
    done(fig,ax,'03_opening_stations','Verified boundary in exactly two partial rooms','More stations (A)','Fewer stations (B)')
    for name,x,y,title in [('04_complexity','parts','corner_count','Partition count and geometric complexity'),
                              ('05_area','room_area','valid','Metric room area and distinct stations')]:
        fig,ax=start(); vals=df[[x,y]].dropna()
        im=ax.hexbin(vals[x],vals[y],gridsize=40,mincnt=1,bins='log',cmap='viridis')
        fig.colorbar(im,ax=ax,label='Rooms');done(fig,ax,name,title,x,y)
    q=exp.query("cohort=='two' and k==4 and n>4 and source=='official'")
    fig,ax=start(); methods=['random','fps','opening','oracle']
    ax.boxplot([q[m+'_area']*100 for m in methods],labels=methods)
    done(fig,ax,'06_coverage','Four-station budget, official visibility','Sampling method','Room mean area coverage (%)')
    fig,ax=start()
    for m in ('random','fps'):
        ax.hist(100*(q.opening_area-q[m+'_area']),bins=40,alpha=.55,label=m)
    ax.legend();done(fig,ax,'07_gain','Opening-guided sampling, paired gains','Difference in area coverage (pp)','Rooms')
    fig,ax=start()
    for i,(label,sub) in enumerate([('All',df),('Multipart',df[df.parts>1]),('S3',df[df.S3]),('S4',df[df.S4])]):
        startx=0
        for j,kind in enumerate(['M1','M2','M3','M4','M5']):
            value=100*(sub.manhattan_type==kind).mean()
            ax.barh(label,value,left=startx,color=plt.cm.Set2(j/8),label=kind if i==0 else None);startx+=value
    ax.legend(ncol=5,fontsize=8);done(fig,ax,'08_axes','Manhattan classification at 5° and 95%','Rooms (%)','Population')
    fig,ax=start()
    labels=['S0','S1','S2','S3','S4','S5','S6','S7'];tw=df[df.parts==2]
    ax.bar(labels,[tw[k].sum() for k in labels],color='#28766e')
    done(fig,ax,'09_conditions','Eligibility in exactly two partial rooms','Condition','Distinct rooms')

