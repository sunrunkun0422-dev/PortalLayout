"""Casebook with frozen masks and scores, aligned to each original panorama."""
import argparse
import matplotlib
matplotlib.use('Agg')
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from shapely.geometry import Polygon
from shapely.ops import unary_union
from tools.plot_continuation_floor import paint, text, INK, BLUE, MUTED, MISS, EXCESS
from tools.continuity_report import csv_file, STAGES
from portallayout.continuity_evidence.records import (
    ROOT, OUT, read, sample, read_npz, room, label_path, dataset, signal)
from portallayout.continuity_evidence.pool import scores
from portallayout.continuity_evidence.probe import predict,features

plt.rcParams.update({'axes.labelcolor':INK,'text.color':INK,'xtick.color':MUTED,'ytick.color':MUTED})
RED='#b24d3e'
GOLD='#dc942d'
SKY='#4465aa'
CASES=['0528/floor_01/complete_room_'+k for k in ['01','07','03','08']]+[
       '1404/floor_02/complete_room_04','1028/floor_02/complete_room_02']
POOL=['完整序列','隔列 · 偶数起点','隔列 · 奇数起点','每四列 · 起点零','每四列 · 起点二']
PAIR=['整房直接估计','第一、第二机位同组','第一、第三机位同组','第一、第四机位同组']


def title(uid):
    h,f,r=uid.split('/')
    return f'住宅 {h}   /   {int(f[-2:])} 层 {r[-2:]} 房'


def outline(ax,p,gt,centers,box,j=None):
    paint(ax,gt.intersection(p),'#d4eee8')
    paint(ax,gt.difference(p),MISS)
    paint(ax,p.difference(gt),EXCESS)
    ax.plot(*gt.exterior.xy,color=INK,lw=1,ls='--')
    for poly in getattr(p,'geoms',[p]):
        ax.plot(*poly.exterior.xy,color=BLUE,lw=1.4)
    ax.scatter(*centers.T,color=INK,s=13,edgecolors='white',lw=.4,zorder=5)
    if j is not None:
        ax.scatter(*centers[j],color=RED,s=36,edgecolors='white',lw=.6,zorder=6)
    x,y,a,b=box
    ax.set(xlim=(x-.35,a+.35),ylim=(y-.35,b+.35),aspect='equal')
    ax.axis('off')


def case_page(stage,uid,row,gate,seed=123):
    s=sample(uid,stage)
    x=signal(uid,stage,seed,s)
    path=ROOT/'pools'/stage/str(seed)/(uid+'.json')
    candidates=read(path)['pool']
    hits=read_npz(path.with_suffix('.npz'))['hits']
    pick=row['choices']
    truth=read_npz(label_path(uid,stage))['y']
    gt=Polygon(s['polygon'])
    polys=[Polygon(v['polygons'][0]) if v['polygons'] else None for v in candidates]
    box=unary_union([gt]+[p for p in polys if p is not None]).bounds
    i=int(np.argwhere(s['view_ids']=='pano_16')[0,0]) if uid==CASES[0] and stage=='all' else int(
        np.argmax(np.nanmean(abs(hits[pick['aligned']]-hits[pick['upper']]),axis=1)))
    pid=s['view_ids'][i]
    record=room(uid)
    image=dataset.DATA/record['house_id']/record['panos'][pid]['image']
    F=features(s,x)
    probability=predict(F,read(ROOT/f'probe_{seed}.json'))[i]
    fig=plt.figure(figsize=(15,10.6))
    text(fig,.033,.955,title(uid),19,weight='bold')
    text(fig,.967,.955,f'{STAGES[stage]}   ·   {len(s["centers"])} 个机位   ·   种子 {seed}',11,MUTED,ha='right')
    text(fig,.033,.913,'虚线为标注，蓝色多估，橙色漏估。红点为下方全景的机位。每幅图下方为房间 IoU 与自动评分，评分越低越好。',11,MUTED)
    for j,p in enumerate(polys):
        pos=.112+j*.194
        ax=fig.add_axes([pos-.091,.634,.182,.199])
        if p is None:
            ax.axis('off')
            continue
        outline(ax,p,gt,s['centers'],box,i)
        text(fig,pos,.857,POOL[j],11,weight='bold',ha='center')
        val=scores(candidates[j],gate['wr'],gate['wo'])
        text(fig,pos,.61,'IoU %.2f%%    评分 %.5f'%(100*row['values'][j]['iou'],val['aligned']),10,ha='center')
        tags=[t for t,k in [('几何','geo'),('可靠性','reliable'),('分界','aligned'),('上限','upper')] if pick[k]==j]
        text(fig,pos,.58,' · '.join(tags),10,BLUE,weight='bold',ha='center')
    ax=fig.add_axes([.07,.337,.88,.205])
    with Image.open(image) as im:
        ax.imshow(im.resize((1536,768)),aspect='auto',extent=(-.5,255.5,0,1))
    ax.axis('off')
    ax.set_title(f'全景 {pid.split("_")[-1]}   /   横向位置与下方序列对应，图像纵向压缩',fontsize=10)
    ax=fig.add_axes([.07,.202,.88,.127])
    for a,lab,c in [(s['near'][i],'近端',MUTED),(s['far'][i],'远端',GOLD),
                    (hits[pick['aligned'],i],'分界评分所选轮廓',RED),(s['gt'][i],'标注墙距',BLUE)]:
        ax.plot(a,label=lab,c=c,lw=1.3)
    ax.set(xlim=(-.5,255.5),ylabel='墙距（米）')
    ax.tick_params(labelbottom=False)
    ax.legend(ncol=4,loc='upper right',framealpha=.82,fontsize=8)
    ax=fig.add_axes([.07,.052,.88,.13])
    ax.fill_between(np.arange(256),0,1,where=truth[i]==1,color='#d5ebe3',step='mid',label='标注穿越')
    ax.fill_between(np.arange(256),0,1,where=truth[i]==-1,color='#ebedf0',step='mid',label='未知')
    for a,lab,c in [(s['prob'][i],'视觉开口',GOLD),(probability,'连续性概率',BLUE),
                    (x['combined'][i,:,1],'远端可靠性',SKY)]:
        ax.plot(a,c=c,lw=1.2,label=lab)
    ax.legend(ncol=5,loc='upper right',fontsize=8)
    ax.set(xlim=(-.5,255.5),ylim=(-.03,1.05),ylabel='预测概率',xlabel='全景序列列号')
    return fig


def pair_page(uid,row):
    s=sample(uid,'four')
    p=ROOT/'pools/pairs/123'/(uid+'.json')
    values=read(p)['pool']
    polys=[unary_union([Polygon(r) for r in v['polygons']]) for v in values]
    gt=Polygon(s['polygon'])
    box=unary_union(polys+[gt]).bounds
    fig=plt.figure(figsize=(15,5.8))
    text(fig,.035,.924,title(uid),17,weight='bold')
    text(fig,.035,.835,'固定四机位    /    原版 PolyLayout，后端种子 74，评分种子 123。相同颜色的机位属于同一组。虚线为标注，橙色漏估，蓝色多估。',10,MUTED)
    for i,poly in enumerate(polys):
        ax=fig.add_axes([.015+i*.245,.23,.229,.475])
        pos=.13+i*.245
        text(fig,pos,.75,PAIR[i],11,weight='bold',ha='center')
        if not poly.is_empty:
            outline(ax,poly,gt,s['centers'],box)
            for j,center in enumerate(s['centers']):
                ax.scatter(*center,s=45,c=RED if j in (0,i) and i else SKY,ec='white',zorder=6)
                ax.annotate(str(j+1),center,xytext=(3,3),textcoords="offset points",fontsize=8,zorder=7)
            text(fig,pos,.177,'IoU %.2f%%'%(row['values'][i]['iou']*100),11,ha='center')
        tags=[t for t,k in [('几何','geo'),('开口','aligned'),('标注分组','truth'),('上限','upper')] if row['choices'][k]==i]
        text(fig,pos,.101,' · '.join(tags),10,BLUE,weight='bold',ha='center')
    return fig


def dashboard(d):
    fig,axes=plt.subplots(1,3,figsize=(15,5.65))
    fig.subplots_adjust(left=.065,right=.977,bottom=.205,top=.695,wspace=.27)
    text(fig,.032,.925,'分界语义改善了射线判别，能否改变布局选择？',18,weight='bold')
    text(fig,.032,.844,'前两图为 268 间复杂房的配对差。射线判别限有正负样本的 233 间。误差线为按住宅重采样的 95% 区间。',10,MUTED)
    for ax,stage in zip(axes[:2],['four','all']):
        e=d['layout'][stage]['complex']['effects']
        series=[d['probe'][stage]['effects']['controlled'],e['original>search']['iou'],e['reliable>aligned']['iou'],e['geo>upper']['iou']]
        for i,v in enumerate(series):
            lo,hi=np.array(v['ci95'])*100
            val=100*v['delta']
            ax.bar(i,val,color=[BLUE,SKY,RED,'#97b5cc'][i],width=.57)
            ax.vlines(i,lo,hi,color=INK,lw=1.35)
            ax.text(i,hi+.11,f'{val:+.3f}',ha='center',fontsize=9)
        ax.axhline(0,color=INK,lw=.8)
        ax.set_xticks(range(4),['分界判别\n平均精度','多次求解\n交并比','新增分界\n交并比','几何至上限\n交并比'])
        ax.set_title(STAGES[stage]+'  ·  增量（百分点）',pad=14,weight='bold')
        ax.set_ylim(-.35,4.2)
    ax=axes[2]
    for i,v in enumerate(['restore','harm','remove','create']):
        m=d['layout']['all']['complex']['methods']['aligned'][v]
        val=m['mean']*100
        ax.bar(i,val,width=.55,color=BLUE if i%2==0 else RED)
        ax.text(i,val+.52,f'{val:.2f}%',ha='center',fontsize=9)
    ax.set_title('全机位  ·  轮廓改动率（%）',pad=14,weight='bold')
    ax.set_xticks(range(4),['真实延伸\n恢复','真实延伸\n误伤','虚假延伸\n消除','虚假延伸\n新增'])
    ax.set_ylim(0,23)
    for ax in axes:
        ax.spines[['right','top']].set_visible(False)
        ax.tick_params(axis='x',labelsize=9)
    text(fig,.033,.058,'右图相对原始整房轮廓，四项分母分别为原先截断、正确延伸、穿墙多估和正确停墙的射线，不能直接相减。',9.5,MUTED)
    fig.savefig(OUT/'mechanism.png',dpi=155)
    plt.close(fig)


def main(partial):
    d=read(OUT/('interim.json' if partial else 'summary.json'))
    dashboard(d)
    table=[]
    gate=d['calibration']['selected']
    if gate is None:
        raise ValueError('No calibrated semantic ranking')
    with PdfPages(OUT/'cases.pdf') as pdf:
        for stage in ('all','four'):
            rec=read(ROOT/f'results_{stage}.json')['records']
            for u in CASES:
                for seed,r in rec[u].items():
                    blob=read(ROOT/'pools'/stage/seed/(u+'.json'))
                    for i,c in enumerate(blob['pool']):
                        a=scores(c,gate['wr'],gate['wo'])
                        table.append(dict(协议=STAGES[stage],房间=u,种子=seed,轮廓=POOL[i],
                            交并比=r['values'][i]['iou'],几何评分=a['geo'],可靠性评分=a['reliable'],
                            分界评分=a['aligned'],自动选择=r['choices']['aligned']==i,
                            真值最佳=r['choices']['upper']==i))
                fig=case_page(stage,u,rec[u]['123'],gate)
                if stage=='all' and u==CASES[0]:
                    fig.savefig(OUT/'room_0528.png',dpi=150)
                pdf.savefig(fig,dpi=125)
                plt.close(fig)
        if not partial:
            rec=read(ROOT/'results_pairs.json')['records']
            for u in CASES:
                fig=pair_page(u,rec[u]['123'])
                if u==CASES[1]:
                    fig.savefig(OUT/'garage.png',dpi=150)
                pdf.savefig(fig)
                plt.close(fig)
    csv_file('case_scores',table)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    main(p.parse_args().partial)
