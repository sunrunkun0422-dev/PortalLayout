"""Show where adaptive splitting helps, including losses and the unusable oracle."""
import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from tools.continuity_figures import BLUE,SKY,RED,MUTED,text
from portallayout.continuity_evidence.records import ROOT,OUT,read,groups


def main():
    d=read(OUT/'summary.json')['layout']['pairs']['complex']
    data=read(ROOT/'results_pairs.json')['records']
    g=groups()
    ids=g['target_test']+g['hidden_test']
    points=[]
    for u in ids:
        runs=data[u]
        scores={k:np.mean([r['values'][r['choices'][k]]['iou'] for r in runs.values()])
                for k in ('original','best_split','aligned')}
        points.append([(scores[k]-scores['original'])*100 for k in ('best_split','aligned')])
    points=np.array(sorted(points))
    fig,(ax,bx)=plt.subplots(1,2,figsize=(15,6),gridspec_kw={'width_ratios':[1.23,1]})
    fig.subplots_adjust(left=.065,right=.945,top=.72,bottom=.175,wspace=.52)
    text(fig,.031,.925,'同四张全景图，什么时候值得分组？',19,weight='bold')
    text(fig,.031,.853,'原版 PolyLayout   /   268 间复杂房   /   同一整房和三种分组候选   /   真值择优只作离线诊断',11,MUTED)
    ax.axhline(0,c=MUTED,lw=.8)
    ax.plot(points[:,0],color=SKY,label='三种拆法中的真值最佳',lw=2)
    ax.scatter(np.arange(len(points)),points[:,1],s=11,c=np.where(points[:,1]<-1e-6,RED,BLUE),alpha=.75,label='整房与分组自动择优')
    ax.set(title='相对整房直接估计的逐房差值',xlabel='按最佳拆法的增益从低到高排列',ylabel='交并比变化（百分点）')
    ax.legend(frameon=False,loc='upper left')
    cut=d['grouping']['counts']['harmful']
    ax.axvline(cut-.5,c=MUTED,lw=.8,ls=':')
    keys=['original','distance','geo_split','aligned_split','geo','aligned','upper']
    y=np.arange(len(keys))
    vals=[100*d['methods'][k]['iou']['mean'] for k in keys]
    bx.barh(y,vals,color=[MUTED,MUTED,SKY,BLUE,SKY,BLUE,'#9bb3c7'],height=.6)
    bx.set_yticks(y,['直接整房','距离分组','只分组＋几何','只分组＋开口','整房与分组＋几何','整房与分组＋开口','整房与分组真值择优'])
    bx.set(xlim=(0,82),xlabel='平均交并比（%）',title='原版后端在相同四机位下的表现')
    bx.invert_yaxis()
    for i,v in enumerate(vals):
        bx.text(v+.7,i,f'{v:.2f}',va='center',fontsize=9)
    for a in (ax,bx):
        a.spines[['right','top']].set_visible(False)
    text(fig,.032,.047,f'左图虚线左侧 {cut} 间的所有拆法均退化，右侧 {len(ids)-cut} 间至少有一种拆法改善。红点为自动择优后的退化。',10,MUTED)
    fig.savefig(OUT/'split.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    main()
