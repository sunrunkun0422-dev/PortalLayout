"""Post-hoc endpoint audit on crossing rays, isolated from model selection."""
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from tools.continuity_figures import CASES,RED,SKY,GOLD,BLUE,MUTED,INK,text
from tools.continuity_report import csv_file,STAGES
from portallayout.continuity_evidence.records import ROOT,OUT,SEEDS,groups,sample,signal,read,read_npz,label_path
from portallayout.continuity_evidence.probe import features,predict
from portallayout.continuation.verify import targets


def diagnose(stage):
    counts=Counter()
    rooms=Counter()
    details=[]
    data=read(ROOT/f'results_{stage}.json')['records']
    coeff={seed:read(ROOT/f'probe_{seed}.json') for seed in SEEDS}
    for uid in groups()['hidden_test']:
        s=sample(uid,stage)
        truth=read_npz(label_path(uid,stage))
        gt=s['gt']
        cross=truth['y']==1
        n,f,bad=targets(s['near'],s['far'],gt,s['valid'])
        def count(k,mask):
            counts[k]+=int(mask.sum())
            rooms[k]+=int(mask.any())
        count('cross',cross)
        count('near',n&cross)
        count('far',f&cross)
        count('both',bad&cross)
        count('other',cross&~(n|f|bad))
        for seed in SEEDS:
            x=signal(uid,stage,seed,s)
            q=predict(features(s,x),coeff[seed])
            r=data[uid][str(seed)]
            path=ROOT/'pools'/stage/str(seed)/(uid+'.npz')
            h=read_npz(path)['hits']
            chosen=h[r['choices']['aligned']]
            strong=(q>=.5)&cross
            count('detected',strong)
            count('far_depth_error',strong&(s['far']-gt>2))
            count('fused_depth_error',strong&(x['depth']-gt>2))
            count('layout_error',strong&(chosen-gt>2))
            count('cross_error',cross&(chosen-gt>2))
            count('original_error',cross&(h[0]-gt>2))
            count('stop_error',(truth['y']==0)&(chosen-gt>2))
            count('valid_error',s['valid']&(chosen-gt>2))
            if stage=='all' and uid==CASES[0]:
                i=list(s['view_ids']).index('pano_16')
                for col in range(4,12):
                    details.append(dict(seed=seed,column=col,cross=int(cross[i,col]),
                        boundary=truth['distance'][i,col],wall=gt[i,col],near=s['near'][i,col],
                        far=s['far'][i,col],prob=q[i,col],far_reliable=x['combined'][i,col,1],
                        fused=x['depth'][i,col],selected=chosen[i,col],upper=h[r['choices']['upper'],i,col]))
    if details:
        csv_file('room_0528_rays',details)
        diagram(details[:8])
    return [dict(协议=STAGES[stage],事件=k,计数=v,非空房间或房间种子=rooms[k],
                 口径='射线' if k in ('cross','near','far','both','other') else '射线乘种子')
            for k,v in counts.items()]


def diagram(rows):
    cols=np.arange(4,12)
    fig,ax=plt.subplots(figsize=(11,5.65))
    fig.subplots_adjust(left=.085,right=.97,bottom=.17,top=.765)
    text(fig,.044,.93,'穿过了分界，外墙却在四米处',18,weight='bold')
    text(fig,.045,.853,'住宅 0528   /   一层 01 房   /   16 号全景   /   全部机位   /   种子 123     ·     八列均为真实穿越，近端候选更准。',10,MUTED)
    for key,title,c,ls in [('boundary','标注分界',GOLD,'o--'),('wall','标注外墙',BLUE,'-'),
                            ('near','近端候选',INK,'x:'),('far','远端候选',RED,'s--'),
                            ('selected','所选轮廓',SKY,'o-')]:
        ax.plot(cols,[r[key] for r in rows],ls,c=c,lw=2 if key=='wall' else 1.5,label=title,ms=5)
    ax.set(xlabel='环形序列列号',ylabel='距相机距离（米）',ylim=(0,15.8),xticks=cols)
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
    ax.legend(ncol=5,frameon=False,loc='upper center',fontsize=9.5)
    fig.savefig(OUT/'crossing.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    csv_file('endpoint_audit',diagnose('four')+diagnose('all'))
