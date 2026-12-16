"""Seed-complete room means, paired house-cluster intervals and influence checks."""
from collections import Counter,defaultdict
from statistics import mean
import numpy as np
from experiments.polylayout_four_view.evaluation import _paired
from portallayout.continuity_evidence.records import ROOT,read,groups,SEEDS,digest
from portallayout.continuity_evidence.assessment import oracle

METRICS=('iou','external','missed','extreme','legacy_false','legacy_far','over','short',
         'retention','false','truncation','restore','harm','remove','create')
LOSSES={'external','missed','extreme','legacy_false','over','short','false','truncation','harm','create'}
OFFSETS=('shift64','shift128','shift192')


def complete(a):
    return float(mean(a)) if a and None not in a else None


def paired(ref,cand,lower=False):
    ids=sorted(u for u in ref if ref[u] is not None and cand.get(u) is not None)
    pairs=[(u.split('/')[0],cand[u]-ref[u]) for u in ids]
    stats=_paired(pairs,seed=1,repeats=5000)
    if not ids:
        return stats
    if lower:
        stats['improved'],stats['worsened']=stats['worsened'],stats['improved']
    stats.update(ref=mean(ref[u] for u in ids),candidate=mean(cand[u] for u in ids))
    if stats['ref']:
        stats['relative']=stats['delta']/stats['ref']
    homes=defaultdict(list)
    for house,d in pairs:
        homes[house].append(d)
    if len(homes)>1:
        loo={h:(stats['delta']*len(pairs)-sum(x))/(len(pairs)-len(x)) for h,x in homes.items()}
        stats['leave_one_out']=[min(loo.values()),max(loo.values())]
        stats['influential']=max(loo,key=lambda h:abs(loo[h]-stats['delta']))
    return stats


def average(rows):
    x=[v for v in rows if v is not None]
    return dict(mean=mean(x) if x else None,n=len(x))


def aggregate_room(runs):
    if set(runs)!=set(map(str,SEEDS)):
        raise ValueError("Missing seed")
    result={}
    for key in next(iter(runs.values()))['choices']:
        entries=[r['values'][r['choices'][key]] if r['choices'][key] is not None else {}
                 for r in runs.values()]
        scores={k:complete([v.get(k) for v in entries]) for k in METRICS}
        for k in METRICS:
            if k+'_counts' in entries[0]:
                scores[k+'_counts']=[sum(e.get(k+'_counts',[0,0])[i] for e in entries) for i in (0,1)]
        result[key]=scores
    if all(k in result for k in OFFSETS):
        result['shift_average']={m:complete([result[k][m] for k in OFFSETS]) for m in METRICS}
    return result


def subsets(stage):
    g=groups()
    g['complex']=g['target_test']+g['hidden_test']
    keys=['test','complex','hidden_test','target_test','simple_test']
    if stage=='extended':
        keys=['target_train','target_val']
    return {k:g[k] for k in keys}


def split_audit(data,ids):
    counts=Counter()
    decision={}
    for u in ids:
        rows=data[u]
        first=rows[str(SEEDS[0])]
        gt=first['truth']
        base=first['values'][0]['iou']
        split=oracle(first['values'],1)
        if gt is not None:
            counts['eligible']+=1
            val=first['values'][gt]['iou']
            if None not in (val,base):
                counts['gt_better' if val>base+1e-8 else 'gt_worse' if val<base-1e-8 else 'gt_tied']+=1
        if split is not None and base is not None:
            delta=first['values'][split]['iou']-base
            counts['beneficial' if delta>1e-8 else 'harmful' if delta< -1e-8 else 'tie']+=1
    for key in ('distance','geo_split','aligned_split','geo','aligned'):
        correct,coverage,accuracy,used,confusion=[],[],[],[],Counter()
        for u in ids:
            runs=data[u]
            a=[]; b=[]; c=[]; d=[]
            for r in runs.values():
                truth=r['truth']
                pred=r['choices'].get(key)
                if truth is not None:
                    b.append(int(pred is not None and pred>0))
                    a.append(int(truth==pred) if pred else None)
                d.append(None if pred is None else int(pred>0))
                base=r['values'][0]['iou']
                best=oracle(r['values'],1)
                if None in (pred,base,best) or r['values'][pred]['iou'] is None:
                    c.append(None)
                    continue
                delta=r['values'][best]['iou']-base
                c.append(int((delta>0)==bool(pred)) if abs(delta)>1e-8 else None)
                if truth is not None and pred:
                    gain=r['values'][pred]['iou']-base
                    confusion[('correct_' if truth==pred else 'different_')+
                              ('gain' if gain>1e-8 else 'loss' if gain< -1e-8 else 'tie')]+=1
            correct.append(complete(a))
            coverage.append(complete(b))
            accuracy.append(complete(c))
            used.append(complete(d))
        decision[key]=dict(matched=average(correct),coverage=average(coverage),
                           split_decision=average(accuracy),split_rate=average(used),
                           joint_seed_counts=dict(confusion))
    return dict(counts=dict(counts),choices=decision)


def summarize(stage):
    archive=read(ROOT/f'results_{stage}.json')
    assert archive['gate']==digest(ROOT/'calibration.json')
    data=archive['records']
    vals={u:aggregate_room(r) for u,r in data.items()}
    methods=list(next(iter(vals.values())))
    contrasts=[('original',b) for b in methods if b!='original']
    contrasts.extend([('search','geo'),('geo','reliable'),('geo','aligned'),('reliable','aligned'),
                      ('shift_average','aligned'),('geo','upper'),('reliable','upper'),('aligned','upper')])
    if stage=='pairs':
        contrasts.extend([('geo_split','aligned_split'),('distance','aligned_split'),
                          ('truth','best_split'),('aligned','best_split')])
    result={}
    for name,ids in subsets(stage).items():
        if stage=='pairs':
            ids=list(ids)
        stats={}
        for key in methods:
            stats[key]={}
            for m in METRICS:
                r=average([vals[u][key][m] for u in ids])
                if m+'_counts' in vals[ids[0]][key] or any(m+'_counts' in vals[u][key] for u in ids):
                    r['ray_seed_counts']=[sum(vals[u][key].get(m+'_counts',[0,0])[i] for u in ids)
                                          for i in (0,1)]
                stats[key][m]=r
        effects={}
        for a,b in contrasts:
            if not {a,b}.issubset(methods):
                continue
            metrics=METRICS if (a,b) in [('original','aligned'),('reliable','aligned'),('geo','aligned')] else ['iou']
            effects[a+'>'+b]={m:paired({u:vals[u][a][m] for u in ids},{u:vals[u][b][m] for u in ids},m in LOSSES)
                                for m in metrics}
        item=dict(n=len(ids),houses=len({u.split('/')[0] for u in ids}),methods=stats,effects=effects)
        if 'aligned' in methods:
            item['changed']={a:sum(any(r['choices'][a]!=r['choices']['aligned'] for r in data[u].values())
                                   for u in ids) for a in ('original','reliable','geo')}
        if stage=='pairs':
            item['grouping']=split_audit(data,ids)
        result[name]=item
    return result,vals


def discrimination(stage):
    seeds=read(ROOT/f'discrimination_{stage}.json')
    first=seeds[str(SEEDS[0])]
    ids=list(first['ap'])
    scores={}
    macro={}
    for name in first['scores']:
        macro[name]={u:complete([r['ap'][u][name] for r in seeds.values()]) for u in ids}
        micro=[r['scores'][name]['all'] for r in seeds.values()]
        scores[name]=dict(room_ap=average(list(macro[name].values())),n=micro[0]['n'],
                          positives=micro[0]['positives'],
                          **{m:complete([r[m] for r in micro]) for m in
                             ('ap','precision','recall','false_extension','truncation','ece')})
    effects={k:paired(macro[k],macro['combined']) for k in ('backbone','controlled','reliable','shifted_train')}
    return dict(scores=scores,effects=effects),seeds
