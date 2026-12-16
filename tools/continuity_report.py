"""Aggregate frozen, seed-complete estimates. All tabulated ratios are fractions."""
import argparse
import csv
from statistics import mean
from pathlib import Path
from portallayout.continuity_evidence.records import ROOT, OUT, read, save, digest, SEEDS
from portallayout.continuity_evidence.summary import (
    discrimination,summarize,METRICS,OFFSETS,subsets,complete)

BASE='跨视图深度融合'
GEO=BASE+'＋多候选搜索＋几何一致性'
REL=GEO+'＋候选可靠性'
NAMES=dict(original=BASE,search=BASE+'＋多候选搜索',geo=GEO,reliable=REL,aligned=REL+'＋分界语义',
    upper=BASE+'＋真值择优',shift_average=REL+'＋错位分界均值')
for k in OFFSETS:
    NAMES[k]=REL+'＋分界环移'+k[5:]+'列'
POLY='原版布局估计'
SPLIT=dict(original=POLY+'＋整房直接估计',distance=POLY+'＋相机距离分组',
    geo_split=POLY+'＋三种分组＋几何选择',aligned_split=POLY+'＋三种分组＋开口结构选择',
    geo=POLY+'＋整房与分组＋几何选择',aligned=POLY+'＋整房与分组＋开口结构选择',
    truth=POLY+'＋标注分组',best_split=POLY+'＋真值最优分组',upper=POLY+'＋整房与分组真值择优')
for k in ('search','reliable',*OFFSETS,'shift_average'):
    SPLIT[k]=POLY+'＋整房与分组＋'+NAMES[k].split('搜索＋')[-1] if k!='search' else POLY+'＋整房与分组＋基础评分'
PROBES=dict(gap='单视图深度差异',visual='单视图深度差异＋视觉开口概率',backbone=BASE,
    interface=BASE+'＋分界监督',reliable=BASE+'＋候选可靠性监督',
    controlled=BASE+'＋双监督模型可靠性输出',combined=BASE+'＋双监督模型可靠性输出＋分界语义',
    shifted_train=BASE+'＋双监督模型可靠性输出＋错位训练分界头',raw_opening='原始视觉开口概率',
    raw_interface='原始分界头',raw_mix='原始融合比例',raw_far='原始远端可靠性',raw_boundary='原始双监督分界头')
STAGES=dict(four='固定四机位',all='全部机位',extended='扩展四机位',pairs='原版穷举分组',calibration='源校准')
SETS=dict(test='全部',complex='复杂房',hidden_test='隐藏开口标注',target_test='无开口记录',simple_test='普通房',
          target_train='前端训练涉及',target_val='前端选型涉及')
LABELS=dict(zip(METRICS,('交并比','越界面积比','漏估比','极端外伸率','旧口径误延伸率','旧口径远墙保留',
                       '整体多估率','整体截断率','真实远墙保留','实体墙误延伸','真实延伸误截断',
                       '恢复率','误伤率','消除率','新增率')))
BINS=dict(all='全部',seam='接缝',middle='非接缝',weak='弱支持',strong='强支持',occluded='部分机位几何不可见',
          unblocked='全部机位几何可见',both_bad='两端均错误',close='分界或局部墙不超过三米',
          distant='分界或局部墙超过三米',narrow='开口不足一米',normal='开口一至两米',wide='开口至少两米')


def csv_file(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def probe_table(result):
    rows=[]
    for stage in ('calibration','four','all'):
        stats,seeds=discrimination(stage)
        result['probe'][stage]=stats
        for k,fields in seeds[str(SEEDS[0])]['scores'].items():
            for name in fields:
                values=[r['scores'][k][name] for r in seeds.values()]
                if not values[0]['n']:
                    continue
                rows.append(dict(协议=STAGES[stage],判别输入=PROBES[k],分层=BINS[name],射线数=values[0]['n'],
                    正例=values[0]['positives'],**{m:complete([r[m] for r in values])
                    for m in ('ap','precision','recall','false_extension','truncation','ece')},
                    **{'风险覆盖率'+q:mean(r['risk'][q] for r in values) for q in values[0]['risk']}))
    csv_file('probe',rows)


def validate(result):
    gates=[]
    def check(name,v,goal,lower=False):
        gates.append(dict(检验=name,实测=v,目标=goal,方向='至多' if lower else '至少',
                          点估计通过=None if v is None else (v<=goal if lower else v>=goal)))
    for stage in ['four','all']:
        name=STAGES[stage]
        check(name+'分界语义逐房平均精度增量',result['probe'][stage]['effects']['controlled']['delta'],.03)
        report=result['layout'][stage]
        c=report['complex']['effects']
        if 'reliable>aligned' in c:
            check(name+'分界语义交并比增量',c['reliable>aligned']['iou']['delta'],.005)
            check(name+'对齐相对错位交并比增量',c['shift_average>aligned']['iou']['delta'],.005)
            check(name+'相对骨架的实体墙误延伸相对变化',c['original>aligned']['false'].get('relative'),-.30,True)
            check(name+'相对骨架的真实远墙保留率差',c['original>aligned']['retention']['delta'],-.01)
            check(name+'普通房交并比差',report['simple_test']['effects']['original>aligned']['iou']['delta'],-.005)
    if 'pairs' in result['layout']:
        e=result['layout']['pairs']['complex']['effects']
        check('原版自适应分组上限增量',e['original>upper']['iou']['delta'],.03)
        if 'original>aligned' in e:
            check('原版整房与分组开口选择增量',e['original>aligned']['iou']['delta'],.01)
    csv_file('gates',gates)
    return gates


def run(partial):
    result=dict(seeds=SEEDS,bootstrap=5000,calibration=read(ROOT/'calibration.json'),probe={},layout={},sources={})
    probe_table(result)
    metrics,rooms,effects=[],[],[]
    for stage in ['four','all','extended']+([] if partial else ['pairs']):
        names=SPLIT if stage=='pairs' else NAMES
        table,values=summarize(stage)
        result['layout'][stage]=table
        result['sources'][stage]=digest(ROOT/f'results_{stage}.json')
        for name,group in table.items():
            info=dict(协议=STAGES[stage],分组=SETS[name],总数=group['n'])
            for k,record in group['methods'].items():
                metrics.append(dict(info,方案=names[k],**{LABELS[m]:record[m]['mean'] for m in METRICS},
                                    **{LABELS[m]+'有效房间':record[m]['n'] for m in METRICS}))
            for pair,fields in group['effects'].items():
                a,b=pair.split('>')
                for m,r in fields.items():
                    if not r['n']:
                        continue
                    ci=r['ci95'] or [None,None]
                    loo=r.get('leave_one_out',[None,None])
                    effects.append(dict(info,参考=names[a],方案=names[b],指标=LABELS[m],有效=r['n'],住宅=r['houses'],
                        参考均值=r['ref'],方案均值=r['candidate'],差值=r['delta'],下限=ci[0],上限=ci[1],
                        改善=r['improved'],退化=r['worsened'],持平=r['tied'],逐户剔除最小=loo[0],逐户剔除最大=loo[1]))
        for uid,methods in values.items():
            for k,r in methods.items():
                rooms.append(dict(协议=STAGES[stage],房间=uid,方案=names[k],
                    **{LABELS[m]:r[m] for m in METRICS},距真值择优差=(
                    methods['upper']['iou']-r['iou'] if r['iou'] is not None else None)))
        print(stage,len(values),flush=True)
    result['gates']=validate(result)
    csv_file('metrics',metrics)
    csv_file('rooms',rooms)
    csv_file('paired',effects)
    save(OUT/('interim.json' if partial else 'summary.json'),result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    run(p.parse_args().partial)
