"""Verify provenance and completeness and export decision-level evidence."""
from pathlib import Path
from collections import Counter
from statistics import mean
from portallayout.continuity_evidence.records import (
    ROOT, PREVIOUS, OUT, SEEDS, read, save, digest,groups)
from portallayout.continuity_evidence.summary import average,complete,paired
from tools.continuity_report import csv_file,STAGES


def audit(stage):
    records=read(ROOT/f'results_{stage}.json')['records']
    ref={s:read(PREVIOUS/f'frozen/{stage}/frozen_{s}.json')['rows'] for s in SEEDS} if stage in ['four','all'] else {}
    count=Counter()
    rows=[]
    diff=[]
    for u,runs in records.items():
        for seed,record in runs.items():
            p=read(ROOT/'pools'/stage/seed/(u+'.json'))
            assert record['sha']==p['sha']
            if stage in ('four','all'):
                original=ref[int(seed)][u]['base']['iou2d']
                diff.append(abs(original-record['values'][0]['iou']))
            for i,r in enumerate(p['pool']):
                count[r['status']]+=1
                if 'unscorable' in r:
                    count['outside_or_missing']+=1
                rows.append(dict(协议=STAGES[stage],房间=u,评分种子=seed,候选顺序=i,生成状态=r['status'],
                              可自动评分='terms' in r,未覆盖机位=r.get('outside'),求解耗时秒=r['seconds'],
                              交并比=record['values'][i]['iou'],组合指纹=record['sha'],
                              多候选搜索=record['choices']['search']==i,几何选择=record['choices']['geo']==i,
                              可靠性选择=record['choices'].get('reliable')==i,
                              分界选择=record['choices'].get('aligned')==i,真值择优=record['choices']['upper']==i))
        if stage=='pairs':
            assert len({r['sha'] for r in runs.values()})==1
    return dict(rooms=len(records),candidate_seed_counts=dict(count),
                max_iou_difference=max(diff) if diff else None),rows


def pair_details():
    data=read(ROOT/'results_pairs.json')['records']
    from portallayout.continuation.inputs import old
    original={r['uid']:r for r in read(old.ROOT/'scores/B0.json')['rows']}
    diffs=[]
    grouped=[]
    status=Counter()
    hashes=set()
    eligible={}
    for uid,records in data.items():
        jobs=read(ROOT/'pairs'/(uid+'.json'))
        assert jobs['ids']==original[uid]['view_ids']
        assert len(jobs['predictions'])==7
        for k,v in jobs['predictions'].items():
            status[v['status']]+=1
            if v.get('contract'):
                hashes.add(v['contract'])
        for seed,r in records.items():
            choice=r['choices']
            ious=[v['iou'] for v in r['values']]
            if ious[0] is not None and original[uid]['iou2d'] is not None:
                diffs.append(abs(ious[0]-original[uid]['iou2d']))
            if r['truth'] is not None:
                eligible[uid]=records
            def decode(k):
                v=choice.get(k)
                if v is None:
                    return ''
                if v==0:
                    return '整房'
                return ' / '.join(' + '.join(jobs['ids'][int(j)] for j in key)
                                  for key in ('0'+str(v),''.join(str(j) for j in (1,2,3) if j!=v)))
            grouped.append(dict(房间=uid,评分种子=seed,标注分组=decode('truth'),相机距离=decode('distance'),
                 仅分组几何=decode('geo_split'),仅分组开口=decode('aligned_split'),
                 自适应几何=decode('geo'),自适应开口=decode('aligned'),最佳分组=decode('best_split'),
                 自适应上限=decode('upper'),整房交并比=ious[0],第一第二同组=ious[1],
                 第一第三同组=ious[2],第一第四同组=ious[3]))
    assert len(hashes)==1
    csv_file('groups',grouped)
    def values(key):
        return {u:complete([r['values'][r['choices'][key]]['iou'] if r['choices'].get(key) is not None else None
                            for r in runs.values()]) for u,runs in eligible.items()}
    base=values('original')
    return dict(eligible=len(eligible),jobs=dict(status),contract=sorted(hashes),matched=len(diffs)//3,
                max_original_diff=max(diffs),gt_subgroup={k:paired(base,values(k)) for k in
                          ('distance','truth','geo_split','aligned_split','geo','aligned','best_split','upper')})


def main():
    rows=[]
    details={}
    for stage in ['four','all','extended','pairs']:
        details[stage],part=audit(stage)
        rows+=part
    csv_file('candidates',rows)
    details['backend']=pair_details()
    save(OUT/'audit_report.json',details)
    print(details['backend']['jobs'],details['backend']['max_original_diff'])


if __name__=='__main__':
    main()
