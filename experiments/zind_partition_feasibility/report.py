import csv
import json
import math
from collections import Counter, defaultdict
from itertools import combinations, product

import numpy as np
import pandas as pd

from common import CFG, OUT, read, save, write_jsonl, write_rows

STAT=OUT/'statistics'
MAN=OUT/'manifests'
METRICS=('area','wall','corner','worst')
SPLITS=('train','val','test','overall')


def subsets(df):
    for s in SPLITS:
        yield s,df if s=='overall' else df[df.split==s]


def scalar(r):
    p=r['panos']; graph=r['graph']; counts=list(r['region_pano_counts'].values())
    flags=r['eligibility_flags']; geo=r['geometry']; cuts=[c for c in graph['cuts'] if c['valid'] and len(c['edge_ids'])==1]
    feasible=[sorted(c['counts'],reverse=True) for c in cuts]
    widths=[graph['side_openings'][i]['width'] for i,j in graph['pairs']]
    return dict(uid=r['uid'],house=r['house_id'],floor=r['house_id']+'/'+r['floor_id'],split=r['split'],
        parts=len(counts),n=len(p),primary=len(r['primary_pano_ids']),secondary=len(r['secondary_pano_ids']),
        pose=sum(q['pose_ok'] for q in p.values()),pose_image=sum(q['pose_ok'] and q['image_status']!='missing' for q in p.values()),
        readable=sum(q['image_status']=='readable' for q in p.values()),valid=len(r['valid_pano_ids']),
        valid_image=sum(q['valid'] and q['image_status']=='readable' for q in p.values()),
        metric=r['scale_meters_per_coordinate'] is not None,geometry_ok=r['room_polygon'] is not None,
        **{k:r['raw_wdo_counts'].get(k,0) for k in ('openings','doors','windows')},
        sides=len(graph['side_openings']),matched=len(graph['pairs']),unpaired=sum(s['status']!='matched' for s in graph['side_openings']),
        valid_cuts=len(cuts),joint=sum(c['valid'] and len(c['edge_ids'])>1 for c in graph['cuts']),
        connected=graph['connected'],chain=graph['chain'],branch=graph['branch'],parallel=graph['parallel'],cycle=graph['cycle'],
        union_iou=graph['union_iou'],width=np.mean(widths) if widths and widths[0] is not None else None,
        region_counts=json.dumps(counts),min_stations=min(counts,default=0),max_stations=max(counts,default=0),
        mean_stations=np.mean(counts) if counts else None,station_cv=np.std(counts)/np.mean(counts) if sum(counts) else None,
        zero_regions=counts.count(0),one_regions=counts.count(1),two_plus_regions=sum(n>=2 for n in counts),
        exact22=[2,2] in feasible,exact32=[3,2] in feasible,atleast32=any(a>=3 and b>=2 for a,b in feasible),
        shared=r['shared_manhattan'],manhattan_type=r['manhattan_type'],**flags,**geo)


def nentities(df):
    return dict(rooms=len(df),houses=df.house.nunique(),floors=df.floor.nunique())


def condition_table(df):
    rows=[]
    for split,group in subsets(df):
        for cohort,den in [('all',group),('two',group[group.parts==2]),('multi3',group[group.parts>=3])]:
            for key in ['all_rooms','S0','S1','S2','S3','S4','S5','S6','S7','exact22','exact32','atleast32','S3_shared']:
                select=den if key=='all_rooms' else den[den.S3 & den.shared] if key=='S3_shared' else den[den[key]]
                multi=int((group.parts>=2).sum())
                row=dict(split=split,cohort=cohort,condition=key,**nentities(select),
                         fraction_all=len(select)/len(group) if len(group) else None,
                         fraction_multi=(select.parts>=2).sum()/multi if multi else None,
                         candidate_cuts=select.valid_cuts.sum())
                for k in CFG['budgets']:
                    row['unrestricted_K'+str(k)]=sum(math.comb(int(n),k) for n in select.valid if n>=k)
                rows.append(row)
    return rows


def first_report(jobs):
    STAT.mkdir(parents=True,exist_ok=True)
    scalars=[]; houses=[]; failures=[]; cuts=[]; issues=[]; openrows=[]; regimes=[]; directions=[]
    for h,split in jobs:
        data=read(OUT/'cache/rooms'/(h+'.json.gz'))
        floors=data['floors']
        houses.append(dict(house=h,split=split,floors=len(floors),metric_floors=sum(bool(v and v>0) for v in floors.values()),ok='error' not in data))
        if 'error' in data:
            failures.append(dict(house=h,error=data['error']))
        for r in data['rows']:
            rec=scalar(r); scalars.append(rec)
            common=dict(uid=r['uid'],house=h,floor=rec['floor'],split=split,parts=rec['parts'])
            issues.extend(dict(**common,reason=reason,entity=entity) for reason,entity in r['anomalies'])
            graph=r['graph']
            # Each side belongs to exactly one verified shared or unmatched candidate.
            for idx,s in enumerate(graph['side_openings']):
                openrows.append(dict(**common,side=idx,region=s['region'],observations=len(s['panos']),status=s['status'],
                    issue=('' if s['status']=='matched' else 'ambiguous_correspondence' if s['status']=='ambiguous'
                           else 'no_supporting_raw_wall' if s['wall_fraction'] is None else 'no_unique_valid_opposite_observation'),
                    width_m=s['width'],wall_fraction=s['wall_fraction'],paired_with=next((j if idx==i else i for i,j in graph['pairs'] if idx in (i,j)),None)))
            for i,j in graph['pairs']:
                a,b=[graph['side_openings'][idx]['region'] for idx in (i,j)]
                sa,sb=(r['region_areas'][k] for k in (a,b))
                regimes.append(dict(**common,left=a,right=b,area_a=sa,area_b=sb,area_ratio=min(sa,sb)/max(sa,sb) if sa and sb else None,
                    width_m=graph['side_openings'][i]['width'],stations_a=r['region_pano_counts'][a],stations_b=r['region_pano_counts'][b]))
            for idx,c in enumerate(graph['cuts']):
                a,b=sorted(c['counts'],reverse=True)
                cuts.append(dict(**common,cut_id=idx,joint=len(c['edge_ids'])>1,valid=c['valid'],a=a,b=b,
                    combinations_2plus2=math.comb(a,2)*math.comb(b,2),sides=json.dumps(c['sides']),edge_ids=json.dumps(c['edge_ids'])))
            for rule,m in r['manhattan'].items():
                deg,req=map(float,rule.split('/'))
                angles=[v for k,v in r['dominant_directions'].items() if k!='whole']
                diffs=[abs((a-b+45)%90-45) for a,b in combinations(angles,2)]
                directions.append(dict(**common,rule=rule,kind=m['kind'],whole_fraction=m['whole'],whole_pass=m['whole']>=req-1e-9 if m['whole'] is not None else None,
                    local_pass=sum(v>=req-1e-9 for v in m['local'].values()),local_known=len(m['local']),
                    max_angle_difference=max(diffs,default=None),S3=rec['S3'],S4=rec['S4']))
    from audit import field_audit
    known=field_audit(jobs)
    df=pd.DataFrame(scalars)
    df['opening_annotation_known']=df.uid.map(known).fillna(False)
    assert df.uid.is_unique
    df.to_csv(STAT/'rooms.csv',index=False)
    write_rows(STAT/'house_inventory.csv',houses); write_rows(OUT/'logs/house_failures.csv',failures)
    write_rows(STAT/'openings_by_side.csv',openrows); write_rows(STAT/'shared_openings.csv',regimes)
    write_rows(STAT/'boundaries.csv',cuts); write_rows(OUT/'logs/anomalies.csv',issues)
    write_rows(STAT/'anomaly_counts.csv',[dict(reason=k,count=v) for k,v in Counter(x['reason'] for x in issues).most_common()])
    write_rows(STAT/'manhattan_rooms.csv',directions)
    cdf=pd.DataFrame(cuts)
    cd=cdf[cdf.valid & ~cdf.joint] if not cdf.empty else cdf
    d2=[]
    for split,d in subsets(cd):
        for cohort,sub in [('two',d[d.parts==2]),('multi3',d[d.parts>=3])]:
            for (a,b),sub2 in sub.groupby(['a','b']):
                d2.append(dict(split=split,cohort=cohort,a=a,b=b,candidates=len(sub2),rooms=sub2.uid.nunique(),houses=sub2.house.nunique()))
    write_rows(STAT/'d2_matrix.csv',d2)
    focus=[]
    for s,d in subsets(cd):
        for cohort,sub in [('two',d[d.parts==2]),('multi3',d[d.parts>=3])]:
            for a,b in [(1,1),(2,1),(2,2),(3,1),(3,2),(3,3),(4,1),(4,2),(4,3),('4+','4+')]:
                z=sub[(sub.a>=4)&(sub.b>=4)] if a=='4+' else sub[(sub.a==a)&(sub.b==b)]
                focus.append(dict(split=s,cohort=cohort,a=a,b=b,candidates=len(z),rooms=z.uid.nunique(),houses=z.house.nunique()))
    write_rows(STAT/'d2_requested_bins.csv',focus)

    gates=condition_table(df)
    write_rows(STAT/'eligibility.csv',gates)
    base=[]; b1=[]; b2=[]; b3=[]; d1=[]
    for split,g in subsets(df):
        hs=[v for v in houses if split=='overall' or v['split']==split]
        base.append(dict(split=split,houses=len(hs),parsed=sum(x['ok'] for x in hs),floors=sum(x['floors'] for x in hs),
            metric_floors=sum(x['metric_floors'] for x in hs),rooms=len(g),geometry_ok=g.geometry_ok.sum(),
            **{k:g[k].sum() for k in ['parts','n','primary','secondary','openings','doors','windows','sides','matched']}))
        for n in [1,2,3,4,5,6]:
            q=g[g.parts==n] if n<6 else g[g.parts>=n]
            b1.append(dict(split=split,parts=str(n) if n<6 else '6+',**nentities(q),fraction=len(q)/len(g)))
        for low,high in [(0,3),(4,4),(5,6),(7,8),(9,12),(13,16),(17,100000)]:
            q=g[g.corner_count.between(low,high)]
            b2.append(dict(split=split,corner_min=low,corner_max=high,rooms=len(q),mean_panos=q.n.mean(),mean_parts=q.parts.mean()))
        valid=g[g.geometry_ok & g.opening_annotation_known]
        for name,sub in [('single',valid[valid.parts==1]),('multi',valid[valid.parts>1]),('all',valid)]:
            b3.append(dict(split=split,group=name,rooms=len(sub),complex=int((sub.complex==True).sum()),
                complex_without_opening=int(((sub.complex==True)&(sub.openings==0)).sum()),
                simple_with_opening=int(((sub.complex==False)&(sub.openings>0)).sum()),
                mean_corners=sub.corner_count.mean(),mean_area=sub.room_area.mean(),
                coverage_complex=(sub[sub.complex==True].openings>0).mean()))
        for view in ['primary','n','pose','pose_image','valid','valid_image']:
            for low,high in [(i,i) for i in range(7)]+[(7,10),(11,100000)]:
                q=g[g[view].between(low,high)]
                d1.append(dict(split=split,pool=view,min_count=low,max_count=high,rooms=len(q),
                               multipart=(q.parts>1).sum(),valid_boundary=q.S1.sum()))
    for name,records in [('a_base',base),('b1_parts',b1),('b2_corners',b2),('b3_complexity',b3),('d1_stations',d1)]:
        write_rows(STAT/(name+'.csv'),records)
    (OUT/'abcd.md').write_text('# A–D 首批结果\n\n'+mdtable(pd.DataFrame(base))+ '\n\n## 恰有两个子区的房间\n\n'+
        mdtable(pd.DataFrame(gates).query("cohort=='two'").pivot(index='condition',columns='split',values='rooms').reset_index())+'\n')
    print('A-D ready',base[-1],flush=True)


def mdtable(df):
    def fmt(x):
        if pd.isna(x):
            return '—'
        return ('%.4f'%x).rstrip('0').rstrip('.') if isinstance(x,(float,np.floating)) else str(x)
    return '\n'.join(['| '+' | '.join(map(str,df.columns))+' |','|'+'---|'*len(df.columns)]+[
        '| '+' | '.join(fmt(x) for x in row)+' |' for row in df.itertuples(index=False,name=None)])


def supervision_counts(r):
    by=r['region_pano_counts']
    valid_ids=r['valid_pano_ids']
    complete=all(r['region_polygons'].values()) and bool(r['room_polygon'])
    within=sum(math.comb(n,2) for n in by.values()) if complete else 0
    across=math.comb(len(valid_ids),2)-within if complete else 0
    return dict(within_region=within,across_region=across,known=complete,
                verified_boundaries=sum(c['valid'] and len(c['edge_ids'])==1 for c in r['graph']['cuts']))


def stream_products(jobs):
    from contextlib import ExitStack
    MAN.mkdir(parents=True,exist_ok=True)
    exclusions=Counter()
    coverage_pools=Counter()
    angle_pairs=[]
    tables={}; combos=[]; sensitivity=[]; mh_global=[]; case_meta=[]
    exp=[]; comp=[]; failures=[]; sup=[]; statuses=Counter()
    with ExitStack() as stack:
        full=stack.enter_context((MAN/'all_rooms.jsonl').open('wb'))
        def emit(name,obj):
            if name not in tables:
                tables[name]=stack.enter_context((MAN/(name+'.jsonl')).open('w'))
            tables[name].write(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n')
        singles=csv.writer(stack.enter_context((STAT/'single_visibility.csv').open('w',newline='')))
        singles.writerow(['uid','source','pano','area','wall','corner','unseen_area'])
        common=csv.writer(stack.enter_context((STAT/'matched_visibility_sources.csv').open('w',newline='')))
        common.writerow(['uid','pano','official_area','ray_area'])
        for h,split in jobs:
            parsed=read(OUT/'cache/rooms'/(h+'.json.gz'))
            results=read(OUT/'cache/visibility'/(h+'.json.gz'))
            for r in parsed['rows']:
                uid=r['uid']; res=results['rows'][uid]; flags=r['eligibility_flags']
                statuses[res['status']]+=1
                if res.get('error'):
                    failures.append(dict(uid=uid,error=res['error']))
                for item in res['single']:
                    singles.writerow([uid,*item])
                for item in res.get('visibility_intersection',[]):
                    common.writerow([uid,*item])
                p=r['panos']; geom=r['geometry']; graph=r['graph']
                cuts=[c for c in graph['cuts'] if c['valid'] and len(c['edge_ids'])==1]
                valid=r['valid_pano_ids']
                def balanced_sets(candidates):
                    sets=set()
                    for c in cuts:
                        sides=[[i for i in candidates if p[i]['region'] in reg] for reg in c['sides']]
                        for a,b in product(combinations(sides[0],2),combinations(sides[1],2)):
                            sets.add(tuple(sorted(a+b)))
                    return len(sets)
                cohort='two' if len(r['partial_room_ids'])==2 else 'multi3' if len(r['partial_room_ids'])>=3 else 'one'
                row=dict(uid=uid,house=h,split=split,cohort=cohort)
                combos.append(dict(**row,balanced_sets=balanced_sets(valid),readable_balanced_sets=balanced_sets([i for i in valid if p[i]['image_status']=='readable'])))
                sup.append(dict(**row,**supervision_counts(r)))
                if graph['metric_sensitivity'] is not None:
                    sensitivity.append(dict(**row,**graph['metric_sensitivity']))
                directions=r['dominant_directions']
                for a,b in combinations([reg for reg in r['partial_room_ids'] if reg in directions],2):
                    angle_pairs.append(dict(**row,region_a=a,region_b=b,delta_deg=abs((directions[a]-directions[b]+45)%90-45),
                        S3=flags['S3'],shared=r['shared_manhattan']))
                for rule in [f'{d}/{q}' for d in CFG['manhattan_degrees'] for q in CFG['manhattan_requirements']]:
                    study=r['manhattan'].get(rule,{})
                    mh_global.append(dict(split=split,cohort=cohort,rule=rule,kind=study.get('kind','M5'),
                        S3=flags['S3'],S4=flags['S4'],whole=study.get('whole'),locals=list(study.get('local',{}).values())))
                coverage_stages={}
                for src in ('official','ray','ray_internal'):
                    if src=='ray_internal' and not r['internal']: continue
                    supplied={v[1] for v in res['single'] if v[0]==src}
                    usable=[i for i in supplied if p[i]['image_status']=='readable']
                    represented={p[i]['region'] for i in usable}
                    applicable=[c for c in graph['cuts'] if c['valid'] and (cohort=='multi3' or len(c['edge_ids'])==1)]
                    known_budgets={e['k'] for e in res['experiments'] if e['source']==src}
                    for k in CFG['budgets']:
                        why=('evaluated' if k in known_budgets else res['status'] if res['status']!='ok'
                            else 'no_verified_partition' if not applicable else 'no_usable_visibility' if not supplied
                            else 'fewer_than_K_readable_views' if len(usable)<k else 'no_observed_camera_on_both_sides'
                            if not any(all(represented.intersection(side) for side in c['sides']) for c in applicable)
                            else 'unavailable')
                        coverage_stages[f'{src}/K{k}']=why
                        coverage_pools[split,cohort,src,k,why]+=1
                r['visibility_eligibility']=coverage_stages
                for e in res['experiments']:
                    x=dict(**row,source=e['source'],k=e['k'],n=e['n'],exact=e['exact'],draws=e['draws'],
                           balanced_two=(cohort=='two' and all(sum(p[i]['region']==reg for i in e['pool'])>=2 for reg in r['partial_room_ids'])),
                           oracle_searched=e['oracle_searched'],**{'unique_'+k:v for k,v in e['counts'].items()})
                    for method,vals in e['scores'].items():
                        x.update({method+'_'+metric:val for metric,val in zip(METRICS,vals)})
                    exp.append(x)
                for c in res['complement']:
                    comp.append(dict(**row,source=c['source'],**dict(zip(METRICS,c['gain']))))
                main=next((e for e in res['experiments'] if e['source']=='official' and e['k']==4),None)
                maincomp=next((c['gain'] for c in res['complement'] if c['source']=='official'),None)
                counts=sorted(r['region_pano_counts'].values(),reverse=True)
                tags=[]
                if flags['S3'] and counts==[2,2]: tags.append('two_2plus2')
                if flags['S3'] and counts==[3,2]: tags.append('two_3plus2')
                if flags['S2'] and len(counts)==2 and counts[0]>=3*max(1,counts[1]): tags.append('unbalanced')
                if len(counts)>=3: tags.append('three_or_more')
                if main and main['n']>4:
                    delta=100*(main['scores']['opening'][0]-main['scores']['random'][0])
                    if delta>=1: tags.append('gain_positive')
                    if abs(delta)<=CFG['tie_pp']: tags.append('gain_tie')
                    if delta < -CFG['tie_pp']: tags.append('gain_negative')
                if len(counts)>1 and r['manhattan_type']=='M1': tags.append('shared_axes')
                if len(counts)>1 and r['manhattan_type'] in ('M2','M3','M4'): tags.append('nonshared_axes')
                if geom.get('complex') and not r['raw_wdo_counts'].get('openings'): tags.append('complex_no_opening')
                r.update(pano_image_paths={i:q['image'] for i,q in p.items()},camera_positions={i:q['center'] for i,q in p.items()},
                    camera_rotations={i:q['rotation'] for i,q in p.items()},region_adjacency=graph['edges'],
                    opening_ids=list(range(len(graph['pairs']))),
                    opening_endpoints=[graph['side_openings'][i]['xy'] for i,j in graph['pairs']],
                    opening_widths=[graph['side_openings'][i]['width'] for i,j in graph['pairs']],
                    room_area=geom.get('room_area'),corner_count=geom.get('corner_count'),concave_corner_count=geom.get('concave_corner_count'),
                    exclusion_reasons=sorted(set(s for s,e in r['anomalies'])),
                    coverage_gain=maincomp,sampling=res,**{name+'_coverage':main['scores'][method] if main else None for name,method in
                    [('random','random'),('fps','fps'),('partition','opening'),('oracle','oracle')]})
                reasons={}
                if not flags['S0']: reasons['S0']=['fewer_than_two_partial_rooms']
                if not flags['S1']:
                    failures_s1=[]
                    if not flags['S0']: failures_s1.append('fewer_than_two_partial_rooms')
                    if not graph['pairs']: failures_s1.append('no_verified_shared_opening')
                    if not graph['connected']: failures_s1.append('disconnected_verified_graph')
                    if not any(len(c['edge_ids'])==1 for c in graph['cuts']): failures_s1.append('no_single_edge_bipartition')
                    if graph['union_iou'] is None: failures_s1.append('incomplete_or_conflicting_geometry')
                    elif graph['union_iou']<CFG['partition_iou']: failures_s1.append('low_partial_union_iou')
                    if any(c['overlap'] is not None and c['overlap']>CFG['max_overlap'] for c in graph['cuts']):
                        failures_s1.append('excessive_side_overlap')
                    reasons['S1']=failures_s1
                for number,minimum in [(2,1),(3,2),(5,3)]:
                    key='S'+str(number)
                    if not flags[key]:
                        reasons[key]=['no_valid_boundary'] if not cuts else [f'fewer_than_{minimum}_stations_on_one_side']
                if not flags['S4']: reasons['S4']=['S3_unmet'] if not flags['S3'] else ['only_four_stations']
                if not flags['S6']: reasons['S6']=['some_partial_room_has_fewer_than_two_stations']
                if not flags['S7']:
                    reasons['S7']=[]
                    if not flags['S3']: reasons['S7'].append('S3_unmet')
                    if r['scale_meters_per_coordinate'] is None: reasons['S7'].append('missing_metric_scale')
                    if flags['S3'] and not any(min(c['readable_counts'])>=2 for c in cuts):
                        reasons['S7'].append('insufficient_readable_stations')
                r['eligibility_reasons']=reasons
                r['exclusion_reasons']=sorted(set(r['exclusion_reasons']).union(*(set(v) for v in reasons.values())))
                exclusions.update((split,cohort,gate,reason) for gate,why in reasons.items() for reason in why)
                offset=full.tell()
                full.write((json.dumps(r,allow_nan=False,ensure_ascii=False,separators=(',',':'))+'\n').encode())
                ref=dict(uid=uid,split=split,offset=offset,length=full.tell()-offset)
                emit('room_index',ref)
                if len(counts)>1: emit('multipart',ref)
                for i,c in enumerate(graph['cuts']):
                    if c['valid']: emit('boundaries',dict(**ref,cut=i,**c))
                if flags['S3']: emit('two_per_side',ref)
                if flags['S4']: emit('three_plus_two_or_more',ref)
                if flags['S6']: emit('all_regions_two',ref)
                if r['shared_manhattan']: emit('shared_manhattan',ref)
                if maincomp and max(maincomp)>=.01: emit('complement',dict(**ref,gain=maincomp))
                if r['anomalies'] or not flags['S3']: emit('anomalous_or_excluded',dict(**ref,S3=flags['S3'],reasons=r['exclusion_reasons']))
                if tags and r['room_polygon']:
                    case_meta.append(dict(**ref,tags=tags,k4=main is not None))
    write_rows(STAT/'region_direction_differences.csv',angle_pairs)
    write_rows(STAT/'visibility_eligibility.csv',[dict(split=sp,cohort=c,source=src,k=k,status=w,rooms=n)
        for (sp,c,src,k,w),n in sorted(coverage_pools.items())])
    write_rows(STAT/'eligibility_exclusions.csv',[dict(split=sp,cohort=c,gate=g,reason=r,rooms=n)
        for (sp,c,g,r),n in sorted(exclusions.items())])
    write_rows(STAT/'legal_combinations.csv',combos); write_rows(STAT/'supervision.csv',sup)
    write_rows(STAT/'metric_endpoint_sensitivity.csv',sensitivity)
    write_rows(STAT/'sampling_rooms.csv',exp); write_rows(STAT/'complement_rooms.csv',comp)
    write_rows(OUT/'logs/visibility_failures.csv',failures)
    save(OUT/'logs/visibility_status.json',statuses)
    return pd.DataFrame(exp),pd.DataFrame(comp),mh_global,case_meta


def bootstrap_ci(group,values):
    house=np.unique(group.house,return_inverse=True)[1]
    n=house.max()+1
    if n<2:
        return np.full((2,values.shape[1]),np.nan)
    totals=np.zeros((n,values.shape[1]))
    np.add.at(totals,house,values)
    counts=np.bincount(house)
    rng=np.random.default_rng(CFG['seed'])
    samples=[]
    for batch in np.array_split(np.arange(CFG['bootstrap']),20):
        pick=rng.integers(n,size=(len(batch),n))
        samples.extend(totals[pick].sum(1)/counts[pick].sum(1)[:,None])
    return np.percentile(samples,[2.5,97.5],axis=0)


def sample_tables(exp):
    gains=[]; means=[]
    for split,g in subsets(exp):
        for (cohort,k,source),q in g.groupby(['cohort','k','source']):
            for pool,group in [('all',q),('choice',q[q.n>k]),('fixed',q[q.n==k])]:
                if group.empty: continue
                base=dict(split=split,cohort=cohort,k=k,source=source,pool=pool,rooms=len(group),houses=group.house.nunique())
                for method in ('random','fps','opening','oracle'):
                    means.append(dict(**base,method=method,**{m:group[method+'_'+m].mean() for m in METRICS}))
                for method in ('random','fps'):
                    values=np.column_stack([(group['opening_'+m]-group[method+'_'+m])*100 for m in METRICS])
                    lo,hi=bootstrap_ci(group,values)
                    for i,m in enumerate(METRICS):
                        v=values[:,i]
                        gains.append(dict(**base,baseline=method,metric=m,mean_pp=v.mean(),median_pp=np.median(v),
                            ci_low=lo[i],ci_high=hi[i],up=np.mean(v>CFG['tie_pp']),down=np.mean(v< -CFG['tie_pp']),
                            tie=np.mean(abs(v)<=CFG['tie_pp']),**{'over_'+str(t):int((v>t).sum()) for t in CFG['gain_threshold_pp']}))
    write_rows(STAT/'sampling_scores.csv',means);write_rows(STAT/'sampling_gains.csv',gains)
    return pd.DataFrame(gains)


def joint_tables(df,comp):
    joined=[]; profiles=[]; supervision=[]
    for split,g in subsets(df):
        for cohort,rooms in [('all',g),('two',g[g.parts==2]),('multi3',g[g.parts>=3])]:
            cond={'all':rooms,'multipart':rooms[rooms.S0],'opening':rooms[rooms.S1],'1+1':rooms[rooms.S2],
                  '2+2':rooms[rooms.S3],'2+2_N>=5':rooms[rooms.S4],'2+2_complete':rooms[rooms.S7],
                  '2+2_shared':rooms[rooms.S3 & rooms.shared]}
            if cohort!='multi3':
                for source in ('official','ray','ray_internal'):
                    observed=comp[comp.source==source].set_index('uid')
                    for metric in METRICS[:3]:
                        for threshold in CFG['gain_threshold_pp']:
                            ids=observed.index[observed[metric]*100>=threshold]
                            z=rooms[rooms.S3 & rooms.uid.isin(ids)]
                            tag=f'{source}_{metric}_{threshold}pp'
                            for key,sub in [('2+2',z),('S7',z[z.S7]),('S7_shared',z[z.S7 & z.shared])]:
                                joined.append(dict(split=split,cohort=cohort,condition=key+'_'+tag,**nentities(sub),
                                    known=int(rooms[rooms.uid.isin(observed.index) & (rooms.S7 if key.startswith('S7') else rooms.S3) & (rooms.shared if key=='S7_shared' else True)].shape[0])))
                                if source=='official':
                                    cond[key+'_'+tag]=sub
            for name,sub in cond.items():
                if 'pp' not in name:
                    joined.append(dict(split=split,cohort=cohort,condition=name,**nentities(sub),known=len(rooms)))
                for field in ('room_area','corner_count','width','valid'):
                    series=sub[field].dropna()
                    profiles.append(dict(split=split,cohort=cohort,condition=name,field=field,n=len(series),
                        p10=series.quantile(.1),median=series.median(),p90=series.quantile(.9)))
    write_rows(STAT/'joint.csv',joined);write_rows(STAT/'condition_profiles.csv',profiles)
    return pd.DataFrame(joined)


def manhattan_table(rows):
    out=[]
    for split in SPLITS:
        supplied=[r for r in rows if split=='overall' or r['split']==split]
        for population,subset in [('all',supplied),('multipart',[r for r in supplied if r['cohort']!='one']),
                                   ('S3',[r for r in supplied if r['S3']]),('S4',[r for r in supplied if r['S4']])]:
            for rule in sorted(set(r['rule'] for r in supplied)):
                rr=[r for r in subset if r['rule']==rule]
                req=float(rule.split('/')[1])
                counts=Counter(r['kind'] for r in rr)
                whole=[r['whole'] for r in rr if r['whole'] is not None]
                local=[x for r in rr for x in r['locals']]
                out.append(dict(split=split,group=population,rule=rule,rooms=len(rr),**{k:counts[k] for k in ('M1','M2','M3','M4','M5')},
                    whole_fail_some_local_pass=sum(r['whole'] is not None and r['whole']<req-1e-9 and any(x>=req-1e-9 for x in r['locals']) for r in rr),
                    whole_fail_all_local_pass=sum(r['whole'] is not None and r['whole']<req-1e-9 and r['kind'] in ('M1','M2') for r in rr),
                    whole_pass=sum(x>=req-1e-9 for x in whole),whole_known=len(whole),partial_pass=sum(x>=req-1e-9 for x in local),partial_known=len(local)))
    write_rows(STAT/'manhattan_summary.csv',out)


def supplemental(df):
    tables={}
    def capture(name,rows):
        rows=list(rows);write_rows(STAT/(name+'.csv'),rows)
        tables[name]=pd.DataFrame(rows)
    b=[]
    for s,g in subsets(df):
        for field in ['room_area','concave_corner_count','valid','n','corner_count']:
            v=g[['parts',field]].dropna()
            b.append(dict(split=s,field=field,known=len(v),spearman=v['parts'].corr(v[field],method='spearman')))
    capture('complexity_correlations',b)
    distributions=[]
    for s,g in subsets(df):
        for name,sub in [('all',g),('two',g[g.parts==2]),('multi3',g[g.parts>=3])]:
            for flag in ('connected','chain','branch','cycle','parallel','unpaired','joint'):
                distributions.append(dict(split=s,cohort=name,feature=flag,rooms=int((sub[flag]>0).sum())))
    capture('topology',distributions)
    su=pd.read_csv(STAT/'supervision.csv')
    sr=[]
    for s,g in subsets(su):
        for label,sub in [('all',g),('two',g[g.cohort=='two'])]:
            sr.append(dict(split=s,cohort=label,rooms=len(sub),known=int(sub.known.sum()),within=int(sub.within_region.sum()),
                across=int(sub.across_region.sum()),verified=int(sub.verified_boundaries.sum()),
                positive_houses=sub[sub.verified_boundaries>0].house.nunique()))
    capture('supervision_summary',sr)
    df['complex']=df['complex'].fillna(False)
    balanced=pd.read_csv(STAT/'legal_combinations.csv').set_index('uid')
    x=df.join(balanced[['balanced_sets','readable_balanced_sets']],on='uid')
    cs=[]
    for s,g in subsets(x):
        for c,sub in [('all',g),('two',g[g.parts==2]),('multi3',g[g.parts>=3])]:
            for condition in ('S0','S1','S2','S3','S4','S5','S6','S7'):
                selected=sub[sub[condition]]
                cs.append(dict(split=s,cohort=c,condition=condition,
                    distinct_balanced_four_station_sets=int(selected['readable_balanced_sets' if condition=='S7' else 'balanced_sets'].sum())))
    capture('condition_2plus2_combinations',cs)
    ss=pd.read_csv(STAT/'metric_endpoint_sensitivity.csv')
    sensitivity=[]
    for s,g in subsets(ss):
        for t in CFG['metric_match_m']:
            col=str(t)
            sensitivity.append(dict(split=s,endpoint_m=t,candidate_pairs=g[col].sum(),rooms=(g[col]>0).sum()))
    capture('metric_sensitivity_summary',sensitivity)
    single=pd.read_csv(STAT/'single_visibility.csv').merge(df[['uid','split','parts']],on='uid')
    single_summary=[]
    for s,g in subsets(single):
        for src,sub in g.groupby('source'):
            for field in ('area','wall','corner','unseen_area'):
                single_summary.append(dict(split=s,source=src,metric=field,panos=len(sub),rooms=sub.uid.nunique(),
                    mean=sub[field].mean(),p10=sub[field].quantile(.1),median=sub[field].median(),p90=sub[field].quantile(.9)))
    capture('single_visibility_summary',single_summary)
    paired=pd.read_csv(STAT/'matched_visibility_sources.csv').merge(df[['uid','split']],on='uid')
    agreement=[]
    for s,q in subsets(paired):
        diff=(q.official_area-q.ray_area)*100
        agreement.append(dict(split=s,panos=len(q),rooms=q.uid.nunique(),mean_official_minus_ray_pp=diff.mean(),
            median_absolute_difference_pp=diff.abs().median(),p90_absolute_difference_pp=diff.abs().quantile(.9)))
    capture('visibility_source_agreement',agreement)
    multi=df[df.parts>=3][['uid','split','parts','region_counts','min_stations','max_stations','mean_stations','station_cv','zero_regions','one_regions','two_plus_regions']]
    multi.to_csv(STAT/'multi_region_stations.csv',index=False)
    angles=pd.read_csv(STAT/'region_direction_differences.csv')
    angle_summary=[]
    for sp,gr in subsets(angles):
        for pop,sub in [('all',gr),('two',gr[gr.cohort=='two']),('S3',gr[gr.S3]),('shared',gr[gr.shared])]:
            ser=sub.delta_deg
            angle_summary.append(dict(split=sp,group=pop,pairs=len(sub),rooms=sub.uid.nunique(),p10=ser.quantile(.1),median=ser.median(),p90=ser.quantile(.9)))
    capture('direction_difference_summary',angle_summary)
    return tables


def final_report(jobs):
    if not (STAT/'rooms.csv').is_file(): first_report(jobs)
    df=pd.read_csv(STAT/'rooms.csv',dtype={'house':str})
    exp,comp,mh,case_meta=stream_products(jobs)
    gain=sample_tables(exp)
    joint=joint_tables(df,comp)
    manhattan_table(mh)
    extra=supplemental(df)
    from audit import release_reconciliation
    extra['release']=release_reconciliation(df)
    matched=[]
    for source in ('official','ray'):
        sub=exp[(exp.source==source)&(exp.k==4)&(exp.cohort=='two')&(exp.n>4)&exp.balanced_two&exp.uid.isin(df[df.S3].uid)]
        for split,sg in subsets(sub):
            for method in ('random','fps'):
                if sg.empty: continue
                vals=np.column_stack([100*(sg['opening_'+m]-sg[method+'_'+m]) for m in METRICS])
                lo,hi=bootstrap_ci(sg,vals)
                for i,m in enumerate(METRICS):
                    matched.append(dict(split=split,source=source,metric=m,baseline=method,rooms=len(sg),houses=sg.house.nunique(),
                        mean_pp=vals[:,i].mean(),median_pp=np.median(vals[:,i]),ci_low=lo[i],ci_high=hi[i]))
    write_rows(STAT/'s3_four_station_gains.csv',matched)
    from visualize import plots,case_gallery
    plots(df,exp,gain);case_gallery(case_meta)
    reports(df,exp,comp,gain,joint,extra)
    from verify import verify
    verify(jobs)
    print('Final report:',OUT/'report.md',flush=True)


def reports(df,exp,comp,gain,joint,extra):
    base=pd.read_csv(STAT/'a_base.csv')
    gates=pd.read_csv(STAT/'eligibility.csv')
    direction=pd.read_csv(STAT/'manhattan_summary.csv')
    groups=df[df.parts==2]
    n=lambda q:int(q.sum())
    valid=groups[groups.S3]
    v4=exp.query("source=='official' and k==4 and cohort=='two'")
    chosen=v4[v4.n>4]
    primary=gain.query("split=='overall' and source=='official' and k==4 and cohort=='two' and pool=='choice' and metric=='area'")
    main_m=direction.query("rule=='5/0.95' and split=='overall'")
    known=comp.query("source=='official'")
    area3=n(known.area>=.03)
    floor_meta=base[base.split=='overall'].iloc[0]
    statuses=read(OUT/'logs/visibility_status.json')
    source=read(OUT/'logs/command_report.json') if (OUT/'logs/command_report.json').exists() else read(OUT/'logs/command_all.json')
    def pivot(frame):
        counts=frame.pivot(index='condition',columns='split',values='rooms')[['train','val','test','overall']]
        counts['overall_houses']=frame[frame.split=='overall'].set_index('condition').houses
        return mdtable(counts.reset_index())
    def evidence(metric):
        t=primary[primary.baseline==metric].iloc[0]
        return f"{t.mean_pp:+.2f} 个百分点（住宅聚类 95% CI {t.ci_low:+.2f} 至 {t.ci_high:+.2f}），中位数 {t.median_pp:+.2f}"
    basegate=gates[gates.cohort=='two']
    hstats=basegate[basegate.condition=='S7'].set_index('split')
    test_h=int(hstats.loc['test','houses'])
    precision=98/math.sqrt(test_h) if test_h else float('nan')
    all_gate=gates.query("split=='overall' and cohort=='all'").set_index('condition')
    two_gate=basegate[basegate.split=='overall'].set_index('condition')
    main_count=main_m.set_index('group').loc['S3']
    topo=extra['topology'].query("split=='overall' and cohort=='all'")[['feature','rooms']]
    quants=pd.read_csv(STAT/'shared_openings.csv')
    brief=[]
    for field in ('width_m','area_a','area_b','area_ratio','stations_a','stations_b'):
        v=quants[field].dropna()
        brief.append(dict(field=field,n=len(v),p10=v.quantile(.1),p50=v.median(),p90=v.quantile(.9)))
    worst_fps=gain.query("split=='overall' and source=='official' and k==4 and cohort=='two' and pool=='choice' and metric=='worst' and baseline=='fps'").iloc[0]
    def inference(method):
        pair=primary[primary.baseline==method].iloc[0]
        if pair.ci_low>0: return '住宅级区间完全高于零'
        if pair.ci_high<0: return '住宅级区间完全低于零'
        return '住宅级区间包含零，平均优势尚未建立'
    rows=['# ZInD 复杂房间分区可行性｜Phase 0',
          f"以完整房间为独立几何实体，以住宅为统计重采样单位。原始索引覆盖 {int(floor_meta.houses):,} 户，实际解析 {int(floor_meta.parsed):,} 户、{len(df):,} 间。恰有两个原始子区的房间有 {len(groups):,} 间。其中 {len(valid):,} 间（{valid.house.nunique()} 户）在同一条已验证单开口分界两侧各至少有两个有效机位。",
          '## 研究问题与实测回答',
          '\n'.join([
          f"1. 完整房间共 **{len(df):,}** 间，主键为住宅／楼层／完整房间。",f"2. 至少两个子区 **{n(df.S0):,}** 间，其中恰有两区 {len(groups):,} 间。",
          f"3. 有效单开口分界覆盖 **{n(df.S1):,}** 间，其中双子区 {n(groups.S1):,} 间；{n(df.joint>0)} 间存在有效联合切分，其中 {n((df.joint>0) & df.S1)} 间同时具有有效单开口分界。",f"4. 同一有效分界两侧各有一个以上有效机位 {n(df.S2):,} 间，双子区 {n(groups.S2):,} 间。",
          f"5. 两侧各至少两个机位 {n(df.S3):,} 间，其中双子区 {len(valid):,} 间。",f"6. 双子区恰好 3+2 为 **{n(groups.exact32)}** 间，至少 3+2 为 **{n(groups.atleast32)}** 间，恰好 2+2 为 {n(groups.exact22)} 间。",
          f"7. 全部房间中有效机位超过四个的有 {n(df.valid>4):,} 间；其中双子区且满足 S3 的有 **{n(groups.S4)}** 间。官方可见布局轨道的双区四机位策略比较有 {len(chosen)} 间具有选图余地，另有 {n(v4.n==4)} 间只有唯一组合。",
          f"8. 所有原始子区各至少两个有效机位 {n(df.S6):,} 间；限定多子区后 **{n(df.S0 & df.S6):,}** 间。该条件只验证机位数量。",
          f"9. 5°／95% 下，多子区共享方向 {n(df.S0 & df.shared):,} 间；全部 S3 中 {int(main_count.M1)}/{int(main_count.rooms)}，双子区 S3 中 {n(valid.shared)}/{len(valid)}。",
          f"10. 双子区 S3 中，{len(known)} 间具有可评估的官方 2+2 观测。跨区新增面积达到 3 个百分点的有 **{area3}** 间。各指标四档阈值见下表。",
          f"11. 同预算开口引导相对 Random 的平均面积覆盖差为 **{evidence('random')}**。",f"12. 相对 FPS 的平均面积覆盖差为 **{evidence('fps')}**，{inference('fps')}。两项均为可选图双子区、官方可见布局、K=4 的房间内期望配对比较。",
          '13. 三个官方住宅划分的独立房间、住宅和楼层计数见下表及逐条件台账。',
          f"14. 双区 S7 在训练／验证／测试集分别有 {int(hstats.loc['train','rooms'])}／{int(hstats.loc['val','rooms'])}／{int(hstats.loc['test','rooms'])} 间，来自 {int(hstats.loc['train','houses'])}／{int(hstats.loc['val','houses'])}／{test_h} 户。可组织分界与机位归属监督及住宅隔离的先导测试。若每个测试住宅给出一个独立二元结果，在成功率约 50% 附近，95% 区间半宽的样本量近似为 {precision:.1f} 个百分点。机位组合扩增不能增加独立住宅数。模型泛化和训练充分性需用学习曲线验证。",
          f"15. 从 {len(groups)} 间双子区房间，经几何验证保留 {n(groups.S1)} 间，两侧具有双机位后为 {len(valid)} 间，米制和图像完整后为 {n(groups.S7)} 间。三步分别减少 {len(groups)-n(groups.S1)}、{n(groups.S1)-len(valid)}、{len(valid)-n(groups.S7)} 间；其中下降最多的是 **{max([('几何与开口一致性',len(groups)-n(groups.S1)),('两侧机位不足',n(groups.S1)-len(valid)),('米制与图像完整性',len(valid)-n(groups.S7))],key=lambda x:x[1])[0]}**。"]),
          '## A–D　数据规模、复杂度与机位',
          mdtable(base),'parts 为局部区域，n 为全景，geometry_ok 为具有有效整房轮廓的房间。原始 WDO 数为 layout_raw 中按三元组计的观察次数，包含跨视图重复。sides 是同侧归并数，matched 是双侧唯一配对数。官方发布基准为 1,575 户、2,737 层、22,484 间、67,448 张全景（33,210 Primary、34,238 Secondary）。[官方发布统计](https://github.com/zillow/zind#properties-and-stats)',
          f"本地相对发布值的差额为住宅 {int(floor_meta.houses)-1575:+d}、楼层 {int(floor_meta.floors)-2737:+d}、完整房间 {len(df)-22484:+d}、全景 {int(floor_meta.n)-67448:+d}；局部区域与 annotator spaces 可能采用不同层级。原始 WDO 观察次数与发布版实体计数采用不同分母。",
          f"按有 Primary 的房间重数恰为 {extra['release']['rooms_with_primary']:,}。唯一没有 Primary 的房间是 `0087/floor_01/complete_room_01`，其室内 Secondary `pano_74` 有 raw、complete 和 visible 的四角浴室轮廓。随发行仓库提供的形状标签也覆盖 {extra['release'].get('label_rooms',0):,} 个房间键。该差额在采用 Primary 过滤时可复现；发布总表的原始生成程序未确认。保留此房间。实际 {int(floor_meta.parts):,} 个 Partial Room 与官方另列的 29,410 个 annotator spaces 缺少逐项映射。[发行口径核对](statistics/release_reconciliation.json)",
          f"已完整解码 {int(df.readable.sum()):,}/{int(floor_meta.n):,} 条全景记录；具有有效米制尺度的楼层 {int(floor_meta.metric_floors):,}/{int(floor_meta.floors):,}。[逐住宅清单](statistics/house_inventory.csv)",
          '### 双子区主表',
          'S0 为至少两个原始子区，S1 为几何及拓扑均支持的内部单开口分界，S2 要求同一分界两侧各有机位；S3、S4、S5 分别要求至少 2+2、满足 2+2 且共至少五个、至少 3+3。S6 要求每个原始子区各至少两个有效机位，S7 要求同一 S3 分界的米制尺度、几何和两侧实际图像均可用。exact22／exact32 表示两侧机位数恰好为该配置。',
          pivot(basegate), '### 三个以上子区切成两侧的单开口扩展',pivot(gates[gates.cohort=='multi3']),
          '[住宅、楼层及比例](statistics/eligibility.csv) · [完整二维矩阵](statistics/d2_matrix.csv) · [无重复的 2+2 组合数](statistics/condition_2plus2_combinations.csv) · [各机位池分布](statistics/d1_stations.csv)',
          '### 子区数量和几何复杂度',
          mdtable(pd.read_csv(STAT/'b1_parts.csv').query("split=='overall'")[['parts','rooms','fraction','houses','floors']]),
          mdtable(pd.read_csv(STAT/'b2_corners.csv').query("split=='overall'")[['corner_min','corner_max','rooms','mean_panos','mean_parts']]),
          mdtable(pd.read_csv(STAT/'b3_complexity.csv').query("split=='overall'")),mdtable(extra['complexity_correlations'].query("split=='overall'")),
          mdtable(topo),mdtable(pd.DataFrame(brief)),
          f"raw Opening 共 {int(floor_meta.openings):,} 条机位观察，同侧去重后 {int(floor_meta.sides):,} 条区域侧记录。双侧唯一配对 {int(floor_meta.matched):,} 个共享 Opening，余下 {int(floor_meta.sides)-2*int(floor_meta.matched):,} 条侧记录身份未确认。",
          '[标注字段覆盖（按主／次机位）](statistics/field_census.csv) · [按门槛的排除原因](statistics/eligibility_exclusions.csv) · [图像重复校验码记录](logs/repeated_checksums.csv)',
          '拓扑类型允许交叠。每条配对两侧的面积、机位和每个原始子区的机位向量均可查阅。窄颈和多翼是轮廓内缩后剩余大连通块的形态代理。[分界明细](statistics/boundaries.csv) · [共享 Opening](statistics/shared_openings.csv) · [异常计数](statistics/anomaly_counts.csv)',
          '### 机位预算与两侧分布',
          mdtable(pd.read_csv(STAT/'d2_requested_bins.csv').query("split=='overall' and cohort=='two'")[['a','b','candidates','rooms','houses']]),
          mdtable(pd.read_csv(STAT/'d1_stations.csv').query("split=='overall' and pool=='valid'")[['min_count','max_count','rooms','multipart','valid_boundary']]),
          '[三子区以上逐房机位向量、离散度与零机位区域](statistics/multi_region_stations.csv) · [绝对端点距离敏感性](statistics/metric_sensitivity_summary.csv)',
          '## E–G　覆盖、曼哈顿方向与联合条件',
          'area、wall、corner、worst 分别为整房面积、真实外墙长度、真实角点数与最差子区面积覆盖。以下增益以百分点计，up／tie／down 为房间比例。',
          mdtable(gain.query("split=='overall' and cohort=='two' and k==4 and pool=='choice' and source=='official'")[['baseline','metric','rooms','houses','mean_pp','median_pp','ci_low','ci_high','up','tie','down']]),
          '面积、墙长、角点和最差子区先在每个房间内按策略概率求期望，再对房间等权。精确 Oracle 以面积最大为目标；超出枚举上限的 Oracle 为已搜索组合的最佳值，是真最优值的下界。二维射线与官方派生可见标注分别评价。内部独立轮廓作为二维障碍的结果单列为 ray_internal。',
          '双区、可选图且两侧各至少两个有效机位的单独对照如下；机位池还须具备本轨道的可见数据。[逐 split 的 S3 对照](statistics/s3_four_station_gains.csv)',
          mdtable(pd.read_csv(STAT/'s3_four_station_gains.csv').query("split=='overall' and source=='official'")[['baseline','metric','rooms','houses','mean_pp','ci_low','ci_high']]),
          mdtable(extra['visibility_source_agreement']),
          '[单机位面积、外墙和角点分布](statistics/single_visibility_summary.csv) · [各来源各预算的纳入与缺失原因](statistics/visibility_eligibility.csv)',
          mdtable(main_m[['group','rooms','M1','M2','M3','M4','M5','whole_pass','whole_known','partial_pass','partial_known']]),
          mdtable(extra['direction_difference_summary'].query("split=='overall'")),
          '角差为两个子区主方向在 90° 周期上的最短距离，单位为度。[逐对子区数据](statistics/region_direction_differences.csv)',
          '### 全部完整房间的联合统计（互补性限可评估的双区 2+2）',
          pivot(joint[(joint.cohort=='all') & (joint.condition.isin(['all','multipart','opening','1+1','2+2','2+2_N>=5','2+2_complete','2+2_shared','2+2_official_area_3pp','S7_official_area_3pp','S7_shared_official_area_3pp']))]),
          '### 双子区主样本联合统计（官方面积，3 个百分点）',pivot(joint[(joint.cohort=='two') & (joint.condition.isin(['all','multipart','opening','1+1','2+2','2+2_N>=5','2+2_complete','2+2_shared','2+2_official_area_3pp','S7_official_area_3pp','S7_shared_official_area_3pp']))]),
          mdtable(joint[(joint.cohort=='two')&(joint.split=='overall')&joint.condition.str.startswith('2+2_official_')][['condition','rooms','houses','known']]),
          '[全部联合阈值及可评估分母](statistics/joint.csv) · [采样策略均值](statistics/sampling_scores.csv) · [住宅聚类区间与增益分布](statistics/sampling_gains.csv) · [九组角度门槛](statistics/manhattan_summary.csv) · [各条件几何分布](statistics/condition_profiles.csv)',
          '## H–I　图表、样本与复现',
          '![开口两侧机位分布](figures/03_opening_stations.png)\n\n![同预算覆盖差](figures/07_gain.png)',
          '[九类全量图表](figures/) · [40 个完整房间的四联图](cases/index.md) · [房间索引](manifests/room_index.jsonl) · [后续实验清单](manifests/) · [监督样本统计](statistics/supervision_summary.csv)',
          mdtable(extra['supervision_summary'].query("cohort=='two'")),
          '同区／异区监督依据原始子区归属；双侧对应另要求通过开口验证。无标注、几何歧义和未配对开口保留为未知。已查看的 0528 等测试案例从属于官方测试划分，后续开发须单列已查看案例。',
          '## 可行性结论',
          f"**A　开口引导选图。** 官方四机位的面积收益相对随机为 {evidence('random')}，相对 FPS 为 {evidence('fps')}。对于覆盖最差的子区，相对 FPS 的均值差为 {worst_fps.mean_pp:+.2f} 个百分点（95% CI {worst_fps.ci_low:+.2f} 至 {worst_fps.ci_high:+.2f}）。数据支持继续检验对弱观测子区的保护作用；实际布局精度仍需同机位推理验证。",
          f"**B　复杂房间分区估计。** {n(groups.S7)} 间完整双区样本可支撑受控 GT 分区实验。监督任务应同时报告住宅数、双侧可用机位、正负例及自动误切成本。",
          f"**C　共享正交参数。** 双区 S3 中可共享方向 {n(valid.shared)} 间。其余房间应保留独立方向或信息不足状态。方向一致提供联合优化的数据基础，优化后的布局 IoU 仍待检验。",
          f"运行使用 CPU，种子 {CFG['seed']}，划分 SHA-256 为 {source['partition_sha256']}。可见性阶段状态为 {dict(statuses)}。[再现命令与字段口径](../README.md) · [执行记录](logs/) · [预检](preflight/checks.json)"]
    (OUT/'report.md').write_text('\n\n'.join(rows)+'\n')

