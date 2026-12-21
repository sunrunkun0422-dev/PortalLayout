"""Join blind human exports to frozen floor predictions and lock the opening calibration decision."""
import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

from portallayout.engine.floor_calibration import strict_opening_workpoint
from portallayout.evaluation.opening_matching import summary
from portallayout.opening_benchmark.data import apply_review
from portallayout.opening_benchmark.io import read_json, read_jsonl, write_jsonl
from portallayout.opening_benchmark.pair_labels import apply_pair_review, assignment_targets, pair_review_template
from portallayout.opening_benchmark.pair_review import make_pair_review_package
from portallayout.opening_benchmark.semantics import target_instance
from portallayout.utils.room_feature_cache import content_hash, fingerprint, write_json_atomic
from tools.evaluate_floor_feasibility import prediction_barrier
from tools.prepare_floor_feasibility import DEFAULT, STUDY, freeze


def unique(rows,key):
    indexed={r[key]:r for r in rows}
    if len(indexed)!=len(rows):
        raise ValueError('duplicate '+key)
    return indexed


def joined_reviews(raw,export,key):
    source=unique(raw,key)
    reviews=unique(export,key)
    if set(reviews)!=set(source):
        raise ValueError('export must explicitly cover the frozen sample, including unknown decisions')
    return [(r,reviews[uid]) for uid,r in source.items()]


def review_source(root,role):
    if role=='development' and read_json(root/'cohort.json').get('development_reference','R01')=='R01':
        return STUDY/'review'
    return root/'review'/role


def load_review(root,role,view_file,pair_file=None):
    d=review_source(root,role)
    manifest=read_jsonl(d/'pairs.jsonl')
    if d!=STUDY/'review':
        receipt=read_json(d/'sampling.json')
        for name,field in [('pairs.jsonl','pairs_sha256'),('inputs.jsonl','inputs_sha256'),('labels.raw.jsonl','labels_sha256')]:
            if content_hash(d/name)!=receipt[field]: raise ValueError('blind source changed: '+name)
        if receipt['design_contract']['cohort_sha256']!=content_hash(root/'cohort.json'):
            raise ValueError('review and cohort differ')
    views=[apply_review(raw,review) for raw,review in joined_reviews(read_jsonl(d/'labels.raw.jsonl'),read_jsonl(view_file),'pano_id')]
    if pair_file is None: return manifest,views
    lookup=unique(views,'pano_id')
    return [apply_pair_review(p,rev,lookup) for p,rev in joined_reviews(pair_review_template(manifest,views),
            read_jsonl(pair_file),'pair_id')],views


def score_reviewed_pair(pair,view_labels,observations,decision):
    va,vb=[view_labels[pair[k]] for k in ('pano_a','pano_b')]
    oa,ob=[observations[v['pano_id']] for v in (va,vb)]
    native=(decision['observation_a'],decision['observation_b'])
    ids=(oa['observation_id'],ob['observation_id'])
    if native!=ids and native!=ids[::-1]: raise ValueError('prediction and review view identities differ')
    boxes=[o['candidates'].get('E3_floor',[]) for o in (oa,ob)]
    candidate_ids=[unique(b,'candidate_id') for b in boxes]
    index_a,index_b=({uid:i for i,uid in enumerate(x)} for x in candidate_ids)
    numerical=decision['numerical_status']
    available=all(o['input_status']=='predicted' for o in (oa,ob)) and numerical in ('assigned','no_candidates')
    known=(pair['review_status']=='confirmed' and pair['label'] in ('positive','negative') and pair['correspondence_complete'])
    labels=[unique(v['instances'],'instance_id') for v in (va,vb)]
    corrs=[c for c in pair['correspondences'] if all(target_instance(s[c[k]]) for k,s in
           zip(('instance_a','instance_b'),labels))] if known else []
    known_negative=known and pair['label']=='negative'
    targets=None
    if known and available:
        predictions=[dict(pano_id=v['pano_id'],candidates=items,status='ok' if items else 'no_candidates') for v,items in zip((va,vb),boxes)]
        targets=assignment_targets(pair,va,vb,*predictions,threshold=.5)
    matches=[]
    for m in decision['matches']:
        a,b=m['candidate_id_a'],m['candidate_id_b']
        if native!=ids: a,b=b,a
        target=-1
        if targets is not None:
            i,j=index_a[a],index_b[b]
            left,right=targets[0][i],targets[1][j]
            if left==j and right==i: target=1
            elif left!=-2 and right!=-2: target=0
        matches.append(dict(candidate_a=a,candidate_b=b,confidence=m['confidence'],target=target))
    return dict(pair_id=pair['pair_id'],house_id=pair['house_id'],review_label=pair['label'],
        relationship='cross_room' if pair['relation_scope']=='cross_complete_room' else 'same_room',
        available=available,numerical_status=numerical,known_negative_pair=known_negative,
        review_known=known,positive_cells=len(corrs),entered_cells=sum(t>=0 for t in targets[0]) if targets else 0,
        matches=matches)


def score_export(root,role,views_file,pairs_file):
    planned,barrier=prediction_barrier(root,role)
    labels,views=load_review(root,role,views_file,pairs_file)
    view_labels=unique(views,'pano_id')
    by_house={}
    for f in planned:
        src=root/'predictions'/role/f['floor_uid']
        observations=unique(read_jsonl(src/'observations.jsonl'),'image_path')
        rows=read_jsonl(src/'pairs.jsonl')
        by_house[f['house_id']]=(observations,{(r['observation_a'],r['observation_b']):r for r in rows})
    scored=[]
    for p in labels:
        obs,lookup=by_house[p['house_id']]
        endpoints=tuple(sorted(obs[p[k]]['observation_id'] for k in ('pano_a','pano_b')))
        scored.append(dict(role=role,**score_reviewed_pair(p,view_labels,obs,lookup[endpoints])))
    binding=dict(prediction_barrier=fingerprint(barrier),view_exports_sha256=content_hash(views_file),
                 pair_exports_sha256=content_hash(pairs_file),cohort_sha256=content_hash(root/'cohort.json'))
    return scored,binding


def score_binding(root):
    directory=root/'predictions'/'calibration'
    contract=read_json(directory/'contract.json')
    if any(content_hash(k)!=v for k,v in contract['weights_and_sources'].items()):
        raise ValueError('installed matcher, frontend configuration or prediction implementation changed')
    return dict(calibration_barrier=content_hash(directory/'barrier.json'),cohort=content_hash(root/'cohort.json'),
        protocol=content_hash(root/'house_protocol.json'),actual_frontend=contract['actual_frontend'],
        training_frontend=contract['training_frontend'],weights_and_sources=contract['weights_and_sources'],
        review_manifest=content_hash(root/'review/calibration/pairs.jsonl'),
        review_sources={str(p):content_hash(p) for p in (Path(__file__),'portallayout/engine/floor_calibration.py',
            'portallayout/evaluation/opening_matching.py','portallayout/opening_benchmark/pair_labels.py',
            'portallayout/opening_benchmark/semantics.py','portallayout/opening_benchmark/metrics.py')})


def verified_lock(root):
    path=root/'calibration_lock.json'
    if not path.is_file(): raise ValueError('audit requires the completed blind calibration decision')
    record=read_json(path)
    value={k:v for k,v in record.items() if k!='fingerprint'}
    if (fingerprint(value)!=record['fingerprint'] or record['binding']!=score_binding(root)
        or record['decision']['status'] not in ('calibrated','calibration_infeasible')
        or content_hash(root/'review/calibration_scored/view_export.jsonl')!=record['prediction_binding']['view_exports_sha256']
        or content_hash(root/'review/calibration_scored/pair_export.jsonl')!=record['prediction_binding']['pair_exports_sha256']
        or content_hash(root/'review/calibration_scored/pairs.jsonl')!=record['scored_pairs_sha256']):
        raise ValueError('calibration lock no longer matches the frozen run')
    audit_cache=root/'audit_cache/cache_contract.json'
    if audit_cache.is_file() and read_json(audit_cache)['fingerprint']!=record['binding']['actual_frontend']:
        raise ValueError('audit frontend differs from calibration frontend')
    return record


def audit_openings(rows,threshold):
    import numpy as np
    result=summary(rows,threshold)
    houses=sorted({r['house_id'] for r in rows})
    vectors=[]
    for house in houses:
        v=summary([r for r in rows if r['house_id']==house],threshold)
        vectors.append([v['accepted_true'],v['accepted_true']+v['accepted_false'],v['positive_cells'],
                        v['false_accepted_negative_pairs'],v['known_negative_pairs']])
    draws=np.asarray(vectors,dtype=float).reshape(-1,5)
    if len(draws):
        draws=draws[np.random.default_rng(123).integers(len(draws),size=(2000,len(draws)))].sum(axis=1)
    result['house_bootstrap']={}
    for metric,i,j in [('precision',0,1),('eligible_physical_recall',0,2),('negative_pair_far',3,4)]:
        ok=draws[:,j]>0
        result['house_bootstrap'][metric]=dict(ci95=np.percentile(draws[ok,i]/draws[ok,j],[2.5,97.5]).tolist()
            if ok.any() else None,valid_draws=int(ok.sum()),houses=len(houses),seed=123)
    return result


def review_scores(root,role,view_file,pair_file):
    lock=verified_lock(root) if role=='audit' else None
    scored,binding=score_export(root,role,view_file,pair_file)
    dest=root/'review'/(role+'_scored')
    res=dict(role=role,prediction_binding=binding,reviewed_pairs=len(scored),available=sum(p['available'] for p in scored),
             review_labels=dict(Counter(p['review_label'] for p in scored)),numerical_status=dict(Counter(p['numerical_status'] for p in scored)),
             all_reviewed_eligible_links=sum(p['positive_cells'] for p in scored),
             known_negative_inventory=sum(p['known_negative_pair'] for p in scored),
             unavailable_eligible_links=sum(p['positive_cells'] for p in scored if not p['available']),
             entered_eligible_links=sum(p['entered_cells'] for p in scored))
    # Missing inputs stay in the public inventory. Thresholds use evaluable pairs only.
    available=[p for p in scored if p['available']]
    if role=='calibration': res['decision']=strict_opening_workpoint(available)
    elif role=='development': res['diagnostic_zero_threshold']=summary(available)
    else:
        res['calibration_lock']=lock['fingerprint']
        if lock['decision']['status']=='calibrated':
            threshold=lock['decision']['threshold']
            res['frozen_overall']=audit_openings(available,threshold)
            res['frozen_cross_room']=audit_openings([p for p in available if p['relationship']=='cross_room'],threshold)
        else:
            res['opening_status']='calibration_infeasible'
    # A repeat import must reproduce the first sealed score table byte for byte.
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as tmp:
            package=Path(tmp)/'package'
            package.mkdir()
            write_json_atomic(package/'report.json',res)
            write_jsonl(package/'pairs.jsonl',scored)
            shutil.copyfile(view_file,package/'view_export.jsonl')
            shutil.copyfile(pair_file,package/'pair_export.jsonl')
            for name,expected in [('view_export.jsonl',binding['view_exports_sha256']),('pair_export.jsonl',binding['pair_exports_sha256'])]:
                if content_hash(package/name)!=expected: raise ValueError('human export changed during scoring')
            try:
                package.rename(dest)
            except OSError:
                if not dest.is_dir(): raise
    path=dest/'pairs.jsonl'
    if (read_json(dest/'report.json')!=res or read_jsonl(path)!=scored or
        content_hash(dest/'view_export.jsonl')!=binding['view_exports_sha256'] or
        content_hash(dest/'pair_export.jsonl')!=binding['pair_exports_sha256']):
        raise ValueError('scored review differs from its sealed copy')
    if role=='calibration':
        value=dict(decision=res['decision'],prediction_binding=binding,binding=score_binding(root),scored_pairs_sha256=content_hash(path),
                   pose_gate='no_bound_trained_verifier',room_gate='no_bound_trained_room_head')
        freeze(root/'calibration_lock.json',dict(value,fingerprint=fingerprint(value)))
    return res


def verified_floor_reviews(root):
    from tools.prepare_floor_adjacency_review import validate_export
    review=root/'review/audit_floor/reviewed.json'
    return validate_export(root,read_json(review)) if review.is_file() else {}


def current_status(root):
    cohort=read_json(root/'cohort.json')
    lock=verified_lock(root) if (root/'calibration_lock.json').is_file() else None
    result=dict(calibration=lock['decision'] if lock else dict(status='awaiting_blind_pair_reviews'),
                pose_gate='no_bound_trained_verifier',room_gate='no_bound_trained_room_head',roles={})
    for role in ('development','calibration','audit'):
        floors=[f for f in cohort['floors'] if f['role']==role]
        sample=review_source(root,role)
        reviewed=root/'review'/(role+'_scored')/'report.json'
        barrier=root/'predictions'/role/'barrier.json'
        raw_gate={}
        if barrier.is_file():
            planned,_=prediction_barrier(root,role)
            raw_gate={f['floor_uid']:read_json(barrier.parent/f['floor_uid']/'receipt.json')['native_strict']['status']
                      for f in planned}
        result['roles'][role]=dict(planned_floors=len(floors),planned_views=sum(f['observations'] for f in floors),
            planned_pairs=sum(f['observations']*(f['observations']-1)//2 for f in floors),
            predicted_floors=len(raw_gate),native_gate_by_floor=raw_gate,review_sample=len(read_jsonl(sample/'pairs.jsonl')),
            imported_reviewed_pairs=read_json(reviewed)['reviewed_pairs'] if reviewed.is_file() else 0)
    result['audit_reviewed_floors']=len(verified_floor_reviews(root))
    write_json_atomic(root/'status.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare-pairs','score','import-floors','status'))
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--role',choices=('development','calibration','audit'),default='calibration')
    p.add_argument('--views',type=Path)
    p.add_argument('--pairs',type=Path)
    p.add_argument('--floor-review',type=Path)
    a=p.parse_args()
    if a.action=='status':
        print(current_status(a.root)['calibration'])
    elif a.action=='import-floors':
        from tools.prepare_floor_adjacency_review import validate_export
        if a.floor_review is None: p.error('--floor-review required')
        raw=read_json(a.floor_review)
        validate_export(a.root,raw)
        freeze(a.root/'review/audit_floor/reviewed.json',raw)
        if (a.root/'evaluation/audit/summary.json').is_file():
            from tools.summarize_floor_feasibility import summarize
            floors,_=prediction_barrier(a.root,'audit')
            summarize(a.root,'audit',floors)
        current_status(a.root)
    elif a.views is None: p.error('--views required')
    elif a.action=='prepare-pairs':
        pairs,views=load_review(a.root,a.role,a.views)
        dest=a.root/'review'/(a.role+'_pair_review')
        dest.mkdir(parents=True,exist_ok=True)
        freeze(dest/'binding.json',dict(views=content_hash(a.views),pairs=fingerprint(pairs)))
        make_pair_review_package(pairs,views,Path(read_json(a.root/'cohort.json')['raw_root']),dest)
    elif a.pairs is None: p.error('--pairs required')
    else:
        report=review_scores(a.root,a.role,a.views,a.pairs)
        current_status(a.root)
        print(report.get('decision',report.get('opening_status',report.get('role'))))


if __name__=='__main__':
    main()
