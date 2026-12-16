"""Optional reverse-order prefetch into the same content-addressed PolyLayout cache."""
import fcntl
from pathlib import Path
from tools.continuity_groups import PAIRS,ROOT,backend,dataset,digest,read,groups,save
from tools import continuity_groups


def main():
    contract=read(ROOT/'pair_contract.json')
    assert contract['code']==digest(Path(continuity_groups.__file__))
    assert contract['backend']==digest(Path(backend.__file__))
    assert contract['seed']==74
    cases=list(dataset.iter_cases("test",seed=1,uids=groups()['test']))
    jobs={"whole":list(range(4)),**{f"{i}{j}":[i,j] for i,j in PAIRS}}
    def dst(case):
        return ROOT/'pairs'/(case['uid']+'.json')
    for i in range(len(cases)-1,4,-1):
        case=cases[i]
        if dst(case).exists():
            continue
        if dst(cases[i-4]).exists():
            break
        uid=case['uid']
        assert case['view_ids']==contract['views'][uid]
        raw=backend.estimate_groups(case['views'],jobs,ROOT/'poly_cache','cuda',seed=74)
        if any(p['status']!='ok' for p in raw.values()):
            print('defer',uid)
            break
        result={k:{f:v[f] for f in ('status','reason','polygon','seconds','contract','cache_hit') if f in v}
                for k,v in raw.items()}
        if dst(case).exists():
            break
        save(dst(case),dict(ids=case['view_ids'],predictions=result))
        print(i+1,uid,flush=True)


if __name__=='__main__':
    with (ROOT/'prefetch.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
