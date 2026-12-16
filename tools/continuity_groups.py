"""Freeze all three unordered pairings without consulting annotation-based cuts."""
import fcntl
import itertools
import shutil
import time
from pathlib import Path
from experiments.polylayout_four_view import polylayout_backend as backend
from portallayout.continuation.inputs import ROOT as PREVIOUS, groups, read, save, digest, dataset

ROOT = PREVIOUS.parents[2]/"continuity_evidence/runs/study"
PAIRS = tuple(itertools.combinations(range(4),2))


def main():
    ids = read(PREVIOUS/"frozen/four/controls.json")["contract"]["ids"]
    src = backend.HERE/"runs/study/poly_cache"
    cache = ROOT/"poly_cache"
    for part in ("predictions","lines"):
        if not (cache/part).exists():
            shutil.copytree(src/part,cache/part)
    stamp = dict(views=ids,backend=digest(Path(backend.__file__)),code=digest(Path(__file__)),seed=74)
    contract = ROOT/"pair_contract.json"
    if contract.exists() and read(contract)!=stamp:
        raise ValueError("Changed pairing contract")
    save(contract,stamp)
    jobs={"whole":list(range(4)),**{f"{i}{j}":[i,j] for i,j in PAIRS}}
    cases=dataset.iter_cases("test",seed=1,uids=groups()["test"])
    done=[]
    for n,case in enumerate(cases,1):
        uid=case["uid"]
        assert ids[uid]==case["view_ids"]
        out=ROOT/"pairs"/(uid+".json")
        if out.exists():
            done.append(uid)
            continue
        start=time.monotonic()
        for retry in range(2):
            raw=backend.estimate_groups(case["views"],jobs,cache,"cuda",seed=74)
            if all(v['status']!='backend_failed' for v in raw.values()):
                break
        if any(v['status']=='backend_failed' for v in raw.values()):
            raise RuntimeError(str([p.get('reason') for p in raw.values()]))
        result={k:{f:v[f] for f in ('status','reason','polygon','seconds','contract','cache_hit') if f in v}
                for k,v in raw.items()}
        save(out,dict(ids=ids[uid],predictions=result))
        done.append(uid)
        print(n,uid,sum(p.get("cache_hit",False) for p in raw.values()),round(time.monotonic()-start,2),
              [p.get("reason") for p in raw.values() if p["status"]!="ok"],flush=True)
    assert set(done)==set(ids)
    save(ROOT/"pairs_done.json",dict(rooms=len(done),contract=digest(contract)))


if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"pair.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
