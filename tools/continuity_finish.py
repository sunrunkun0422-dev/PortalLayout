"""Wait for complete PolyLayout fits, then produce the frozen comparison and plots."""
import fcntl
import subprocess
import sys
import time
from portallayout.continuity_evidence.records import ROOT,OUT,read,digest,save,groups


def main():
    done=ROOT/'pairs_done.json'
    while not done.exists():
        time.sleep(20)
    assert read(done)==dict(rooms=len(groups()['test']),contract=digest(ROOT/'pair_contract.json'))
    for args in [('pool','pairs'),('score','pairs'),('report',),('audit',),('figures',)]:
        print('starting',*args,flush=True)
        subprocess.run([sys.executable,'-u','-m','tools.continuity_'+args[0],*args[1:]],check=True)
    save(ROOT/'completed.json',{p.name:digest(p) for p in OUT.iterdir()
                               if p.suffix in {'.png','.pdf','.csv','.json'} and p.name!='interim.json'})
    print('complete',flush=True)


if __name__=='__main__':
    with (ROOT/'finish.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
