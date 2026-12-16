"""Resume the three evaluation phases after their GPU inputs become available."""
import fcntl
import subprocess
import sys
import time
from pathlib import Path
from portallayout.continuation.inputs import ROOT, read, groups, save, digest


def call(*args):
    print("starting", *args, flush=True)
    subprocess.run([sys.executable,'-X','faulthandler','-u','-m','tools.'+args[0],*args[1:]],check=True)


def main():
    g = groups()
    while not all((ROOT/'all'/(u+'.npz')).is_file() for u in g['test']):
        time.sleep(20)
    call('score_spatial_rooms','frozen','all')
    while not (ROOT/'freeze.json').exists():
        time.sleep(20)
    for mode in ('four','all'):
        call('score_spatial_rooms','learned',mode)
    while not (ROOT/'views.json').exists() or not (ROOT/'single.json').is_file():
        time.sleep(20)
    views=read(ROOT/'views.json')
    val=set(g['val'])
    needed={u for u,v in views.items() if u not in val and len(v['views'])==1}
    while set(read(ROOT/'single.json')['results']) != needed:
        time.sleep(20)
    for u,entry in views.items():
        if entry['status']=='ok' and digest(ROOT/'all'/(u+'.npz'))!=entry['sha256']:
            raise RuntimeError('Changed observations '+u)
    call('score_spatial_floors')
    save(ROOT/'evaluated.json',dict(training=digest(ROOT/'freeze.json'),views=digest(ROOT/'views.json')))
    print('scoring complete',flush=True)


if __name__=='__main__':
    with (ROOT/'score.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
