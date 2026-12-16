import argparse
from concurrent.futures import ProcessPoolExecutor
from portallayout.continuity_evidence.assessment import (
    ROOT,read,save,ledger,measure,calibrate,decide,digest)


def main(mode):
    for stage in (['pairs'] if mode=='pairs' else ['calibration','four','all','extended']):
        with ProcessPoolExecutor(max_workers=4) as ex:
            records=dict(ex.map(measure,[(stage,u) for u in ledger(stage)],chunksize=4))
        if stage=='calibration':
            grid=calibrate(records)
            path=ROOT/'calibration.json'
            if path.exists() and read(path)!=grid:
                raise ValueError("Changed calibration")
            save(path,grid)
            print(grid['selected'])
        gate=read(ROOT/'calibration.json')['selected']
        for runs in records.values():
            for r in runs.values():
                r['choices']=decide(r,gate['wr'] if gate else 0,gate['wo'] if gate else 0)
                if not gate:
                    for k in ('aligned','aligned_split','reliable','shift64','shift128','shift192'):
                        r['choices'].pop(k,None)
                del r['terms']
        save(ROOT/f'results_{stage}.json',dict(gate=digest(ROOT/'calibration.json'),records=records))
        print(stage,len(records),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['main','pairs'])
    main(parser.parse_args().mode)
