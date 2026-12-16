from pathlib import Path
from portallayout.continuity_evidence import records,probe
from portallayout.continuity_evidence.records import ROOT,save,digest,read

if __name__=='__main__':
    stamp={p.name:digest(p) for p in [Path(m.__file__) for m in (records,probe)]+
           [ROOT/'signal_contract.json',ROOT/'signals_done.json',Path(records.data.__file__)]}
    marker=ROOT/'probe_contract.json'
    if marker.exists() and read(marker)!=stamp:
        raise ValueError('Probe inputs changed')
    save(marker,stamp)
    records.prepare_labels()
    probe.train()
