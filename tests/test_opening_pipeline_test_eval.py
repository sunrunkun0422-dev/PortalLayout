"""Exercise the frozen raw-label test report with synthetic seam and failures."""
import json
import os
import subprocess
import sys
from pathlib import Path

from portallayout.utils.room_feature_cache import content_hash


def test_frozen_report_uses_common_coverage_and_one_to_one(tmp_path):
    base=tmp_path/'data';root=base/'frozen_test_500_20261110';root.mkdir(parents=True)
    labels=[];rows={k:[] for k in ('A_old','A_new','B','C','D')}
    for i in range(500):
        uid=f'h/panos/{i}.jpg'
        door={'instance_id':uid+'#d','category':'door','u_start':.25,'u_end':.5,'wraps_seam':False,'full_circle':False}
        opening={'instance_id':uid+'#o','category':'opening','u_start':.5,'u_end':.625,'wraps_seam':False,'full_circle':False}
        labels.append({'pano_id':uid,'house_id':'h','instances':[door,opening]})
        for k in ('A_old','A_new','B'):rows[k].append({'pano_id':uid,'status':'ok','probability':[0,1,1,0]})
        cand={'candidate_id':'c','category':'door','score':None,'u_start':.25,'u_end':.5,'wraps_seam':False,'full_circle':False}
        rows['C'].append({'pano_id':uid,'status':'conversion_failed' if i==0 else 'ok','candidates':[] if i==0 else [cand]})
        rows['D'].append({'pano_id':uid,'status':'inference_failed' if i==1 else 'ok','candidates':[] if i==1 else [cand]})
    def save(name,records):
        (root/name).write_text(''.join(json.dumps(x)+'\n' for x in records))
    save('labels.raw.jsonl',labels)
    for k in ('A_old','A_new','B'):save(k+'_probability.jsonl',rows[k])
    for k in ('C','D'):save(k+'.jsonl',rows[k])
    manifest={'outputs_sha256':{'labels.raw.jsonl':content_hash(root/'labels.raw.jsonl')},'workpoints':{'A_old':.5,'A_new':.5,'B':.5,'C':None,'D':.5}}
    (root/'manifest.json').write_text(json.dumps(manifest))
    original=Path('tools/evaluate_frozen_opening_test_20261110.py').read_text()
    source=original.replace("base=pathlib.Path('outputs/opening_recall_comparison_20261108')",'base=pathlib.Path('+repr(str(base))+')')
    script=tmp_path/'runner.py';script.write_text(source)
    env=dict(os.environ);env['PYTHONPATH']=str(Path.cwd())+os.pathsep+env.get('PYTHONPATH','')
    subprocess.run([sys.executable,str(script)],check=True,env=env,capture_output=True,text=True)
    report=json.loads((root/'evaluation.json').read_text())
    assert report['common_images']==498
    assert report['coverage']['C']['conversion_failed']==1
    assert report['coverage']['D']['inference_failed']==1
    assert report['results']['A_new']['0.5']['door_tp']==498
    assert report['results']['A_new']['0.5']['opening_tp']==0
    assert report['results']['D']['0.5']['opening_recall'] is None
