#!/usr/bin/env python
"""Deterministic house-isolated, image-uniform raw-ZInD DQ subset."""
import collections
import hashlib
import json
from pathlib import Path
from portallayout.opening_benchmark.dq import reviewed_door_targets
from portallayout.datasets.zind_floor_dataset import safe_path

source = Path('outputs/opening_recall_comparison_20261108/dq_raw_fit_selection_v2_20261108')
output = Path('outputs/opening_recall_comparison_20261108/dq_subset_seed123_20000_20261109')
raw_root = Path('/home/feixia/pythonProject/AAAsrk/zind/data')
protocol_path = Path('experiments/opening_recall_comparison_20261108/protocol_conservative.json')
protocol = json.loads(protocol_path.read_text())
if output.exists(): raise ValueError('output already exists')
output.mkdir(parents=True)
summary = {'schema_version':'opening-benchmark.dq-subset.v1','seed':123,'selection_rule':'ascending SHA256 of 123, role, and complete pano identity; sample only valid raw labels and existing image files','roles':{}, 'test_data_read':False,'note':'original annotations are unreviewed; not a 500-image test set'}
for role, n in [('fit',20000),('selection',500)]:
    src = source / (role + '.labels.unreviewed.jsonl')
    rows, exclusions = [], collections.Counter()
    for line in src.open():
        row = json.loads(line)
        if row['house_id'] not in protocol[role]: raise ValueError('house role mismatch')
        if row.get('label_source') != 'zind_layout_raw_projected_not_human_verified': raise ValueError('unexpected source')
        if row.get('source_issues'): exclusions['source_issues'] += 1; continue
        if not safe_path(raw_root, row['image_relative_path']).is_file(): exclusions['missing_image'] += 1; continue
        try: reviewed_door_targets(row, raw_zind=True)
        except (ValueError, TypeError, KeyError, IndexError): exclusions['invalid_door_geometry'] += 1; continue
        key = hashlib.sha256(('123\0'+role+'\0'+row['pano_id']).encode()).digest()
        rows.append((key, row['pano_id'], row))
    rows.sort(key=lambda x:(x[0],x[1]))
    if len(rows) < n: raise ValueError('not enough valid images')
    selected = [r for _,_,r in rows[:n]]
    if len({r['pano_id'] for r in selected}) != n: raise ValueError('duplicate image identity')
    dst = output / (role+'.labels.jsonl')
    with dst.open('x') as f:
        for row in selected: f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    summary['roles'][role]={'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'eligible_images':len(rows),'excluded':dict(exclusions),'selected_images':len(selected),'selected_houses':len({r['house_id'] for r in selected}),'images_with_doors':sum(any(i['category']=='door' for i in r['instances']) for r in selected),'door_instances':sum(i['category']=='door' for r in selected for i in r['instances']),'selected_sha256':hashlib.sha256(dst.read_bytes()).hexdigest()}
summary['protocol_sha256'] = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
(output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
