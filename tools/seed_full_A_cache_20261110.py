#!/usr/bin/env python
"""Share already completed unchanged 20k cache records via hard links."""
import datetime,json,os,pathlib
from portallayout.utils.room_feature_cache import content_hash,write_json_atomic
base=pathlib.Path('outputs/opening_recall_comparison_20261108');old=base/'opening_A_raw_training_20261110/cache';root=base/'opening_A_full_training_20261110';new=root/'cache';inputs=root/'combined.inputs.jsonl';ids={json.loads(x)['pano_id'] for x in inputs.open() if x.strip()}
if new.exists() and any(new.iterdir()):raise ValueError('refusing nonempty destination')
new.mkdir(exist_ok=True);(new/'features').mkdir(exist_ok=True);contract=json.loads((old/'contract.json').read_text());contract['inputs_sha256']=content_hash(inputs)
for name,sha in contract['files_sha256'].items():
 if content_hash(name)!=sha:raise ValueError('prior cached code/weights changed: '+name)
raw=(old/'records.jsonl').read_bytes();lines=raw.splitlines(keepends=True);records=[];seen=set()
for line in lines:
 if not line.endswith(b'\n'):continue
 row=json.loads(line);uid=row['pano_id']
 if uid in seen or uid not in ids:raise ValueError('duplicate or incompatible cached input')
 seen.add(uid)
 if row['status']=='ok':
  src=(old/row['feature_file']).resolve();src.relative_to(old.resolve());dst=(new/row['feature_file']).resolve();dst.relative_to(new.resolve())
  if not src.is_file():raise FileNotFoundError(str(src))
  os.link(str(src),str(dst))
 records.append(row)
write_json_atomic(new/'contract.json',contract)
with (new/'records.jsonl').open('x') as f:
 for row in records:f.write(json.dumps(row,separators=(',',':'))+'\n')
summary={'schema_version':'opening-benchmark.reused-feature-seed.v1','created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'previous_cache':str(old.resolve()),'previous_contract_sha256':content_hash(old/'contract.json'),'reused_records':len(records),'reused_feature_files':sum(x['status']=='ok' for x in records),'failed_records_preserved':sum(x['status']!='ok' for x in records),'new_input_count':len(ids),'mechanism':'hard links to existing immutable per-image feature files; extraction script verifies feature and source image hashes on resume','partial_tail_discarded_from_copy':bool(lines and not lines[-1].endswith(b'\n')),'old_cache_left_unchanged':True};write_json_atomic(root/'reuse_summary.json',summary);print(json.dumps(summary,ensure_ascii=False))
