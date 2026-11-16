#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/feixia/pythonProject/AAAsrk/PortalLayout
export PYTHONPATH=/home/feixia/pythonProject/AAAsrk/PortalLayout PYTHONUNBUFFERED=1
py=/home/feixia/anaconda3/envs/bi_layout/bin/python
base=outputs/opening_recall_comparison_20261108/fused_A_20261111_recovery
previous=outputs/opening_recall_comparison_20261108/fused_A_20261110_cpu
original=outputs/opening_recall_comparison_20261108/fused_A_20261110
frozen="$original/frozen_splits"
prior=outputs/opening_recall_comparison_20261108/opening_A_full_training_20261110
raw=/home/feixia/pythonProject/AAAsrk/zind/data
salve=/home/feixia/pythonProject/AAAsrk/salve/data/ZInD_HorizonNet_predictions/horizon_net
exec 9>"$base/pipeline.lock"
flock -n 9 || { echo 'pipeline is already running' >&2; exit 1; }

status() {
  "$py" - "$base/pipeline_status.json" "$1" "$2" <<'PY'
import datetime,json,os,sys,tempfile
path,state,phase=sys.argv[1:]
row={'status':state,'phase':phase,'updated_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
fd,tmp=tempfile.mkstemp(dir=os.path.dirname(path),suffix='.json')
with os.fdopen(fd,'w') as f:json.dump(row,f,indent=2);f.write('\n')
os.replace(tmp,path)
PY
  printf 'Pipeline %s: %s\n' "$1" "$2"
}
phase=startup
trap 'code=$?; status failed "$phase (exit $code)"; exit "$code"' ERR
status running "$phase"
"$py" tools/verify_fused_recovery_pipeline_20261111.py

phase=waiting_for_spatial_cache
status running "$phase"
while true; do
  if [[ -f "$original/cache2d/status.json" ]]; then
    cache_status=$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["status"])' "$original/cache2d/status.json")
    if [[ "$cache_status" == complete ]]; then break; fi
    if [[ "$cache_status" == complete_with_failures ]]; then echo 'training feature cache has failures' >&2; false; fi
  fi
  if ! systemctl --user is-active --quiet portallayout-fused-cache-20261110.service; then
    echo 'spatial cache stopped before completion; inspect cache.log and resume cache service' >&2
    false
  fi
  sleep 30
done
"$py" tools/verify_fused_recovery_pipeline_20261111.py
"$py" - "$original/cache2d/status.json" "$original/cache2d/index.json" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]));i=json.load(open(sys.argv[2]))
if s['completed']!=54533 or s['failures'] or len(i['items'])!=54533:raise ValueError('unexpected full feature coverage')
PY

for mode in visual visual_structure visual_structure_geometry; do
  phase="train_$mode"
  status running "$phase"
  "$py" tools/verify_fused_recovery_pipeline_20261111.py
  destination="$base/train_$mode"
  complete=0
  if [[ -f "$destination/training_report.json" && -f "$destination/best.pt" && -f "$destination/last.pt" ]]; then
    if "$py" -c 'import json,sys;sys.exit(0 if json.load(open(sys.argv[1])).get("status") in ("complete","early_stopped") else 1)' "$destination/training_report.json"; then complete=1; fi
  fi
  if [[ "$complete" == 0 ]]; then
    resume=()
    if [[ -f "$destination/last.pt" ]]; then resume=(--resume); fi
    "$py" tools/train_fused_openings_recovery_20261111.py --train-labels "$prior/fit.labels.jsonl" \
      --selection-labels "$prior/selection.labels.jsonl" --one-d-index "$prior/cache/index.json" \
      --two-d-index "$original/cache2d/index.json" --initial-head "$prior/train/best.pt" --output "$destination" \
      --mode "$mode" --device cuda:0 --batch-size 16 --workers 8 --cpu-threads 12 --seed 123 --lr .0003 \
      --epochs 20 --min-epochs 10 --patience 3 "${resume[@]}"
  fi
done

verify_export() {
  "$py" - "$1" "$2" <<'PY'
import json,sys
load=lambda p:[json.loads(x) for x in open(p) if x.strip()]
a,b=load(sys.argv[1]),load(sys.argv[2]);ids=lambda x:{r['pano_id'] for r in x}
if len(a)!=len(b) or len(ids(a))!=len(a) or ids(a)!=ids(b):raise ValueError('incomplete prediction export')
PY
}
ensure_export() {
  local destination="$1" inputs="$2"; shift 2
  if [[ ! -f "$destination" ]]; then "$@"; fi
  verify_export "$destination" "$inputs"
}
prepare_split() {
  local group="$1" group_dir="$base/$1" inputs="$frozen/$1.inputs.jsonl"
  mkdir -p "$group_dir/predictions"
  phase="${group}_one_dimensional_features"; status running "$phase"
  if [[ ! -f "$group_dir/cache1d/index.json" ]]; then
    "$py" tools/cache_raw_opening_features_20261110.py --inputs "$inputs" --output "$group_dir/cache1d" --raw-root "$raw" --device cuda:0
  fi
  phase="${group}_two_dimensional_features"; status running "$phase"
  if [[ ! -f "$group_dir/cache2d/index.json" ]]; then
    if ! "$py" tools/cache_fused_opening_features_20261110.py --inputs "$inputs" --one-d-index "$group_dir/cache1d/index.json" --output "$group_dir/cache2d" --raw-root "$raw" --device cuda:0; then
      "$py" - "$group_dir/cache2d/status.json" "$group_dir/cache2d/index.json" <<'PY'
import json,os,sys
if not os.path.isfile(sys.argv[2]) or json.load(open(sys.argv[1])).get('status')!='complete_with_failures':
 raise ValueError('spatial cache failed without a complete failure manifest')
PY
    fi
  fi
  phase="${group}_salve_and_initial_A"; status running "$phase"
  ensure_export "$group_dir/predictions/C.jsonl" "$inputs" "$py" -m portallayout openings benchmark salve \
    --inputs "$inputs" --prediction-root "$salve" --raw-root "$raw" --output "$group_dir/predictions/C.jsonl"
  ensure_export "$group_dir/predictions/A_initial.jsonl" "$inputs" "$py" -m portallayout openings benchmark predict-head \
    --inputs "$inputs" --cache-index "$group_dir/cache1d/index.json" --checkpoint "$prior/train/best.pt" \
    --output "$group_dir/predictions/A_initial.jsonl" --threshold .05 --device cuda:0
  for mode in full legacy visual visual_structure visual_structure_geometry; do
    phase="${group}_predict_$mode"; status running "$phase"
    checkpoint="$base/train_$mode/best.pt"
    if [[ "$mode" == full || "$mode" == legacy ]]; then checkpoint="$previous/train_$mode/best.pt"; fi
    ensure_export "$group_dir/predictions/$mode.jsonl" "$inputs" "$py" tools/predict_fused_openings_20261110.py \
      --inputs "$inputs" --one-d-index "$group_dir/cache1d/index.json" --two-d-index "$group_dir/cache2d/index.json" \
      --checkpoint "$checkpoint" --output "$group_dir/predictions/$mode.jsonl" --device cuda:0
  done
}

prepare_split calibration
phase=freeze_calibration_workpoints; status running "$phase"
"$py" tools/verify_fused_recovery_pipeline_20261111.py
if [[ ! -f "$base/calibration/workpoints.json" ]]; then
  "$py" tools/evaluate_fused_openings_20261110.py --phase calibration --labels "$frozen/calibration.labels.raw.jsonl" \
    --prediction-dir "$base/calibration/predictions" --output "$base/calibration/workpoints.json"
fi

prepare_split evaluation
phase=evaluation_opening_objects; status running "$phase"
"$py" tools/verify_fused_recovery_pipeline_20261111.py
threshold=$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["workpoints"]["full"]["threshold"])' "$base/calibration/workpoints.json")
ensure_export "$base/evaluation/full_objects.jsonl" "$frozen/evaluation.inputs.jsonl" "$py" tools/predict_fused_openings_20261110.py \
  --inputs "$frozen/evaluation.inputs.jsonl" --one-d-index "$base/evaluation/cache1d/index.json" \
  --two-d-index "$base/evaluation/cache2d/index.json" --checkpoint "$previous/train_full/best.pt" \
  --output "$base/evaluation/full_objects.jsonl" --threshold "$threshold" --center-threshold "$threshold" --device cuda:0
phase=frozen_evaluation; status running "$phase"
if [[ ! -f "$base/evaluation/report.json" ]]; then
  "$py" tools/evaluate_fused_openings_20261110.py --phase evaluation --labels "$frozen/evaluation.labels.raw.jsonl" \
    --prediction-dir "$base/evaluation/predictions" --workpoints "$base/calibration/workpoints.json" \
    --object-predictions "$base/evaluation/full_objects.jsonl" --output "$base/evaluation/report.json"
fi
phase=complete
status complete "$phase"
