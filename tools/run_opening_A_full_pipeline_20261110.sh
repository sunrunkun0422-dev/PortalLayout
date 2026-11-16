#!/usr/bin/env bash
set -euo pipefail
cd /home/feixia/pythonProject/AAAsrk/PortalLayout
export PYTHONUNBUFFERED=1
py=/home/feixia/anaconda3/envs/bi_layout/bin/python
base=outputs/opening_recall_comparison_20261108
run_dir="$base/opening_A_full_training_20261110"
test_dir="$base/frozen_test_full_500_20261110"
raw=/home/feixia/pythonProject/AAAsrk/zind/data
cfg=experiments/opening_recall_comparison_20261108/protocol_conservative.json
upstream="$base/dq_source/HorizonNet.py"
salve=/home/feixia/pythonProject/AAAsrk/salve/data/ZInD_HorizonNet_predictions/horizon_net
"$py" tools/verify_opening_full_pipeline_contract_20261110.py
stage() { "$py" - "$run_dir/pipeline_status.json" "$1" <<'PY'
import datetime,json,os,sys,tempfile
path,phase=sys.argv[1:];value={'status':'running','phase':phase,'updated_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()};fd,tmp=tempfile.mkstemp(dir=os.path.dirname(path),suffix='.json')
with os.fdopen(fd,'w') as f:json.dump(value,f,indent=2);f.write('\n')
os.replace(tmp,path)
PY
printf 'Stage: %s\n' "$1"; }
check_export() { "$py" - "$1" "$2" <<'PY'
import json,sys
rows=lambda p:[json.loads(x) for x in open(p) if x.strip()]
a,b=rows(sys.argv[1]),rows(sys.argv[2]);ids=lambda r:{x['pano_id'] for x in r}
if len(a)!=len(b) or len(ids(a))!=len(a) or ids(a)!=ids(b):raise ValueError('prediction export is incomplete or identities differ')
PY
}
ensure_export() { local output="$1" inputs="$2";shift 2;if [[ -f "$output" ]]; then check_export "$output" "$inputs";else "$@";check_export "$output" "$inputs";fi; }
stage cache_training_features
"$py" tools/cache_raw_opening_features_20261110.py --inputs "$run_dir/combined.inputs.jsonl" --output "$run_dir/cache" --raw-root "$raw" --device cuda:0
stage prepare_training_inputs
"$py" tools/prepare_full_A_training_20261110.py
stage train_A
finished=0
if [[ -f "$run_dir/train/training_report.json" && -f "$run_dir/train/best.pt" && -f "$run_dir/train/last.pt" ]]; then
 if "$py" -c 'import json,sys;sys.exit(0 if json.load(open(sys.argv[1])).get("status") in ("complete","early_stopped") else 1)' "$run_dir/train/training_report.json"; then finished=1;fi
fi
if [[ "$finished" == 0 ]]; then
 resume_args=()
 if [[ -f "$run_dir/train/last.pt" ]]; then resume_args=(--resume)
 elif [[ -d "$run_dir/train" ]] && [[ -n "$(ls -A "$run_dir/train")" ]]; then archive="$run_dir/train.incomplete.$(date -u +%Y%m%dT%H%M%S).$$";mv "$run_dir/train" "$archive";printf 'Archived interrupted first-epoch run at %s\n' "$archive";fi
 "$py" tools/train_raw_full_A_lazy_20261110.py train-head --train-labels "$run_dir/training_sources/fit.labels.jsonl" --val-labels "$run_dir/training_sources/selection.labels.jsonl" --cache-index "$run_dir/cache/index.json" --protocol "$cfg" --provenance "$run_dir/backbone_provenance.json" --output "$run_dir/train" --model A --seed 123 --epochs 20 --min-epochs 10 --early-stop-patience 3 --batch-size 64 --lr .001 --device cuda:0 --diagnostic-allow-unverified --raw-zind --initial-head checkpoints/Opening_Head/zind_matching_v1/best.pt "${resume_args[@]}"
fi
stage select_A_validation_workpoint
selection_inputs="$run_dir/selection.inputs.jsonl"
ensure_export "$run_dir/new_A_validation_probabilities.jsonl" "$selection_inputs" "$py" -m portallayout openings benchmark predict-head --inputs "$selection_inputs" --cache-index "$run_dir/cache/index.json" --checkpoint "$run_dir/train/best.pt" --output "$run_dir/new_A_validation_probabilities.jsonl" --threshold .05 --device cuda:0
"$py" tools/evaluate_full_A_selection_20261110.py
stage freeze_test_manifest
"$py" tools/prepare_frozen_opening_full_test_20261110.py
inputs="$test_dir/inputs.jsonl"
stage test_legacy_A_and_B
"$py" tools/predict_legacy_opening_comparison_20261110.py --method A --inputs "$inputs" --raw-root "$raw" --output "$test_dir/A_old_probability.jsonl" --device cuda:0
"$py" tools/predict_legacy_opening_comparison_20261110.py --method B --inputs "$inputs" --raw-root "$raw" --output "$test_dir/B_probability.jsonl" --device cuda:0
check_export "$test_dir/A_old_probability.jsonl" "$inputs";check_export "$test_dir/B_probability.jsonl" "$inputs"
stage test_salve
ensure_export "$test_dir/C.jsonl" "$inputs" "$py" -m portallayout openings benchmark salve --inputs "$inputs" --prediction-root "$salve" --raw-root "$raw" --output "$test_dir/C.jsonl"
stage test_DQ
threshold=$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["workpoints"]["D"])' "$test_dir/manifest.json")
ensure_export "$test_dir/D.jsonl" "$inputs" "$py" -m portallayout openings benchmark predict-dq --inputs "$inputs" --raw-root "$raw" --upstream-model "$upstream" --checkpoint "$base/dq_subset_train_seed123_20000_20261109/best.pt" --output "$test_dir/D.jsonl" --threshold "$threshold" --device cuda:0
stage test_A_feature_cache
"$py" tools/cache_raw_opening_features_20261110.py --inputs "$inputs" --output "$test_dir/A_cache" --raw-root "$raw" --device cuda:0
stage test_A_prediction
ensure_export "$test_dir/A_new_probability.jsonl" "$inputs" "$py" -m portallayout openings benchmark predict-head --inputs "$inputs" --cache-index "$test_dir/A_cache/index.json" --checkpoint "$run_dir/train/best.pt" --output "$test_dir/A_new_probability.jsonl" --threshold .05 --device cuda:0
stage evaluate_frozen_test
if [[ ! -f "$test_dir/evaluation.json" ]]; then "$py" tools/evaluate_frozen_opening_full_test_20261110.py;fi
"$py" - "$run_dir/pipeline_status.json" <<'PY'
import datetime,json,os,sys,tempfile
path=sys.argv[1];v={'status':'complete','phase':'complete','updated_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()};fd,tmp=tempfile.mkstemp(dir=os.path.dirname(path),suffix='.json')
with os.fdopen(fd,'w') as f:json.dump(v,f,indent=2);f.write('\n')
os.replace(tmp,path)
PY
