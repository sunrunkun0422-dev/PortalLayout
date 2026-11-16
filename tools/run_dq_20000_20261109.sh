#!/usr/bin/env bash
set -euo pipefail
cd /home/feixia/pythonProject/AAAsrk/PortalLayout
run_dir=outputs/opening_recall_comparison_20261108/dq_subset_train_seed123_20000_20261109
resume_args=()
if [[ -f "$run_dir/last.pt" ]]; then
    resume_args=(--resume)
    printf 'Resuming completed epoch from %s/last.pt\n' "$run_dir"
elif [[ -d "$run_dir" ]] && [[ -n "$(ls -A "$run_dir")" ]]; then
    archive="${run_dir}.incomplete.$(date -u +%Y%m%dT%H%M%S).$$"
    mv "$run_dir" "$archive"
    printf 'Archived incomplete first-epoch output at %s\n' "$archive"
fi
exec /home/feixia/anaconda3/envs/bi_layout/bin/python -u -m portallayout openings benchmark train-dq \
    --train-labels outputs/opening_recall_comparison_20261108/dq_subset_seed123_20000_20261109/fit.labels.jsonl \
    --val-labels outputs/opening_recall_comparison_20261108/dq_subset_seed123_20000_20261109/selection.labels.jsonl \
    --protocol experiments/opening_recall_comparison_20261108/protocol_conservative.json \
    --raw-root /home/feixia/pythonProject/AAAsrk/zind/data \
    --upstream-model outputs/opening_recall_comparison_20261108/dq_source/HorizonNet.py \
    --output "$run_dir" --raw-zind --diagnostic-allow-unverified \
    --imagenet-state /home/feixia/.cache/torch/hub/checkpoints/resnet50-19c8e357.pth \
    --provenance outputs/opening_recall_comparison_20261108/dq_raw_preflight_data_20261108/imagenet_provenance.json \
    --seed 123 --epochs 20 --min-epochs 10 --early-stop-patience 3 --batch-size 9 --lr 0.00035 --radius 29 --device cuda:0 "${resume_args[@]}"
