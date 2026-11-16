#!/usr/bin/env bash
set -euo pipefail
cd /home/feixia/pythonProject/AAAsrk/PortalLayout
run_dir=outputs/opening_recall_comparison_20261108/dq_raw_training_seed123_20261108
resume_args=()
if [[ -f "$run_dir/last.pt" ]]; then
    resume_args=(--resume)
    printf 'Resuming from completed-epoch checkpoint %s/last.pt\n' "$run_dir"
elif [[ -d "$run_dir" ]] && [[ -n "$(ls -A "$run_dir")" ]]; then
    archive="${run_dir}.incomplete.$(date -u +%Y%m%dT%H%M%S).$$"
    mv "$run_dir" "$archive"
    printf 'Archived incomplete first-epoch output at %s; starting from epoch one.\n' "$archive"
fi
exec /home/feixia/anaconda3/envs/bi_layout/bin/python -u -m portallayout openings benchmark train-dq \
    --train-labels outputs/opening_recall_comparison_20261108/dq_raw_fit_selection_v2_20261108/fit.labels.unreviewed.jsonl \
    --val-labels outputs/opening_recall_comparison_20261108/dq_raw_fit_selection_v2_20261108/selection.labels.unreviewed.jsonl \
    --protocol experiments/opening_recall_comparison_20261108/protocol_conservative.json \
    --raw-root /home/feixia/pythonProject/AAAsrk/zind/data \
    --upstream-model outputs/opening_recall_comparison_20261108/dq_source/HorizonNet.py \
    --output "$run_dir" --raw-zind --diagnostic-allow-unverified \
    --imagenet-state /home/feixia/.cache/torch/hub/checkpoints/resnet50-19c8e357.pth \
    --provenance outputs/opening_recall_comparison_20261108/dq_raw_preflight_data_20261108/imagenet_provenance.json \
    --seed 123 --epochs 50 --batch-size 1 --lr 0.00035 --radius 29 --device cuda:0 "${resume_args[@]}"
