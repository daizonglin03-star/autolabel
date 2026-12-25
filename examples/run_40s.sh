#!/usr/bin/env bash
set -euo pipefail

VIDEO="${1:-/home/yhn/Downloads/test_first_40s.mp4}"
EXP="${2:-exp_40s_v6_yaml}"

python run_pipeline.py \
  "$VIDEO" \
  --experiment-name "$EXP" \
  --sku-config configs/sku/v6.yaml \
  --det-every 25 \
  --det-batch-size 4 \
  --disable-viewpoint-trigger \
  --nms-iou 0.65 \
  --label-iou 0.30 \
  --semantic-verify-iou 0.35
