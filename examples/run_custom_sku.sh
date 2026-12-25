#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 /path/to/video.mp4 /path/to/sku.yaml [experiment_name]"
  exit 2
fi

VIDEO="$1"
SKU_CONFIG="$2"
EXP="${3:-exp_custom_skus}"

python run_pipeline.py \
  "$VIDEO" \
  --experiment-name "$EXP" \
  --sku-config "$SKU_CONFIG" \
  --det-every 25 \
  --det-batch-size 4 \
  --disable-viewpoint-trigger \
  --nms-iou 0.65 \
  --label-iou 0.30 \
  --semantic-verify-iou 0.35
