#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 /path/to/10min_video.mp4 [experiment_name]"
  exit 2
fi

VIDEO="$1"
EXP="${2:-exp_10min_v6_yaml}"

python run_pipeline.py \
  "$VIDEO" \
  --experiment-name "$EXP" \
  --sku-config configs/sku/v6.yaml \
  --det-every 50 \
  --det-batch-size 4 \
  --disable-viewpoint-trigger \
  --sam-chunk-frames 0 \
  --sam-chunk-overlap -1 \
  --min-free-vram-gb 5 \
  --min-available-ram-gb 10 \
  --nms-iou 0.65 \
  --label-iou 0.30 \
  --semantic-verify-iou 0.35
