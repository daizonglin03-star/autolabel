#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
POSE_PYTHON="${PIPELINE_PYTHON:-/home/yhn/miniforge3/envs/locateanything/bin/python}"
exec env OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=32 "$POSE_PYTHON" -u \
  "$SCRIPT_DIR/auto_annotate_haoliyou_side_locateanything3b_sam.py" \
  --threads "${PIPELINE_THREADS:-32}" --batch-size "${PIPELINE_BATCH_SIZE:-6}" \
  --locate-max-new-tokens "${PIPELINE_LOCATE_TOKENS:-192}" \
  --output-dir /home/yhn/Desktop/data_sku/haoliyou_20261202_side_pose_auto \
  --sku-config "$SCRIPT_DIR/configs/sku/haoliyou/side_pose_20261202.yaml" --reuse-locate-cache "$@"
