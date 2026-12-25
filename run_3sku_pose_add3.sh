#!/usr/bin/env bash
# Full directory 3 by default. --sample-size 20 selects only the fixed random sample.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
POSE_PYTHON="${PIPELINE_PYTHON:-/home/yhn/miniforge3/envs/locateanything/bin/python}"
POSE_THREADS="${PIPELINE_THREADS:-32}"
[[ -x "$POSE_PYTHON" ]] || { printf 'Python not found: %s\n' "$POSE_PYTHON" >&2; exit 1; }
exec env \
    OMP_NUM_THREADS="$POSE_THREADS" \
    MKL_NUM_THREADS="$POSE_THREADS" \
    OPENBLAS_NUM_THREADS="$POSE_THREADS" \
    NUMEXPR_NUM_THREADS="$POSE_THREADS" \
    "$POSE_PYTHON" -u "$SCRIPT_DIR/auto_annotate_3sku_pose_add3_locateanything3b_sam.py" \
    --threads "$POSE_THREADS" \
    --batch-size "${PIPELINE_BATCH_SIZE:-16}" \
    --reuse-locate-cache \
    "$@"
