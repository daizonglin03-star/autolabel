#!/usr/bin/env bash
# Full Oreo dataset by default; --sample-size 10 uses only a fixed random sample; use --sample-size 30 --seed 20261104.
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
    "$POSE_PYTHON" -u "$SCRIPT_DIR/auto_annotate_oreo1_side_locateanything3b_sam.py" \
    --threads "$POSE_THREADS" \
    --batch-size "${PIPELINE_BATCH_SIZE:-16}" \
    --reuse-locate-cache \
    "$@"
