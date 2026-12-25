#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
POSE_PYTHON="${PIPELINE_PYTHON:-/home/yhn/miniforge3/envs/locateanything/bin/python}"
POSE_THREADS="${PIPELINE_THREADS:-32}"
exec env OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=16 TOKENIZERS_PARALLELISM=false \
    "$POSE_PYTHON" -u "$SCRIPT_DIR/auto_annotate_pejoy_side_locateanything3b_sam.py" \
    --threads "$POSE_THREADS" --batch-size "${PIPELINE_BATCH_SIZE:-2}" \
    --locate-max-new-tokens "${PIPELINE_LOCATE_TOKENS:-192}" --reuse-locate-cache "$@"
