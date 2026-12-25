#!/usr/bin/env bash
# Green Lays narrow side. Models run sequentially within an 11.5-GiB allocator cap.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
POSE_PYTHON="${PIPELINE_PYTHON:-/home/yhn/miniforge3/envs/locateanything/bin/python}"
POSE_THREADS="${PIPELINE_THREADS:-32}"
[[ -x "$POSE_PYTHON" ]] || { printf 'Python not found: %s\n' "$POSE_PYTHON" >&2; exit 1; }
exec env OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS="$POSE_THREADS" \
    "$POSE_PYTHON" -u "$SCRIPT_DIR/auto_annotate_lays_orin3_side_locateanything3b_sam.py" \
    --threads "$POSE_THREADS" --batch-size "${PIPELINE_BATCH_SIZE:-2}" \
    --reuse-locate-cache "$@"
