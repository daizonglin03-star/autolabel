#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
POSE_PYTHON="${PIPELINE_PYTHON:-/home/yhn/miniforge3/envs/locateanything/bin/python}"
exec env OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=32 "$POSE_PYTHON" -u \
 "$SCRIPT_DIR/auto_annotate_qdi_side_locateanything3b_sam.py" \
 --threads 32 --batch-size "${PIPELINE_BATCH_SIZE:-8}" --locate-max-new-tokens 256 --seed 20261202 --reuse-locate-cache "$@"
