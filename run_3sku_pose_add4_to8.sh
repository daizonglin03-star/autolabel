#!/usr/bin/env bash
# Run one GPU job at a time, in numerical directory order.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
TASK_PYTHON="${ANNOTATE_PYTHON:-/home/yhn/miniforge3/envs/locateanything/bin/python}"
TASK_FIRST="${1:-4}"
TASK_LAST="${2:-8}"
if ! [[ "$TASK_FIRST" =~ ^[4-8]$ && "$TASK_LAST" =~ ^[4-8]$ ]] || (( TASK_FIRST > TASK_LAST )); then
  echo 'Usage: bash run_3sku_pose_add4_to8.sh [first_directory 4-8] [last_directory 4-8]' >&2
  exit 2
fi
export PIPELINE_THREADS="${PIPELINE_THREADS:-32}"
TASK_EXTRA=()
if [[ "${ANNOTATE_FORCE:-0}" == 1 ]]; then TASK_EXTRA+=(--force); fi
mkdir -p logs/3sku_pose_add4_to8
for (( TASK_N=TASK_FIRST; TASK_N<=TASK_LAST; TASK_N++ )); do
  TASK_OUTPUT="/home/yhn/Downloads/3sku_pose_add/${TASK_N}_3sku_pose_auto"
  TASK_REVIEW="data/3sku_pose_add${TASK_N}_review20/final"
  # Reuse only completed, manually reviewed sample detections. SAM still runs
  # on every image during a fresh full export.
  "$TASK_PYTHON" - "$TASK_REVIEW" "$TASK_OUTPUT" <<'PY'
import json, shutil, sys
from pathlib import Path
review,out=map(Path,sys.argv[1:])
qa=review/'validation.json'; visual=review/'visual_review.json'
if not qa.exists() or not visual.exists():
    raise SystemExit(f'Finish fixed20 validation and visual review first: {review}')
q=json.loads(qa.read_text());v=json.loads(visual.read_text())
if q['images']!=20 or q['errors'] or not v.get('passed'):
    raise SystemExit(f'Fixed20 review failed: {review}')
cache=out/'cache/locate_results.json'
if not cache.exists():
    cache.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(review/'cache/locate_results.json',cache)
PY
  "$TASK_PYTHON" -u "auto_annotate_3sku_pose_add${TASK_N}_locateanything3b_sam.py" \
    --threads "$PIPELINE_THREADS" --batch-size "${ANNOTATE_BATCH_SIZE:-16}" --reuse-locate-cache \
    "${TASK_EXTRA[@]}" \
    2>&1 | tee "logs/3sku_pose_add4_to8/${TASK_N}.log"
  "$TASK_PYTHON" tools/review_3sku_pose_add.py "$TASK_OUTPUT" \
    2>&1 | tee "logs/3sku_pose_add4_to8/${TASK_N}_validation.log"
done
