#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
TASK_PYTHON="${ANNOTATE_PYTHON:-/home/yhn/miniforge3/envs/locateanything/bin/python}"
TASK_MODE="${1:-full}"
export PIPELINE_THREADS="${PIPELINE_THREADS:-32}"
mkdir -p logs/lays7
if [[ "$TASK_MODE" == full ]]; then
 "$TASK_PYTHON" - <<'PY'
from pathlib import Path
import json,shutil,hashlib
root=Path.cwd();review=root/'data/lays7_review20/final';plan=json.loads((root/'configs/sku/lays7/plan.json').read_text());qa=json.loads((review/'validation.json').read_text());visual=json.loads((review/'visual_review.json').read_text())
if qa['images']!=20 or qa['fixed20_manual_inventory_checked']!=20 or qa['errors'] or not visual.get('passed'):
 raise SystemExit('Finish the existing fixed20 geometry, inventory and visual review before full inference.')
for path,signature in visual['reviewed_files'].items():
 if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=signature:raise SystemExit(f'Review signature changed: {path}; rerun fixed20 QA.')
out=Path(plan['output']);out.mkdir(parents=True,exist_ok=True)
for folder in review.iterdir():
 if not folder.is_dir():continue
 src=folder/'cache';dst=out/folder.name/'cache'
 if src.exists():
  dst.mkdir(parents=True,exist_ok=True)
  for p in src.iterdir():
   target=dst/p.name
   if not target.exists():shutil.copy2(p,target)
shutil.copy2(review/'visual_review.json',out/'fixed20_visual_review.json')
shutil.copy2(review/'validation.json',out/'fixed20_validation.json')
source=Path(plan['source']);paths=sorted(p for p in source.glob('*/*') if p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.webp'})
manifest=dict(root=str(source),images=len(paths),files=[dict(source=str(p),relative_path=str(p.relative_to(source)),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths])
(out/'source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
(out/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2))
(out/'label_map.json').write_text(json.dumps(plan['classes'],ensure_ascii=False,indent=2))
PY
elif [[ "$TASK_MODE" != review ]]; then
 echo 'Usage: bash run_lays7_frontrow.sh [review|full]' >&2
 exit 2
fi
"$TASK_PYTHON" -u auto_annotate_lays7_locateanything3b_sam.py --mode "$TASK_MODE" \
 --batch-size "${ANNOTATE_BATCH_SIZE:-16}" --threads "$PIPELINE_THREADS" \
 2>&1 | tee "logs/lays7/${TASK_MODE}_run.log"
if [[ "$TASK_MODE" == review ]]; then
 "$TASK_PYTHON" tools/review_lays7.py data/lays7_review20/final --render
else
 "$TASK_PYTHON" tools/review_lays7.py /home/yhn/Downloads/D435_20261030_Lays_7_annotated
 "$TASK_PYTHON" tools/finalize_lays7.py
fi
