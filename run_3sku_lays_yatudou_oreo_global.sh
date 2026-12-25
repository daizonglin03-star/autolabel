#!/usr/bin/env bash

# Run the dedicated three-snack annotator on every non-empty global-view
# timestamp folder. Each folder gets its own output because frame stems repeat.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ANNOTATOR="${SCRIPT_DIR}/auto_annotate_lays_yatudou_oreo_locateanything3b_sam.py"
INPUT_ROOT="${INPUT_ROOT:-/home/yhn/Downloads/6SKU/00_全局视角}"
THREADS="${PIPELINE_THREADS:-32}"
BATCH_SIZE="${PIPELINE_BATCH_SIZE:-8}"
PYTHON_COMMAND=("${PIPELINE_PYTHON:-/home/yhn/miniforge3/envs/locateanything/bin/python}")

if [[ ! -x "${PYTHON_COMMAND[0]}" ]]; then
    PYTHON_COMMAND=(python)
fi

mapfile -t INPUT_DIRS < <(
    find "$INPUT_ROOT" -mindepth 1 -maxdepth 1 -type d -name '20261015_*' -print \
        | while IFS= read -r d; do
            if find "$d" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.bmp' -o -iname '*.webp' \) -print -quit | grep -q .; then
                printf '%s\n' "$d"
            fi
        done | sort
)

if [[ "${#INPUT_DIRS[@]}" -eq 0 ]]; then
    printf '[ERROR] no non-empty 20261015_* image folders under %s\n' "$INPUT_ROOT" >&2
    exit 1
fi

for input_dir in "${INPUT_DIRS[@]}"; do
    output_dir="${input_dir%/}_3sku_lays_yatudou_oreo_obb_v2"
    printf '\n[PIPELINE] %s -> %s\n' "$input_dir" "$output_dir"
    env \
        OMP_NUM_THREADS="$THREADS" \
        MKL_NUM_THREADS="$THREADS" \
        OPENBLAS_NUM_THREADS="$THREADS" \
        NUMEXPR_NUM_THREADS="$THREADS" \
        "${PYTHON_COMMAND[@]}" "$ANNOTATOR" \
        --input-dir "$input_dir" \
        --output-dir "$output_dir" \
        --batch-size "$BATCH_SIZE" \
        --recursive \
        --force
done

printf '\n[PIPELINE] completed %d global-view folders.\n' "${#INPUT_DIRS[@]}"
