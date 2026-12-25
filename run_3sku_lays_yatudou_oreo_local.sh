#!/usr/bin/env bash

# Annotate all local shelf sequences in groups 02, 03, 04, 05 and 07.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ANNOTATOR="${SCRIPT_DIR}/auto_annotate_lays_yatudou_oreo_local_locateanything3b_sam.py"
INPUT_ROOT="${INPUT_ROOT:-/home/yhn/Downloads/6SKU}"
THREADS="${PIPELINE_THREADS:-32}"
BATCH_SIZE="${PIPELINE_BATCH_SIZE:-8}"
CONDA_ENV="${PIPELINE_CONDA_ENV:-locateanything}"
DRY_RUN=0
EXTRA_ARGS=()

for arg in "$@"; do
    if [[ "$arg" == "--dry-run" ]]; then
        DRY_RUN=1
    else
        EXTRA_ARGS+=("$arg")
    fi
done

if [[ -n "${PIPELINE_PYTHON:-}" ]]; then
    [[ -x "$PIPELINE_PYTHON" ]] || { printf '[ERROR] PIPELINE_PYTHON is not executable: %s\n' "$PIPELINE_PYTHON" >&2; exit 1; }
    PYTHON_COMMAND=("$PIPELINE_PYTHON")
elif [[ -x "/home/yhn/miniforge3/envs/${CONDA_ENV}/bin/python" ]]; then
    PYTHON_COMMAND=("/home/yhn/miniforge3/envs/${CONDA_ENV}/bin/python")
elif [[ "${CONDA_DEFAULT_ENV:-}" == "$CONDA_ENV" && -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    PYTHON_COMMAND=("${CONDA_PREFIX}/bin/python")
else
    CONDA_COMMAND="${CONDA_EXE:-$(command -v conda || true)}"
    [[ -n "$CONDA_COMMAND" ]] || { printf '[ERROR] conda was not found; activate %s or set PIPELINE_PYTHON.\n' "$CONDA_ENV" >&2; exit 1; }
    PYTHON_COMMAND=("$CONDA_COMMAND" run --no-capture-output -n "$CONDA_ENV" python)
fi

count_images() {
    find "$1" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.bmp' -o -iname '*.webp' \) -print | wc -l
}

INPUT_GROUPS=(
    "02_一层货架0度"
    "03_一层货架其他角度"
    "04_二层货架0度"
    "05_二层货架其他视角"
    "07_三层货架其他视角"
)

for group in "${INPUT_GROUPS[@]}"; do
    group_dir="${INPUT_ROOT}/${group}"
    [[ -d "$group_dir" ]] || { printf '[ERROR] missing input group: %s\n' "$group_dir" >&2; exit 1; }
    mapfile -t sequence_dirs < <(
        find "$group_dir" -mindepth 1 -maxdepth 1 -type d -name '20261015_*' -print \
            | while IFS= read -r candidate; do
                if [[ "$(count_images "$candidate")" -gt 0 ]]; then printf '%s\n' "$candidate"; fi
              done | sort
    )
    [[ "${#sequence_dirs[@]}" -gt 0 ]] || { printf '[ERROR] no 20261015_* image sequence under: %s\n' "$group_dir" >&2; exit 1; }
    for input_dir in "${sequence_dirs[@]}"; do
        output_dir="${input_dir%/}_3sku_lays_yatudou_oreo_local_obb_v1"
        image_count="$(count_images "$input_dir")"
        printf '\n[PIPELINE] %s (%s images)\n[PIPELINE] output: %s\n' "$input_dir" "$image_count" "$output_dir"
        command=(
            env
            "OMP_NUM_THREADS=${THREADS}"
            "MKL_NUM_THREADS=${THREADS}"
            "OPENBLAS_NUM_THREADS=${THREADS}"
            "NUMEXPR_NUM_THREADS=${THREADS}"
            "${PYTHON_COMMAND[@]}"
            "$ANNOTATOR"
            --input-dir "$input_dir"
            --output-dir "$output_dir"
            --batch-size "$BATCH_SIZE"
            --recursive
            --force
            "${EXTRA_ARGS[@]}"
        )

        if (( DRY_RUN )); then
            printf '[DRY-RUN]'
            printf ' %q' "${command[@]}"
            printf '\n'
        else
            "${command[@]}"
        fi
    done
done

printf '\n[PIPELINE] all local shelf sequences completed.\n'

