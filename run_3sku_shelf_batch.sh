#!/usr/bin/env bash

# Run the validated LocateAnything-3B + SAM3 image annotator on all shelf
# sequences in the three requested dataset groups. Each sequence is processed
# separately because the source image stems repeat between timestamp folders.

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ANNOTATOR="${SCRIPT_DIR}/auto_annotate_3sku_locateanything3b_sam.py"
SKU_CONFIG="${SCRIPT_DIR}/configs/sku/retail_3sku_shelf0_local_locateanything3b_sam.yaml"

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

INPUT_GROUPS=(
    "/home/yhn/Downloads/6SKU/04_二层货架0度"
    "/home/yhn/Downloads/6SKU/05_二层货架其他视角"
    "/home/yhn/Downloads/6SKU/07_三层货架其他视角"
)

for required in "$ANNOTATOR" "$SKU_CONFIG"; do
    if [[ ! -f "$required" ]]; then
        printf '[ERROR] missing file: %s\n' "$required" >&2
        exit 1
    fi
done

# Prefer the already activated environment. This avoids a second conda lookup,
# which can resolve the same environment through a stale Anaconda installation
# even when the active shell is using Miniforge.
if [[ -n "${PIPELINE_PYTHON:-}" ]]; then
    if [[ ! -x "$PIPELINE_PYTHON" ]]; then
        printf '[ERROR] PIPELINE_PYTHON is not executable: %s\n' "$PIPELINE_PYTHON" >&2
        exit 1
    fi
    PYTHON_COMMAND=("$PIPELINE_PYTHON")
elif [[ -x "/home/yhn/miniforge3/envs/${CONDA_ENV}/bin/python" ]]; then
    PYTHON_COMMAND=("/home/yhn/miniforge3/envs/${CONDA_ENV}/bin/python")
elif [[ "${CONDA_DEFAULT_ENV:-}" == "$CONDA_ENV" \
        && -n "${CONDA_PREFIX:-}" \
        && -x "${CONDA_PREFIX}/bin/python" ]]; then
    PYTHON_COMMAND=("${CONDA_PREFIX}/bin/python")
else
    CONDA_COMMAND="${CONDA_EXE:-$(command -v conda || true)}"
    if [[ -z "$CONDA_COMMAND" ]]; then
        printf '[ERROR] conda was not found; activate %s or set PIPELINE_PYTHON.\n' "$CONDA_ENV" >&2
        exit 1
    fi
    PYTHON_COMMAND=("$CONDA_COMMAND" run --no-capture-output -n "$CONDA_ENV" python)
fi

printf '[PIPELINE] Python: %s\n' "${PYTHON_COMMAND[*]}"

count_images() {
    find "$1" -maxdepth 1 -type f \( \
        -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o \
        -iname '*.bmp' -o -iname '*.webp' \
    \) -print | wc -l
}

for group_dir in "${INPUT_GROUPS[@]}"; do
    if [[ ! -d "$group_dir" ]]; then
        printf '[ERROR] missing input group: %s\n' "$group_dir" >&2
        exit 1
    fi

    mapfile -t sequence_dirs < <(
        find "$group_dir" -mindepth 1 -maxdepth 1 -type d -print \
            | while IFS= read -r candidate; do
                if [[ "$(count_images "$candidate")" -gt 0 ]]; then
                    printf '%s\n' "$candidate"
                fi
            done \
            | sort
    )

    # Also support a group that contains images directly.
    if [[ "$(count_images "$group_dir")" -gt 0 ]]; then
        sequence_dirs=("$group_dir" "${sequence_dirs[@]-}")
    fi

    if [[ "${#sequence_dirs[@]}" -eq 0 ]]; then
        printf '[ERROR] no image sequence found under: %s\n' "$group_dir" >&2
        exit 1
    fi

    for input_dir in "${sequence_dirs[@]}"; do
        image_count="$(count_images "$input_dir")"
        output_dir="${input_dir%/}_3sku_obb"
        printf '\n[PIPELINE] %s (%s images)\n' "$input_dir" "$image_count"
        printf '[PIPELINE] output: %s\n' "$output_dir"

        command=(
            env
            "OMP_NUM_THREADS=${THREADS}"
            "MKL_NUM_THREADS=${THREADS}"
            "OPENBLAS_NUM_THREADS=${THREADS}"
            "NUMEXPR_NUM_THREADS=${THREADS}"
            "${PYTHON_COMMAND[@]}"
            "$ANNOTATOR"
            --input-dir "$input_dir"
            --sku-config "$SKU_CONFIG"
            --output-dir "$output_dir"
            --batch-size "$BATCH_SIZE"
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

printf '\n[PIPELINE] all requested shelf sequences completed.\n'
