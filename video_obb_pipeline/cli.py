"""Command-line orchestration. This contains only the original main() control flow."""

import argparse
import difflib
import gc
import json
import os
import re
import sys
import shutil
import tempfile
import time
from collections import defaultdict, deque
from contextlib import nullcontext

import cv2
import numpy as np
from PIL import Image

from .config import (
    DEFAULT_LOCATE_CHECKPOINT,
    DEFAULT_LOCATE_CONFIG,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PROJECT_ROOT,
    DEFAULT_SAM_CHECKPOINT,
    DEFAULT_XANY_SERVER_ROOT,
)
from .locate import load_locate_worker, run_locate_keyframes, save_locate_only_outputs
from .reference import apply_reference_labels, build_annotation_catalog, suppress_stable_tracks
from .sku_config import (
    build_catalog_from_sku_config,
    class_pose_enabled,
    load_sku_config,
)
from .render import render_and_save
from .runtime import (
    _cuda_cleanup,
    _cuda_mem_info_gb,
    _cuda_mem_line,
    _is_cuda_oom,
    _looks_like_local_path,
    recommend_sam_chunk_frames_for_gpu,
    release_locate_worker,
    resolve_locate_config,
    setup_project_imports,
)
from .sam3 import (
    recover_single_target_with_color_geometry,
    refine_masks_with_sam3_image,
    run_sam3,
    run_sam3_chunked,
    run_sam3_from_locate_boxes,
)
from .semantics import (
    apply_catalog_appearance_sanity,
    apply_v6_profile_semantic_sanity,
    apply_v6_visual_global_assignment,
    select_single_target_track,
)
from .visualization import configure_label_colors
from .tracking import (
    assign_track_labels,
    merge_duplicate_handoff_tracks,
    merge_static_track_fragments,
    reclassify_tracks_with_locate_crops,
    stitch_sam_tracks,
)

def main():
    parser = argparse.ArgumentParser(
        description=(
            "LocateAnything + SAM3 viewpoint-aware shelf annotation "
            "(robust semantics + occlusion-safe OBB + native batch + memory-safe long video)"
        )
    )

    parser.add_argument("video")
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--annotations", default=None)
    parser.add_argument(
        "--output-root",
        default=DEFAULT_OUTPUT_ROOT,
        help=(
            "Root directory for all experiments. Each run is placed in its own "
            "subdirectory. Default: /home/yhn/object_detection/dzl_data/video_OBB"
        ),
    )
    parser.add_argument(
        "--experiment-name",
        default=None,
        help=(
            "Experiment folder name under --output-root. If omitted, use "
            "<video_stem>_<YYYYMMDD_HHMMSS>. Reuse the same name to resume "
            "Locate/SAM3 checkpoints from an interrupted experiment."
        ),
    )
    parser.add_argument("--raw-masks-dir", default=None)
    parser.add_argument("--stable-masks-dir", default=None)
    parser.add_argument("--stable-masks-preview-dir", default=None)
    parser.add_argument("--refined-masks-preview-dir", default=None)
    parser.add_argument(
        "--disable-mask-previews",
        action="store_true",
        help="Do not write colored human-viewable previews for stable/refined uint16 masks.",
    )

    # Local module/model paths.
    parser.add_argument(
        "--project-root",
        default=DEFAULT_PROJECT_ROOT,
        help=(
            "Parent directory containing sam3Main/. "
            "This is only used by the SAM3 backend."
        ),
    )

    parser.add_argument(
        "--xany-server-root",
        "--eagle-embodied-dir",
        dest="xany_server_root",
        default=DEFAULT_XANY_SERVER_ROOT,
        help=(
            "X-AnyLabeling-Server root containing app/ and configs/. "
            "--eagle-embodied-dir is kept as a compatibility alias."
        ),
    )

    parser.add_argument(
        "--locate-config",
        default=DEFAULT_LOCATE_CONFIG,
        help="Path to configs/auto_labeling/locateanything.yaml.",
    )

    parser.add_argument(
        "--locate-checkpoint",
        default=DEFAULT_LOCATE_CHECKPOINT,
    )

    parser.add_argument(
        "--locate-device",
        default=None,
        help="Optional override, for example cuda or cpu.",
    )

    parser.add_argument(
        "--locate-dtype",
        default=None,
        help="Optional torch dtype override, for example bfloat16.",
    )


    parser.add_argument(
        "--disable-locate-native-batch",
        action="store_true",
        help=(
            "Disable NVIDIA LocateAnything batch_utils runtime and use the "
            "existing X-AnyLabeling serial backend instead."
        ),
    )
    parser.add_argument("--locate-attn", default="sdpa")
    parser.add_argument("--locate-vision-attn", default="sdpa")
    parser.add_argument("--locate-scheduler", default="pipeline")
    parser.add_argument("--locate-group-size", type=int, default=0)
    parser.add_argument("--locate-max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--locate-cache-json",
        default=None,
        help="Checkpoint file for resumable LocateAnything keyframe results.",
    )
    parser.add_argument(
        "--disable-locate-resume",
        action="store_true",
        help="Ignore an existing LocateAnything checkpoint and recompute keyframes.",
    )
    parser.add_argument(
        "--min-available-ram-gb",
        type=float,
        default=10.0,
        help="Stop safely when available system RAM falls below this value; <=0 disables.",
    )
    parser.add_argument(
        "--min-free-vram-gb",
        type=float,
        default=5.0,
        help=(
            "Pre-OOM CUDA guard. On a 32-GiB RTX 5090 the stable default keeps "
            "at least 5 GiB free while SAM3 propagates; <=0 disables."
        ),
    )
    parser.add_argument(
        "--sam-vram-check-every",
        type=int,
        default=8,
        help="Check free CUDA memory every N SAM3 frames; <=0 disables the periodic guard.",
    )

    parser.add_argument(
        "--sam-checkpoint",
        default=DEFAULT_SAM_CHECKPOINT,
    )

    # LocateAnything settings.
    parser.add_argument(
        "--det-every",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--det-batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.60,
    )

    parser.add_argument(
        "--label-iou",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--disable-semantic-verify",
        action="store_true",
        help=(
            "Disable the extra multi-category LocateAnything verification pass. "
            "The original per-class colleague logic still runs either way."
        ),
    )

    parser.add_argument(
        "--semantic-verify-iou",
        type=float,
        default=0.35,
        help="IoU needed to confirm a per-class detection with multi-category verification.",
    )

    parser.add_argument(
        "--disable-track-recheck",
        action="store_true",
        help=(
            "Disable the second closed-set LocateAnything pass on SAM track crops. "
            "Enabled by default for higher label accuracy."
        ),
    )
    parser.add_argument(
        "--track-recheck-frames",
        type=int,
        default=4,
        help="Maximum high-quality frames used to semantically recheck each stable track.",
    )
    parser.add_argument(
        "--track-recheck-padding",
        type=float,
        default=0.18,
        help="Padding around the SAM track bbox for closed-set crop reclassification.",
    )
    parser.add_argument(
        "--track-recheck-min-match",
        type=float,
        default=0.45,
        help="Minimum crop detection/track geometry score accepted as semantic evidence.",
    )
    parser.add_argument(
        "--track-recheck-prompt-ensemble",
        type=int,
        default=2,
        help=(
            "Number of deterministic closed-set prompt orders used per selected "
            "track crop. 2 (normal + reversed) is the recommended generic mode."
        ),
    )

    parser.add_argument(
        "--disable-static-fragment-merge",
        action="store_true",
        help="Disable static-scene post-stitch ID fragment merging for corrected v6.",
    )
    parser.add_argument(
        "--disable-duplicate-handoff-merge",
        action="store_true",
        help="Disable strict contained-fragment/duplicate track merging.",
    )
    parser.add_argument("--duplicate-min-overlap-frames", type=int, default=8)
    parser.add_argument("--duplicate-min-containment", type=float, default=0.80)
    parser.add_argument("--duplicate-min-overlap-fraction", type=float, default=0.55)
    parser.add_argument("--duplicate-max-area-ratio", type=float, default=0.25)

    parser.add_argument(
        "--disable-v6-profile-sanity",
        action="store_true",
        help=(
            "Disable generic seven-SKU appearance sanity checks that only "
            "re-rank labels already supported by Locate temporal evidence."
        ),
    )
    parser.add_argument(
        "--v6-profile-sanity-frames",
        type=int,
        default=15,
        help="Frames per track used by generic v6 semantic sanity checks.",
    )
    parser.add_argument(
        "--enable-v6-legacy-static-calibration",
        action="store_true",
        help=(
            "Opt in to the old video-specific v6 visual prototypes/inventory. "
            "OFF by default because it can overfit a different video."
        ),
    )
    parser.add_argument(
        "--disable-v6-visual-calibration",
        action="store_true",
        help="Disable built-in v6 appearance-prototype semantic stabilization.",
    )
    parser.add_argument(
        "--disable-v6-static-inventory",
        action="store_true",
        help=(
            "Disable the calibrated static v6 inventory prior. "
            "Use this for a different v6 scene with different instance counts."
        ),
    )
    parser.add_argument(
        "--v6-visual-max-frames",
        type=int,
        default=15,
        help="Maximum frames per stable track used by built-in v6 appearance calibration.",
    )

    parser.add_argument(
        "--locate-only",
        action="store_true",
        help=(
            "Run only LocateAnything HBB detection, save keyframe previews/JSON, "
            "and skip SAM3."
        ),
    )

    parser.add_argument(
        "--locate-only-dir",
        default=None,
        help="Output directory for --locate-only preview JPGs.",
    )

    # Viewpoint-triggered semantic redetection.
    parser.add_argument(
        "--disable-viewpoint-trigger",
        action="store_true",
    )

    parser.add_argument(
        "--view-translation-px",
        type=float,
        default=12.0,
    )

    parser.add_argument(
        "--view-rotation-deg",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--view-scale-change",
        type=float,
        default=0.05,
    )

    # SAM3.
    parser.add_argument(
        "--sam-text",
        default="product",
    )

    parser.add_argument(
        "--sam-threshold",
        type=float,
        default=0.50,
    )


    parser.add_argument(
        "--sam-max-objects",
        type=int,
        default=64,
    )


    parser.add_argument(
        "--sam-use-fa3",
        action="store_true",
    )

    parser.add_argument(
        "--sam-compile",
        action="store_true",
    )


    parser.add_argument(
        "--sam-chunk-frames",
        type=int,
        default=0,
        help=(
            "Maximum frames per SAM3 session. 0=auto from GPU VRAM; a 31-32 GiB "
            "RTX 5090 selects 160 frames. This bounds VRAM independently of total video length."
        ),
    )
    parser.add_argument(
        "--sam-chunk-min-total",
        type=int,
        default=0,
        help=(
            "Minimum total frames before chunking. 0=automatically chunk whenever "
            "the video is longer than the selected per-session chunk size."
        ),
    )
    parser.add_argument(
        "--sam-chunk-overlap",
        type=int,
        default=-1,
        help="Warm-up overlap in frames; -1 means approximately 1 second of video.",
    )
    parser.add_argument(
        "--sam-chunk-min-frames",
        type=int,
        default=64,
        help=(
            "Smallest adaptive SAM3 chunk size after a CUDA OOM. The runner "
            "automatically halves the chunk and retries until this limit."
        ),
    )
    parser.add_argument(
        "--sam-chunk-state-dir",
        default=None,
        help="Directory for resumable SAM3 chunk metadata.",
    )
    parser.add_argument(
        "--disable-sam-resume",
        action="store_true",
        help="Ignore completed SAM3 chunk checkpoints and recompute them.",
    )
    parser.add_argument(
        "--keep-sam-temp-chunks",
        action="store_true",
        help="Keep temporary encoded chunk videos for debugging.",
    )

    parser.add_argument(
        "--disable-mask-refine",
        action="store_true",
        help="Disable per-frame high-resolution SAM3 crop refinement.",
    )
    parser.add_argument(
        "--refined-masks-dir",
        default=None,
    )
    parser.add_argument(
        "--refine-crop-padding",
        type=float,
        default=0.20,
    )
    parser.add_argument(
        "--refine-resolution",
        type=int,
        default=1008,
    )
    parser.add_argument(
        "--refine-confidence",
        type=float,
        default=0.20,
    )
    parser.add_argument(
        "--refine-min-iou",
        type=float,
        default=0.45,
    )
    parser.add_argument(
        "--refine-min-area-ratio",
        type=float,
        default=0.55,
    )
    parser.add_argument(
        "--refine-min-long-extent-ratio",
        type=float,
        default=0.72,
        help=(
            "Reject a refined mask that keeps too little of the coarse "
            "mask's long axis; prevents half-bottle refinement under gripper occlusion."
        ),
    )
    parser.add_argument(
        "--refine-no-text",
        action="store_true",
        help="Refine with geometric prompt only.",
    )
    parser.add_argument(
        "--refine-cuda-cleanup-every",
        type=int,
        default=50,
        help="Return unused CUDA cache every N refinement frames; does not change masks.",
    )

    parser.add_argument(
        "--disable-temporal-obb-repair",
        action="store_true",
        help="Disable history-based repair of temporarily truncated bottle OBBs.",
    )
    parser.add_argument("--obb-repair-window", type=int, default=25)
    parser.add_argument("--obb-repair-area-ratio", type=float, default=0.58)
    parser.add_argument("--obb-repair-long-ratio", type=float, default=0.68)
    parser.add_argument("--obb-repair-max-gap", type=int, default=75)

    # Stable track stitching.
    parser.add_argument(
        "--stitch-iou",
        type=float,
        default=0.15,
    )

    parser.add_argument(
        "--stitch-center-ratio",
        type=float,
        default=0.06,
    )

    parser.add_argument(
        "--stitch-area-ratio",
        type=float,
        default=0.55,
    )

    parser.add_argument(
        "--stitch-max-gap",
        type=int,
        default=2,
    )

    # Optional trusted single-frame annotation used to calibrate labels.
    parser.add_argument(
        "--reference-annotation",
        default=None,
        help=(
            "Trusted X-AnyLabeling/LabelMe OBB JSON for one frame. "
            "When provided, its exact labels become the class vocabulary and "
            "its geometry calibrates stable-track labels on that frame."
        ),
    )
    parser.add_argument(
        "--reference-frame",
        type=int,
        default=None,
        help=(
            "0-based frame index of --reference-annotation. If omitted, infer "
            "from a file name such as frame_000011_obb.json."
        ),
    )
    parser.add_argument(
        "--reference-match-iou",
        type=float,
        default=0.20,
        help="Minimum bbox IoU for reference label calibration.",
    )
    parser.add_argument(
        "--reference-match-coverage",
        type=float,
        default=0.55,
        help=(
            "Minimum one-way bbox coverage for reference label calibration; "
            "helps match slightly imperfect SAM3 geometry."
        ),
    )
    parser.add_argument(
        "--keep-unmatched-reference-tracks",
        action="store_true",
        help=(
            "Debug option: keep SAM tracks visible on the trusted frame even "
            "when no trusted OBB is assigned. By default they are suppressed "
            "as duplicates/false positives."
        ),
    )

    # Annotation specification / X-AnyLabeling export.
    parser.add_argument(
        "--dataset-profile",
        choices=[
            "all",
            "v1",
            "v2",
            "v3",
            "v4",
            "v5",
            "v6_legacy",
            "v6",
            "v6_corrected",
        ],
        default="v6",
        help=(
            "Apply the class/keypoint subset defined in the supplied "
            "annotation document."
        ),
    )

    parser.add_argument(
        "--sku-config",
        default=None,
        help=(
            "External YAML SKU catalog. When provided, it overrides "
            "--dataset-profile for class vocabulary/prompts/keypoints and may "
            "define optional config-driven appearance sanity rules."
        ),
    )
    parser.add_argument(
        "--disable-appearance-sanity",
        action="store_true",
        help="Disable appearance_sanity rules from --sku-config.",
    )
    parser.add_argument(
        "--appearance-sanity-frames",
        type=int,
        default=None,
        help=(
            "Override appearance_sanity.max_frames_per_track from the SKU YAML. "
            "If omitted, use the value in the config."
        ),
    )

    parser.add_argument(
        "--xanylabeling-dir",
        default=None,
        help=(
            "Output directory containing per-frame JPG + X-AnyLabeling JSON."
        ),
    )
    parser.add_argument(
        "--obb-dataset-dir",
        default=None,
        help=(
            "Output directory containing one raw JPG + one OBB-only JSON per frame."
        ),
    )
    parser.add_argument(
        "--obb-preview-dir",
        default=None,
        help=(
            "Output directory containing OBB visualization JPGs with class-consistent colors."
        ),
    )
    parser.add_argument(
        "--disable-obb-dataset-export",
        action="store_true",
        help="Disable per-frame OBB JPG/JSON dataset export.",
    )

    parser.add_argument(
        "--pose-dataset-dir",
        default=None,
        help=(
            "Output directory containing per-frame raw JPG + mixed OBB/Pose "
            "X-AnyLabeling JSON. Every configured SKU keeps its OBB; only "
            "pose-enabled SKU classes receive four corner points."
        ),
    )
    parser.add_argument(
        "--pose-preview-dir",
        default=None,
        help=(
            "Output directory containing Pose review JPGs. Pose-enabled SKU "
            "classes show top-left/bottom-left/top-right/bottom-right points."
        ),
    )
    parser.add_argument(
        "--disable-pose-dataset-export",
        action="store_true",
        help=(
            "Disable Pose dataset export globally. Per-SKU control remains in "
            "the SKU YAML via pose_enabled: true/false."
        ),
    )

    parser.add_argument(
        "--enable-xanylabeling-export",
        action="store_true",
        help=(
            "Also export the legacy per-frame X-AnyLabeling dataset. Disabled "
            "by default because obb_dataset already contains X-AnyLabeling-compatible "
            "OBB JSON plus the same raw images."
        ),
    )
    parser.add_argument(
        "--disable-xanylabeling-export",
        action="store_true",
        help=argparse.SUPPRESS,
    )

    parser.add_argument(
        "--point-radius",
        type=int,
        default=4,
        help="Point radius in the preview video.",
    )

    parser.add_argument(
        "--show-point-names",
        action="store_true",
        help="Show top-left/bottom-left/top-right/bottom-right point names.",
    )

    parser.add_argument(
        "--show-mask-overlay",
        action="store_true",
        help=(
            "Debug only: also display the SAM mask overlay in the preview "
            "video. Mask is not exported as an annotation shape."
        ),
    )

    args = parser.parse_args()

    if not os.path.isfile(args.video):
        raise FileNotFoundError(args.video)

    if args.det_every < 1:
        raise ValueError(
            "--det-every must be >= 1"
        )

    if args.det_batch_size < 1:
        raise ValueError("--det-batch-size must be >= 1")

    # Fail early on local LocateAnything paths instead of reaching a cryptic
    # import/model-loading error later.
    xany_root = os.path.abspath(os.path.expanduser(args.xany_server_root))
    locate_backend = os.path.join(
        xany_root, "app", "models", "locateanything.py"
    )
    if not os.path.isfile(locate_backend):
        raise FileNotFoundError(
            "X-AnyLabeling LocateAnything backend not found: " + locate_backend
        )

    args.locate_config = resolve_locate_config(
        xany_root, args.locate_config
    )
    args.xany_server_root = xany_root

    if _looks_like_local_path(args.locate_checkpoint):
        args.locate_checkpoint = os.path.abspath(
            os.path.expanduser(args.locate_checkpoint)
        )
        if not os.path.exists(args.locate_checkpoint):
            raise FileNotFoundError(
                "LocateAnything checkpoint not found: "
                + args.locate_checkpoint
            )

    if not args.locate_only:
        setup_project_imports(args.project_root)

    # ------------------------------------------------------------------
    # Experiment-scoped output layout
    # ------------------------------------------------------------------
    output_root = os.path.abspath(os.path.expanduser(args.output_root))
    os.makedirs(output_root, exist_ok=True)

    video_stem = os.path.splitext(os.path.basename(args.video))[0]
    if args.experiment_name:
        # Keep the experiment strictly below output_root while preserving
        # readable names (including Chinese characters).
        experiment_name = str(args.experiment_name).strip()
        experiment_name = re.sub(r"[\\/]+", "_", experiment_name)
        while ".." in experiment_name:
            experiment_name = experiment_name.replace("..", "_")
        if not experiment_name:
            raise ValueError("--experiment-name cannot be empty")
    else:
        experiment_name = f"{video_stem}_{time.strftime('%Y%m%d_%H%M%S')}"

    experiment_dir = os.path.join(output_root, experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)

    # Clean layout: one copy of the training images/OBB JSON, separate review
    # images, machine-readable masks + colored previews, and all caches grouped.
    result_video_dir = os.path.join(experiment_dir, "result_video")
    annotations_dir = os.path.join(experiment_dir, "annotations")
    masks_root = os.path.join(experiment_dir, "masks")
    cache_root = os.path.join(experiment_dir, "cache")
    for _d in (result_video_dir, annotations_dir, masks_root, cache_root):
        os.makedirs(_d, exist_ok=True)

    output_video = (
        args.output
        or os.path.join(result_video_dir, f"{video_stem}_annotation_spec_shape_kp.mp4")
    )
    json_path = (
        args.annotations
        or os.path.join(annotations_dir, f"{video_stem}_annotation_spec_shape_kp.json")
    )
    # Respect custom paths while ensuring their parent directories exist.
    for _path in (output_video, json_path):
        _parent = os.path.dirname(os.path.abspath(_path))
        if _parent:
            os.makedirs(_parent, exist_ok=True)

    raw_masks_dir = (
        args.raw_masks_dir
        or os.path.join(masks_root, "raw")
    )
    stable_masks_dir = (
        args.stable_masks_dir
        or os.path.join(masks_root, "stable")
    )
    refined_masks_dir = (
        args.refined_masks_dir
        or os.path.join(masks_root, "refined")
    )

    stable_masks_preview_dir = None if args.disable_mask_previews else (
        args.stable_masks_preview_dir
        or os.path.join(masks_root, "stable_preview")
    )
    refined_masks_preview_dir = None if args.disable_mask_previews else (
        args.refined_masks_preview_dir
        or os.path.join(masks_root, "refined_preview")
    )

    # OBB dataset is the canonical per-frame dataset.  Its JSON is already
    # X-AnyLabeling/LabelMe compatible, so the old duplicate xanylabeling tree
    # is opt-in only.
    export_xanylabeling = bool(
        args.enable_xanylabeling_export and not args.disable_xanylabeling_export
    )
    xanylabeling_dir = (
        args.xanylabeling_dir
        or os.path.join(experiment_dir, "xanylabeling")
    )
    obb_dataset_dir = (
        args.obb_dataset_dir
        or os.path.join(experiment_dir, "obb_dataset")
    )
    obb_preview_dir = (
        args.obb_preview_dir
        or os.path.join(experiment_dir, "obb_preview")
    )
    pose_dataset_dir = (
        args.pose_dataset_dir
        or os.path.join(experiment_dir, "pose_dataset")
    )
    pose_preview_dir = (
        args.pose_preview_dir
        or os.path.join(experiment_dir, "pose_preview")
    )

    locate_only_dir = (
        args.locate_only_dir
        or os.path.join(experiment_dir, "locate_only")
    )
    locate_only_json = os.path.join(experiment_dir, "locate_only.json")

    locate_cache_json = (
        args.locate_cache_json
        or os.path.join(cache_root, "locate_cache.json")
    )
    sam_chunk_state_dir = (
        args.sam_chunk_state_dir
        or os.path.join(cache_root, "sam3_chunk_state")
    )

    # ------------------------------------------------------------------
    # Resolve the semantic catalog before model loading.  External YAML is
    # authoritative when --sku-config is supplied; otherwise the validated
    # legacy --dataset-profile behavior remains unchanged.
    # ------------------------------------------------------------------
    reference_spec = None
    sku_profile = None
    appearance_config = None
    scene_calibration = None
    pipeline_behavior = {
        "skip_crop_recheck": False,
        "static_fragment_merge": False,
        "duplicate_handoff_merge": True,
    }
    sku_config_snapshot = None

    if args.sku_config:
        sku_profile = load_sku_config(args.sku_config)
        class_config = build_catalog_from_sku_config(sku_profile)
        effective_profile = sku_profile["name"]
        appearance_config = sku_profile.get("appearance_sanity") or {}
        scene_calibration = sku_profile.get("scene_calibration") or {}
        pipeline_behavior.update(sku_profile.get("pipeline") or {})

        sku_config_snapshot = os.path.join(experiment_dir, "sku_config_snapshot.yaml")
        if os.path.abspath(sku_profile["source_path"]) != os.path.abspath(sku_config_snapshot):
            shutil.copy2(sku_profile["source_path"], sku_config_snapshot)
        print(f"[SKU-CONFIG] source      = {sku_profile['source_path']}")
        print(f"[SKU-CONFIG] sha256      = {sku_profile['source_sha256']}")
        print(f"[SKU-CONFIG] snapshot    = {sku_config_snapshot}")
    else:
        effective_profile = args.dataset_profile
        class_config = build_annotation_catalog(args.dataset_profile)

    configure_label_colors(class_config)

    # SKU profiles may narrow SAM3 from the generic ``product`` prompt to the
    # exact object being collected.  This is important for sparse/small-target
    # clips where the generic text prompt can return no video track at all.
    active_sam_text = str(pipeline_behavior.get("sam_text", args.sam_text) or args.sam_text)
    active_sam_threshold = float(
        pipeline_behavior.get("sam_threshold", args.sam_threshold)
    )
    if sku_profile is not None:
        print(f"[SAM3-PROFILE] text={active_sam_text!r} threshold={active_sam_threshold:.3f}")

    pose_classes = [
        cfg["label"]
        for cfg in class_config
        if class_pose_enabled(cfg)
    ]
    export_pose_dataset = bool(
        pose_classes and not args.disable_pose_dataset_export
    )
    if pose_classes:
        print(
            "[POSE] enabled SKU classes = " + ", ".join(pose_classes)
        )
    else:
        print(
            "[POSE] no pose-enabled SKU classes; pose dataset export is skipped"
        )

    if args.reference_annotation:
        print(
            "[INFO] --reference-annotation is ignored in generic mode; "
            "the active class vocabulary comes from --sku-config or "
            "--dataset-profile."
        )

    # Persist the run configuration before model loading so an interrupted run
    # still has a reproducible record.  External SKU files are copied into the
    # experiment directory and identified by SHA-256.
    manifest_path = os.path.join(experiment_dir, "experiment_manifest.json")
    manifest = {
        "experiment_name": experiment_name,
        "experiment_dir": experiment_dir,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "video": os.path.abspath(args.video),
        "video_stem": video_stem,
        "output_root": output_root,
        "dataset_profile": args.dataset_profile,
        "effective_profile": effective_profile,
        "sku_config": (
            {
                "source_path": sku_profile["source_path"],
                "source_sha256": sku_profile["source_sha256"],
                "snapshot": sku_config_snapshot,
                "schema_version": sku_profile["schema_version"],
            }
            if sku_profile is not None
            else None
        ),
        "classes": class_config,
        "scene_calibration": scene_calibration if sku_profile is not None else None,
        "xanylabeling_export": export_xanylabeling,
        "pose_dataset_export": export_pose_dataset,
        "pose_enabled_classes": pose_classes,
        "pose_keypoint_order": [
            "top-left",
            "bottom-left",
            "top-right",
            "bottom-right",
        ],
        "pose_keypoint_source": "true_extent_external_contour_temporal_snap",
        "semantic_recheck": {
            "mode": "mask_isolated_multiframe_closed_set",
            "prompt_ensemble": max(1, int(args.track_recheck_prompt_ensemble)),
            "max_frames": max(1, int(args.track_recheck_frames)),
        },
        "mask_previews": not args.disable_mask_previews,
        "sam_profile": {
            "text": active_sam_text,
            "threshold": float(active_sam_threshold),
            "single_target_recovery": pipeline_behavior.get(
                "single_target_sam_recovery"
            ),
            "single_target_color_recovery": pipeline_behavior.get(
                "single_target_color_recovery"
            ),
            "locate_tiling": pipeline_behavior.get("locate_tiling"),
            "locate_driven_sam": pipeline_behavior.get("locate_driven_sam"),
        },
        "argv": sys.argv,
        "args": vars(args),
        "paths": {
            "output_video": output_video,
            "annotations": json_path,
            "raw_masks_dir": raw_masks_dir,
            "stable_masks_dir": stable_masks_dir,
            "stable_masks_preview_dir": stable_masks_preview_dir,
            "refined_masks_dir": refined_masks_dir,
            "refined_masks_preview_dir": refined_masks_preview_dir,
            "xanylabeling_dir": xanylabeling_dir if export_xanylabeling else None,
            "obb_dataset_dir": obb_dataset_dir,
            "obb_preview_dir": obb_preview_dir,
            "pose_dataset_dir": pose_dataset_dir if export_pose_dataset else None,
            "pose_preview_dir": pose_preview_dir if export_pose_dataset else None,
            "locate_only_dir": locate_only_dir,
            "locate_only_json": locate_only_json,
            "locate_cache_json": locate_cache_json,
            "sam_chunk_state_dir": sam_chunk_state_dir,
        },
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[INFO] output_root       = {output_root}")
    print(f"[INFO] experiment_name   = {experiment_name}")
    print(f"[INFO] experiment_dir    = {experiment_dir}")
    print(f"[INFO] run manifest      = {manifest_path}")

    print(
        f"[INFO] annotation profile = {effective_profile}, "
        f"classes={len(class_config)}, "
        f"keypoint_classes="
        f"{sum(1 for x in class_config if x.get('has_keypoints'))}, "
        f"pose_classes={len(pose_classes)}"
    )

    cap = cv2.VideoCapture(args.video)

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {args.video}"
        )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    fps = float(
        cap.get(cv2.CAP_PROP_FPS)
    )

    total = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    cap.release()

    if fps <= 0:
        fps = 30.0

    print(
        f"[INFO] {width}x{height} @ "
        f"{fps:.2f} FPS, frames={total}"
    )

    print(f"[INFO] project_root      = {args.project_root}")
    print(f"[INFO] xany_server_root  = {args.xany_server_root}")
    print(f"[INFO] locate_config     = {args.locate_config}")
    print(f"[INFO] Locate checkpoint = {args.locate_checkpoint}")
    print(
        f"[INFO] Locate native batch = {not args.disable_locate_native_batch}, "
        f"det_batch_size={args.det_batch_size}"
    )
    print(f"[INFO] Locate cache      = {locate_cache_json}")
    if not args.locate_only:
        print(f"[INFO] SAM checkpoint    = {args.sam_checkpoint}")
        _gpu_free, _gpu_total = _cuda_mem_info_gb()
        print(
            f"[INFO] CUDA stable guard  = min_free={args.min_free_vram_gb:.1f} GiB, "
            f"GPU_total={_gpu_total if _gpu_total is not None else 'unknown'} GiB"
        )
        if args.sam_compile:
            print("[WARN] --sam-compile may increase compile/cache VRAM; disabled is safer on 32-GiB cards.")
        if args.sam_use_fa3:
            print("[WARN] --sam-use-fa3 is user-enabled; stable profile does not require it.")

    # ------------------------------------------------------------------
    # 1. LocateAnything semantic detection FIRST
    # ------------------------------------------------------------------
    # LocateAnything runs first to provide semantic labels on sampled keyframes.
    # SAM3 then performs full-video segmentation/tracking; labels are transferred
    # to stable SAM tracks by IoU matching and temporal voting.
    LocateAnythingWorker = load_locate_worker(
        xany_server_root=args.xany_server_root,
        locate_config=args.locate_config,
    )

    print("[LOCATE] Loading model ...")

    worker = LocateAnythingWorker(
        args.locate_checkpoint,
        device=args.locate_device,
        dtype=args.locate_dtype,
        use_batch_runtime=not args.disable_locate_native_batch,
        attn=args.locate_attn,
        vision_attn=args.locate_vision_attn,
        scheduler=args.locate_scheduler,
        group_size=args.locate_group_size,
        max_new_tokens=args.locate_max_new_tokens,
        temperature=0.0,
    )

    locate_frames = run_locate_keyframes(
        video=args.video,
        worker=worker,
        class_config=class_config,
        det_every=args.det_every,
        batch_size=args.det_batch_size,
        nms_iou=args.nms_iou,
        semantic_verify=not args.disable_semantic_verify,
        semantic_verify_iou=args.semantic_verify_iou,
        viewpoint_trigger=not args.disable_viewpoint_trigger,
        view_translation_px=args.view_translation_px,
        view_rotation_deg=args.view_rotation_deg,
        view_scale_change=args.view_scale_change,
        cache_path=locate_cache_json,
        resume=not args.disable_locate_resume,
        min_available_ram_gb=args.min_available_ram_gb,
        tile_config=pipeline_behavior.get("locate_tiling"),
    )

    detected_keyframes = sum(1 for dets in locate_frames.values() if dets)
    print(
        f"[LOCATE] keyframes={len(locate_frames)} "
        f"with_target={detected_keyframes}"
    )

    if bool(pipeline_behavior.get("save_locate_debug", False)):
        locate_debug_dir = os.path.join(experiment_dir, "locate_debug")
        locate_debug_json = os.path.join(experiment_dir, "locate_debug.json")
        save_locate_only_outputs(
            video=args.video,
            locate_frames=locate_frames,
            class_config=class_config,
            output_dir=locate_debug_dir,
            json_path=locate_debug_json,
        )
        print(f"[LOCATE] debug previews = {locate_debug_dir}")

    if args.locate_only:
        save_locate_only_outputs(
            video=args.video,
            locate_frames=locate_frames,
            class_config=class_config,
            output_dir=locate_only_dir,
            json_path=locate_only_json,
        )
        release_locate_worker(worker)
        print("[DONE] LocateAnything-only run completed.")
        return

    # ------------------------------------------------------------------
    # 2. Release LocateAnything GPU memory before loading SAM3
    # ------------------------------------------------------------------
    release_locate_worker(worker)
    del worker

    # ------------------------------------------------------------------
    # 3. SAM3 full-video segmentation + tracking
    # ------------------------------------------------------------------
    # Stable long-video policy: bound each SAM3 session independently of total
    # video length.  On the observed 31.35-GiB RTX 5090, auto selects 160
    # frames, far below the ~423-frame point where the full-session run reached
    # ~30 GiB.  Native Locate batching is already released before this stage.
    locate_driven_cfg = pipeline_behavior.get("locate_driven_sam") or {}
    use_locate_driven_sam = bool(
        sku_profile is not None
        and len(class_config) == 1
        and isinstance(locate_driven_cfg, dict)
        and locate_driven_cfg.get("enabled", False)
    )

    if use_locate_driven_sam:
        # Single-SKU acquisition mode: LocateAnything owns discovery/identity.
        # SAM3 receives only a geometric bbox prompt and never decides which
        # object is soda_green.
        shutil.rmtree(raw_masks_dir, ignore_errors=True)
        os.makedirs(raw_masks_dir, exist_ok=True)
        locate_driven_preview_dir = os.path.join(
            masks_root, "locate_driven_preview"
        )
        print(
            "[LOCATE->SAM3] enabled: LocateAnything bbox anchors -> "
            "SAM3 image box prompts -> mask -> OBB"
        )
        sam_frames, _, locate_driven_debug = run_sam3_from_locate_boxes(
            project_root=args.project_root,
            video=args.video,
            checkpoint=args.sam_checkpoint,
            locate_frames=locate_frames,
            masks_dir=raw_masks_dir,
            width=width,
            height=height,
            total_frames=total,
            class_prompt=class_config[0].get("prompt"),
            crop_padding=float(locate_driven_cfg.get("crop_padding", 0.18)),
            confidence_threshold=float(
                locate_driven_cfg.get("confidence_threshold", 0.20)
            ),
            resolution=int(locate_driven_cfg.get("resolution", 1008)),
            max_anchor_gap=int(locate_driven_cfg.get("max_anchor_gap", 25)),
            max_edge_gap=int(locate_driven_cfg.get("max_edge_gap", 20)),
            smooth_window=int(locate_driven_cfg.get("smooth_window", 3)),
            min_box_coverage=float(
                locate_driven_cfg.get("min_box_coverage", 0.20)
            ),
            use_text_prompt=bool(
                locate_driven_cfg.get("use_text_prompt", False)
            ),
            fallback_to_box_mask=bool(
                locate_driven_cfg.get("fallback_to_box_mask", True)
            ),
            preview_dir=locate_driven_preview_dir,
            compile_model=args.sam_compile,
            min_free_vram_gb=args.min_free_vram_gb,
        )
        print(
            f"[LOCATE->SAM3] debug={locate_driven_debug} "
            f"preview={locate_driven_preview_dir}"
        )
    else:
        requested_chunk_frames = int(args.sam_chunk_frames)
        if requested_chunk_frames <= 0:
            chunk_frames = int(recommend_sam_chunk_frames_for_gpu())
            _free_gb, _total_gb = _cuda_mem_info_gb()
            print(
                f"[SAM3-CHUNK] auto profile: GPU_total={_total_gb if _total_gb is not None else 'unknown'} "
                f"GiB -> chunk={chunk_frames}"
            )
        else:
            chunk_frames = max(1, requested_chunk_frames)

        auto_overlap = (
            max(1, int(round(fps * 1.0)))
            if int(args.sam_chunk_overlap) < 0
            else max(0, int(args.sam_chunk_overlap))
        )
        chunk_min_total = (
            chunk_frames + 1
            if int(args.sam_chunk_min_total) <= 0
            else int(args.sam_chunk_min_total)
        )
        use_chunked_sam = total >= chunk_min_total and total > chunk_frames

        if use_chunked_sam:
            min_chunk_frames = max(32, int(args.sam_chunk_min_frames))
            while True:
                overlap_now = int(auto_overlap)
                if overlap_now >= chunk_frames:
                    overlap_now = max(0, chunk_frames // 4)
                # Keep enough fresh frames in every chunk even after adaptive shrink.
                overlap_now = min(overlap_now, max(0, chunk_frames // 3))
                print(
                    f"[SAM3-CHUNK] enabled: chunk={chunk_frames} "
                    f"overlap={overlap_now} total={total}"
                )
                _cuda_cleanup()
                _cuda_mem_line("BEFORE-SAM3")
                try:
                    sam_frames, _ = run_sam3_chunked(
                        project_root=args.project_root,
                        video=args.video,
                        sam_text=active_sam_text,
                        checkpoint=args.sam_checkpoint,
                        threshold=active_sam_threshold,
                        max_objects=args.sam_max_objects,
                        use_fa3=args.sam_use_fa3,
                        compile_model=args.sam_compile,
                        masks_dir=raw_masks_dir,
                        width=width,
                        height=height,
                        total_frames=total,
                        fps=fps,
                        chunk_frames=chunk_frames,
                        overlap_frames=overlap_now,
                        state_dir=sam_chunk_state_dir,
                        resume=not args.disable_sam_resume,
                        min_available_ram_gb=args.min_available_ram_gb,
                        min_free_vram_gb=args.min_free_vram_gb,
                        vram_check_every=args.sam_vram_check_every,
                        keep_temp_chunks=args.keep_sam_temp_chunks,
                    )
                    break
                except Exception as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    _cuda_cleanup()
                    next_chunk = max(min_chunk_frames, chunk_frames // 2)
                    if next_chunk >= chunk_frames:
                        print(
                            f"[SAM3-CHUNK] CUDA OOM at chunk={chunk_frames}; "
                            f"cannot shrink below {min_chunk_frames}."
                        )
                        raise
                    print(
                        f"[SAM3-CHUNK] CUDA OOM at chunk={chunk_frames}; "
                        f"retrying whole SAM3 stage with chunk={next_chunk}."
                    )
                    chunk_frames = next_chunk
        else:
            print("[SAM3-CHUNK] video fits inside one safe session; using full-video SAM3 path.")
            _cuda_cleanup()
            _cuda_mem_line("BEFORE-SAM3")
            sam_frames, _ = run_sam3(
                project_root=args.project_root,
                video=args.video,
                sam_text=active_sam_text,
                checkpoint=args.sam_checkpoint,
                threshold=active_sam_threshold,
                max_objects=args.sam_max_objects,
                use_fa3=args.sam_use_fa3,
                compile_model=args.sam_compile,
                masks_dir=raw_masks_dir,
                width=width,
                height=height,
                total_frames=total,
            )

    # ------------------------------------------------------------------
    # 4. Stitch segment-local SAM IDs into stable IDs
    # ------------------------------------------------------------------
    raw_to_stable = stitch_sam_tracks(
        sam_frames=sam_frames,
        width=width,
        height=height,
        stitch_iou=args.stitch_iou,
        stitch_center_ratio=args.stitch_center_ratio,
        stitch_area_ratio=args.stitch_area_ratio,
        stitch_max_gap=args.stitch_max_gap,
    )

    print(
        f"[STITCH] raw IDs={len(raw_to_stable)}, "
        f"stable IDs={len(set(raw_to_stable.values()))}"
    )

    builtin_corrected_v6 = (
        sku_profile is None and effective_profile in {"v6", "v6_corrected"}
    )
    use_static_fragment_merge = bool(
        builtin_corrected_v6 or pipeline_behavior.get("static_fragment_merge", False)
    )

    if use_static_fragment_merge and not args.disable_static_fragment_merge:
        static_merges = merge_static_track_fragments(
            sam_frames=sam_frames,
            raw_to_stable=raw_to_stable,
        )
        stable_after = sorted(
            {
                int(obj["track_id"])
                for frame in sam_frames
                for obj in frame
                if obj.get("track_id") is not None
            }
        )
        print(
            f"[STATIC-MERGE] merges={len(static_merges)} "
            f"stable IDs={len(stable_after)}"
        )
        for item in static_merges:
            print(
                f"  T{item['from_track']:03d} -> T{item['to_track']:03d} "
                f"boundary={item['frame_boundary'][0]}->{item['frame_boundary'][1]} "
                f"pred_iou={item['pred_iou']:.3f}"
            )

    use_duplicate_handoff_merge = bool(
        pipeline_behavior.get("duplicate_handoff_merge", True)
        if sku_profile is not None
        else True
    )
    if use_duplicate_handoff_merge and not args.disable_duplicate_handoff_merge:
        duplicate_merges = merge_duplicate_handoff_tracks(
            sam_frames=sam_frames,
            raw_to_stable=raw_to_stable,
            min_overlap_frames=max(2, int(args.duplicate_min_overlap_frames)),
            min_containment=float(args.duplicate_min_containment),
            min_overlap_fraction=float(args.duplicate_min_overlap_fraction),
            max_area_ratio=float(args.duplicate_max_area_ratio),
        )
        stable_after_dup = sorted(
            {
                int(obj["track_id"])
                for frame in sam_frames
                for obj in frame
                if obj.get("track_id") is not None
            }
        )
        print(
            f"[DUP-MERGE] merges={len(duplicate_merges)} "
            f"stable IDs={len(stable_after_dup)}"
        )
        for item in duplicate_merges:
            print(
                f"  T{item['fragment_track']:03d} -> T{item['canonical_track']:03d} "
                f"contained={item['contained_frames']}/{item['common_frames']} "
                f"frac={item['overlap_fraction']:.2f} "
                f"area_ratio={item['median_area_ratio']:.3f}"
            )

    # ------------------------------------------------------------------
    # 5. Temporal voting: one semantic class per stable SAM track
    # ------------------------------------------------------------------
    track_labels, match_records = assign_track_labels(
        locate_frames=locate_frames,
        sam_frames=sam_frames,
        class_config=class_config,
        label_iou=args.label_iou,
    )

    # ------------------------------------------------------------------
    # 5b. Generic closed-set semantic recheck on stable-track crops.
    # v1.4 isolates the SAM instance before reclassification and ensembles
    # prompt order, so neighboring products / hands / grippers cannot dominate.
    # ------------------------------------------------------------------
    # v1.4 mask-isolated crop recheck is generic and no longer has the old
    # background/Sprite bias, so corrected-v6 uses it too.  Only an explicit
    # per-profile opt-out disables the stage.
    skip_crop_recheck = bool(
        sku_profile is not None
        and pipeline_behavior.get("skip_crop_recheck", False)
    )
    use_locate_crop_recheck = (
        not args.disable_track_recheck
        and not skip_crop_recheck
    )
    if use_locate_crop_recheck:
        print("[TRACK-RECHECK] Reloading LocateAnything for crop semantics ...")
        recheck_worker = LocateAnythingWorker(
            args.locate_checkpoint,
            device=args.locate_device,
            dtype=args.locate_dtype,
            use_batch_runtime=not args.disable_locate_native_batch,
            attn=args.locate_attn,
            vision_attn=args.locate_vision_attn,
            scheduler=args.locate_scheduler,
            group_size=args.locate_group_size,
            max_new_tokens=args.locate_max_new_tokens,
            temperature=0.0,
        )
        try:
            track_labels, recheck_records = reclassify_tracks_with_locate_crops(
                video=args.video,
                worker=recheck_worker,
                sam_frames=sam_frames,
                track_labels=track_labels,
                class_config=class_config,
                max_frames=max(1, int(args.track_recheck_frames)),
                crop_padding=max(0.0, float(args.track_recheck_padding)),
                min_match=max(0.0, float(args.track_recheck_min_match)),
                masks_dir=raw_masks_dir,
                prompt_ensemble=max(1, int(args.track_recheck_prompt_ensemble)),
            )
            match_records.extend(recheck_records)
            print(f"[TRACK-RECHECK] evidence={len(recheck_records)}")
        finally:
            release_locate_worker(recheck_worker)
            del recheck_worker
    elif skip_crop_recheck and not args.disable_track_recheck:
        print(
            "[TRACK-RECHECK] skipped by explicit profile setting; "
            "using temporal voting + configured appearance sanity instead."
        )

    # ------------------------------------------------------------------
    # 5c. Semantic appearance sanity.
    # External SKU catalogs use ordered YAML rules. The built-in corrected-v6
    # path remains untouched for backward-compatible experiments.
    # ------------------------------------------------------------------
    if sku_profile is not None and not args.disable_appearance_sanity:
        appearance_frames = (
            args.appearance_sanity_frames
            if args.appearance_sanity_frames is not None
            else (appearance_config or {}).get("max_frames_per_track", 15)
        )
        (
            track_labels,
            match_records,
            profile_evidence,
            profile_corrections,
        ) = apply_catalog_appearance_sanity(
            video=args.video,
            sam_frames=sam_frames,
            track_labels=track_labels,
            match_records=match_records,
            class_config=class_config,
            appearance_config=appearance_config,
            max_frames_per_track=max(1, int(appearance_frames)),
            masks_dir=raw_masks_dir,
        )
        for tid, old_label, new_label, reason in profile_corrections:
            print(
                f"[APPEARANCE-SANITY] T{tid:03d}: {old_label} -> {new_label} "
                f"reason={reason}"
            )
        print(
            f"[APPEARANCE-SANITY] evidence={len(profile_evidence)} "
            f"corrections={len(profile_corrections)}"
        )

    elif builtin_corrected_v6 and not args.disable_v6_profile_sanity:
        (
            track_labels,
            match_records,
            profile_evidence,
            profile_corrections,
        ) = apply_v6_profile_semantic_sanity(
            video=args.video,
            sam_frames=sam_frames,
            track_labels=track_labels,
            match_records=match_records,
            class_config=class_config,
            max_frames_per_track=max(1, int(args.v6_profile_sanity_frames)),
            masks_dir=raw_masks_dir,
        )
        for tid, old_label, new_label, reason in profile_corrections:
            print(
                f"[V6-SANITY] T{tid:03d}: {old_label} -> {new_label} "
                f"reason={reason}"
            )
        print(
            f"[V6-SANITY] evidence={len(profile_evidence)} "
            f"corrections={len(profile_corrections)}"
        )

    # ------------------------------------------------------------------
    # 5c-2. Single-SKU target selector + targeted SAM3 recovery.
    #
    # A generic SAM3 ``product`` prompt is convenient in cluttered shelf
    # videos, but it can miss a single small/far can completely.  For one-SKU
    # acquisition profiles we first keep the normal fast path.  Only when the
    # visual selector finds *no* eligible target do we run a second, targeted
    # SAM3 pass using the SKU-specific text prompt at a lower threshold.  The
    # recovery pass is chunked deliberately: every chunk receives a fresh text
    # prompt, so a miss on frame 0 cannot suppress the whole 10-second clip.
    # ------------------------------------------------------------------
    if sku_profile is not None and len(class_config) == 1:
        (
            track_labels,
            single_target_suppress,
            single_target_keep,
            single_target_debug,
        ) = select_single_target_track(
            video=args.video,
            sam_frames=sam_frames,
            track_labels=track_labels,
            class_config=class_config,
            masks_dir=raw_masks_dir,
        )

        if single_target_debug:
            if single_target_keep is None:
                print(
                    "[SINGLE-TARGET] no eligible target in primary SAM3 pass; "
                    f"candidates={len(single_target_debug.get('candidates', []))}."
                )
            else:
                selected = single_target_debug.get("selected", {})
                print(
                    f"[SINGLE-TARGET] keep T{single_target_keep:03d} "
                    f"green={selected.get('green', 0.0):.3f} "
                    f"aspect={selected.get('aspect', 0.0):.3f} "
                    f"score={selected.get('score', 0.0):.3f}; "
                    f"suppress={len(single_target_suppress)}"
                )

        # --------------------------------------------------------------
        # SKU-specific geometric recovery.
        #
        # Text grounding can legitimately return zero objects for a small can
        # even though the can is visually obvious.  For the soda_green capture
        # profile, use its distinctive saturated green body to obtain a tight,
        # temporally consistent geometric proposal.  This happens *before* the
        # expensive lower-threshold text retry.  The proposal becomes a coarse
        # one-object mask and the normal SAM3 image-refine stage later segments
        # that box precisely using a geometric prompt.
        # --------------------------------------------------------------
        color_recovery_cfg = pipeline_behavior.get(
            "single_target_color_recovery"
        ) or {}
        color_recovery_enabled = bool(
            isinstance(color_recovery_cfg, dict)
            and color_recovery_cfg.get("enabled", False)
        )

        if single_target_keep is None and color_recovery_enabled:
            color_masks_dir = os.path.join(masks_root, "color_recovery_raw")
            color_preview_dir = os.path.join(
                masks_root, "color_recovery_preview"
            )
            shutil.rmtree(color_masks_dir, ignore_errors=True)
            shutil.rmtree(color_preview_dir, ignore_errors=True)
            os.makedirs(color_masks_dir, exist_ok=True)
            os.makedirs(color_preview_dir, exist_ok=True)

            print(
                "[SINGLE-TARGET-COLOR] primary SAM3 produced no eligible "
                "green-can track; trying temporal HSV geometry recovery."
            )
            color_frames, color_raw_to_stable, color_debug = (
                recover_single_target_with_color_geometry(
                    video=args.video,
                    masks_dir=color_masks_dir,
                    preview_dir=color_preview_dir,
                    width=width,
                    height=height,
                    total_frames=total,
                    config=color_recovery_cfg,
                )
            )

            if color_debug.get("success", False):
                target_cfg = class_config[0]
                target_info = {
                    "label": target_cfg["label"],
                    "display": target_cfg["display"],
                    "prompt": target_cfg["prompt"],
                    "label_source": "single_target_color_geometry_recovery",
                    "vote_count": 0,
                    "vote_weight": 0.0,
                    "mean_iou": 0.0,
                    "verify_count": 0,
                    "semantic_margin": 0.0,
                    "candidate_labels": [],
                    # The following two flags are consumed by the image-refine
                    # stage.  The box itself is the trustworthy prompt here;
                    # repeating text grounding would reintroduce the exact
                    # small-object failure we are recovering from.
                    "color_geometry_recovery": True,
                    "geometric_only_refine": True,
                }
                sam_frames = color_frames
                raw_to_stable = color_raw_to_stable
                track_labels = {0: target_info}
                match_records = [
                    {
                        "track_id": 0,
                        "label": target_cfg["label"],
                        "source": "single_target_color_geometry_recovery",
                        "reason": color_debug.get(
                            "reason", "color_geometry_path"
                        ),
                        "raw_detected_frames": int(
                            color_debug.get("raw_detected_frames", 0)
                        ),
                        "recovered_frames": int(
                            color_debug.get("recovered_frames", 0)
                        ),
                    }
                ]
                raw_masks_dir = color_masks_dir
                single_target_keep = 0
                single_target_suppress = set()
                print(
                    "[SINGLE-TARGET-COLOR] recovered soda_green: "
                    f"raw_frames={color_debug.get('raw_detected_frames', 0)} "
                    f"filled_frames={color_debug.get('recovered_frames', 0)}/"
                    f"{total} mean_score={color_debug.get('mean_score', 0.0):.3f}. "
                    f"Preview: {color_preview_dir}"
                )
            else:
                print(
                    "[SINGLE-TARGET-COLOR] failed: "
                    f"reason={color_debug.get('reason')} "
                    f"raw_frames={color_debug.get('raw_detected_frames', 0)} "
                    f"filled_frames={color_debug.get('recovered_frames', 0)}."
                )

        recovery_cfg = pipeline_behavior.get("single_target_sam_recovery") or {}
        recovery_enabled = bool(
            isinstance(recovery_cfg, dict)
            and recovery_cfg.get("enabled", False)
        )

        if single_target_keep is None and recovery_enabled:
            recovery_prompt = str(
                recovery_cfg.get("sam_text")
                or class_config[0].get("prompt")
                or active_sam_text
            )
            recovery_threshold = float(
                recovery_cfg.get("threshold", min(active_sam_threshold, 0.18))
            )
            recovery_chunk_frames = max(8, int(
                recovery_cfg.get(
                    "chunk_frames",
                    max(16, int(round(max(1.0, fps) * 2.5))),
                )
            ))
            recovery_overlap_frames = max(0, int(
                recovery_cfg.get(
                    "overlap_frames",
                    max(2, int(round(max(1.0, fps) * 0.5))),
                )
            ))
            recovery_overlap_frames = min(
                recovery_overlap_frames,
                max(0, recovery_chunk_frames // 3),
            )

            recovery_masks_dir = os.path.join(masks_root, "recovery_raw")
            recovery_state_dir = os.path.join(cache_root, "sam3_recovery_state")
            shutil.rmtree(recovery_masks_dir, ignore_errors=True)
            shutil.rmtree(recovery_state_dir, ignore_errors=True)
            os.makedirs(recovery_masks_dir, exist_ok=True)
            os.makedirs(recovery_state_dir, exist_ok=True)

            print(
                "[SINGLE-TARGET-RECOVERY] primary SAM3 missed the SKU; "
                f"retry text={recovery_prompt!r} "
                f"threshold={recovery_threshold:.3f} "
                f"chunk={recovery_chunk_frames} "
                f"overlap={recovery_overlap_frames}"
            )
            _cuda_cleanup()
            recovery_frames, _ = run_sam3_chunked(
                project_root=args.project_root,
                video=args.video,
                sam_text=recovery_prompt,
                checkpoint=args.sam_checkpoint,
                threshold=recovery_threshold,
                max_objects=max(4, min(int(args.sam_max_objects), 16)),
                use_fa3=args.sam_use_fa3,
                compile_model=args.sam_compile,
                masks_dir=recovery_masks_dir,
                width=width,
                height=height,
                total_frames=total,
                fps=fps,
                chunk_frames=recovery_chunk_frames,
                overlap_frames=recovery_overlap_frames,
                state_dir=recovery_state_dir,
                resume=False,
                min_available_ram_gb=args.min_available_ram_gb,
                min_free_vram_gb=args.min_free_vram_gb,
                vram_check_every=args.sam_vram_check_every,
                keep_temp_chunks=args.keep_sam_temp_chunks,
            )

            recovery_raw_to_stable = stitch_sam_tracks(
                sam_frames=recovery_frames,
                width=width,
                height=height,
                stitch_iou=args.stitch_iou,
                stitch_center_ratio=args.stitch_center_ratio,
                stitch_area_ratio=args.stitch_area_ratio,
                stitch_max_gap=args.stitch_max_gap,
            )
            recovery_labels, recovery_matches = assign_track_labels(
                locate_frames=locate_frames,
                sam_frames=recovery_frames,
                class_config=class_config,
                label_iou=args.label_iou,
            )
            (
                recovery_labels,
                recovery_suppress,
                recovery_keep,
                recovery_debug,
            ) = select_single_target_track(
                video=args.video,
                sam_frames=recovery_frames,
                track_labels=recovery_labels,
                class_config=class_config,
                masks_dir=recovery_masks_dir,
            )

            if recovery_keep is not None:
                selected = recovery_debug.get("selected", {})
                print(
                    f"[SINGLE-TARGET-RECOVERY] recovered T{recovery_keep:03d} "
                    f"green={selected.get('green', 0.0):.3f} "
                    f"aspect={selected.get('aspect', 0.0):.3f} "
                    f"score={selected.get('score', 0.0):.3f}"
                )
                if recovery_suppress:
                    recovery_labels, recovery_matches = suppress_stable_tracks(
                        sam_frames=recovery_frames,
                        track_labels=recovery_labels,
                        match_records=recovery_matches,
                        track_ids=recovery_suppress,
                    )
                    suppressed_set = {int(x) for x in recovery_suppress}
                    recovery_raw_to_stable = {
                        raw_id: stable_id
                        for raw_id, stable_id in recovery_raw_to_stable.items()
                        if int(stable_id) not in suppressed_set
                    }

                # Replace the failed primary SAM3 geometry with the recovered
                # target-only geometry for refinement / OBB export.
                sam_frames = recovery_frames
                raw_to_stable = recovery_raw_to_stable
                track_labels = recovery_labels
                match_records = recovery_matches
                raw_masks_dir = recovery_masks_dir
                single_target_keep = recovery_keep
                single_target_suppress = set()
            else:
                print(
                    "[SINGLE-TARGET-RECOVERY] no eligible target after targeted "
                    "SAM3 retry; exporting no SKU instead of a false positive."
                )

        # If primary selection succeeded, or recovery failed, apply the original
        # suppression decision.  A successful recovery already suppressed its
        # own non-target tracks and sets single_target_suppress to an empty set.
        if single_target_suppress:
            track_labels, match_records = suppress_stable_tracks(
                sam_frames=sam_frames,
                track_labels=track_labels,
                match_records=match_records,
                track_ids=single_target_suppress,
            )
            suppressed_set = {int(x) for x in single_target_suppress}
            raw_to_stable = {
                raw_id: stable_id
                for raw_id, stable_id in raw_to_stable.items()
                if int(stable_id) not in suppressed_set
            }

    # ------------------------------------------------------------------
    # 5d. Optional scene-specific global calibration from external SKU YAML.
    # This is intentionally opt-in.  It is useful for a fixed shelf where the
    # exact SKU inventory is known, while general videos should leave it off.
    # ------------------------------------------------------------------
    if (
        sku_profile is not None
        and scene_calibration
        and scene_calibration.get("enabled", False)
    ):
        backend = str(scene_calibration.get("backend", ""))
        if backend != "builtin_v6_prototypes":
            raise ValueError(
                f"Unsupported scene_calibration backend: {backend!r}"
            )

        inventory = dict(scene_calibration.get("inventory") or {})
        print(
            "[SCENE-CAL] enabled backend=builtin_v6_prototypes "
            f"inventory_total={sum(int(v) for v in inventory.values())}"
        )
        (
            track_labels,
            match_records,
            visual_evidence,
            suppressed_scene_tracks,
        ) = apply_v6_visual_global_assignment(
            video=args.video,
            sam_frames=sam_frames,
            track_labels=track_labels,
            match_records=match_records,
            class_config=class_config,
            use_inventory=True,
            max_frames_per_track=max(
                1, int(scene_calibration.get("max_frames_per_track", 15))
            ),
            unknown_track_penalty=float(
                scene_calibration.get("unknown_track_penalty", 4.0)
            ),
            inventory_override=inventory,
        )

        if (
            suppressed_scene_tracks
            and scene_calibration.get("suppress_unassigned", True)
        ):
            print(
                "[SCENE-CAL] suppressing tracks outside configured inventory: "
                + ", ".join(
                    f"T{x:03d}" for x in sorted(suppressed_scene_tracks)
                )
            )
            track_labels, match_records = suppress_stable_tracks(
                sam_frames=sam_frames,
                track_labels=track_labels,
                match_records=match_records,
                track_ids=suppressed_scene_tracks,
            )
            suppressed_set = {int(x) for x in suppressed_scene_tracks}
            raw_to_stable = {
                raw_id: stable_id
                for raw_id, stable_id in raw_to_stable.items()
                if int(stable_id) not in suppressed_set
            }

    # ------------------------------------------------------------------
    # 5d. Legacy static-video appearance calibration (opt-in only).
    # It is deliberately OFF by default for general videos.
    # ------------------------------------------------------------------
    if (
        builtin_corrected_v6
        and args.enable_v6_legacy_static_calibration
        and not args.disable_v6_visual_calibration
    ):
        (
            track_labels,
            match_records,
            visual_evidence,
            suppressed_visual_tracks,
        ) = apply_v6_visual_global_assignment(
            video=args.video,
            sam_frames=sam_frames,
            track_labels=track_labels,
            match_records=match_records,
            class_config=class_config,
            use_inventory=not args.disable_v6_static_inventory,
            max_frames_per_track=max(1, int(args.v6_visual_max_frames)),
        )

        for tid in sorted(visual_evidence):
            ev = visual_evidence[tid]
            chosen = track_labels.get(tid, {}).get("label", "SUPPRESSED")
            print(
                f"[V6-VISUAL] T{tid:03d} -> {chosen} "
                f"visual={ev['visual_label']} "
                f"d={ev['visual_distance']:.3f} "
                f"margin={ev['visual_margin']:.3f} "
                f"cons={ev['visual_consensus']:.2f} "
                f"frames={ev['visual_frames']}"
            )

        if suppressed_visual_tracks:
            print(
                "[V6-VISUAL] suppressing non-target/duplicate tracks: "
                + ", ".join(f"T{x:03d}" for x in sorted(suppressed_visual_tracks))
            )
            track_labels, match_records = suppress_stable_tracks(
                sam_frames=sam_frames,
                track_labels=track_labels,
                match_records=match_records,
                track_ids=suppressed_visual_tracks,
            )
            suppressed_set = {int(x) for x in suppressed_visual_tracks}
            raw_to_stable = {
                raw_id: stable_id
                for raw_id, stable_id in raw_to_stable.items()
                if int(stable_id) not in suppressed_set
            }

    # Trusted-frame semantic calibration. SAM3 geometry/tracking is untouched;
    # only the stable track label is overridden when the trusted OBB matches.
    if reference_spec is not None:
        (
            track_labels,
            reference_records,
            matched_reference_tracks,
            suppressed_reference_tracks,
        ) = apply_reference_labels(
            track_labels=track_labels,
            sam_frames=sam_frames,
            class_config=class_config,
            reference_spec=reference_spec,
            min_iou=args.reference_match_iou,
            min_coverage=args.reference_match_coverage,
        )
        match_records.extend(reference_records)

        if (
            suppressed_reference_tracks
            and not args.keep_unmatched_reference_tracks
        ):
            track_labels, match_records = suppress_stable_tracks(
                sam_frames=sam_frames,
                track_labels=track_labels,
                match_records=match_records,
                track_ids=suppressed_reference_tracks,
            )

    print("[LABEL] Stable track labels:")

    for tid, info in sorted(track_labels.items()):
        source = info.get("label_source", "temporal_voting")
        ref_iou = info.get("reference_iou")
        ref_text = (
            f" ref_iou={ref_iou:.3f}"
            if ref_iou is not None
            else ""
        )
        print(
            f"  T{tid:03d}: "
            f"{info['label']} "
            f"source={source} "
            f"votes={info['vote_count']} "
            f"verify={info.get('verify_count', 0)} "
            f"mean_iou={info['mean_iou']:.3f} "
            f"margin={info.get('semantic_margin', 0.0):.3f} "
            f"crop={info.get('crop_recheck_label', '-')} "
            f"crop_n={info.get('crop_recheck_count', 0)} "
            f"crop_cons={info.get('crop_recheck_consensus', 0.0):.2f}"
            f"{ref_text}"
        )

    # ------------------------------------------------------------------
    # 6. Per-frame high-resolution boundary refinement
    # ------------------------------------------------------------------
    render_masks_dir = raw_masks_dir

    if not args.disable_mask_refine:
        render_masks_dir = refine_masks_with_sam3_image(
            project_root=args.project_root,
            video=args.video,
            checkpoint=args.sam_checkpoint,
            coarse_masks_dir=raw_masks_dir,
            refined_masks_dir=refined_masks_dir,
            refined_masks_preview_dir=refined_masks_preview_dir,
            sam_frames=sam_frames,
            track_labels=track_labels,
            default_text_prompt=active_sam_text,
            width=width,
            height=height,
            total_frames=total,
            crop_padding=args.refine_crop_padding,
            resolution=args.refine_resolution,
            confidence_threshold=args.refine_confidence,
            min_iou=args.refine_min_iou,
            min_area_ratio=args.refine_min_area_ratio,
            min_long_extent_ratio=args.refine_min_long_extent_ratio,
            use_text_prompt=(not args.refine_no_text) and (not use_locate_driven_sam),
            compile_model=args.sam_compile,
            cuda_cleanup_every=args.refine_cuda_cleanup_every,
            min_free_vram_gb=args.min_free_vram_gb,
        )
    else:
        print("[REFINE] disabled; using video-tracking masks.")

    # ------------------------------------------------------------------
    # 7. Render + stable instance masks + JSON
    # ------------------------------------------------------------------
    render_and_save(
        video=args.video,
        output_video=output_video,
        json_path=json_path,
        raw_masks_dir=render_masks_dir,
        stable_masks_dir=stable_masks_dir,
        stable_masks_preview_dir=stable_masks_preview_dir,
        sam_frames=sam_frames,
        track_labels=track_labels,
        match_records=match_records,
        raw_to_stable=raw_to_stable,
        class_config=class_config,
        width=width,
        height=height,
        fps=fps,
        dataset_profile=effective_profile,
        xanylabeling_dir=xanylabeling_dir,
        export_xanylabeling=export_xanylabeling,
        obb_dataset_dir=obb_dataset_dir,
        obb_preview_dir=obb_preview_dir,
        export_obb_dataset=not args.disable_obb_dataset_export,
        pose_dataset_dir=pose_dataset_dir,
        pose_preview_dir=pose_preview_dir,
        export_pose_dataset=export_pose_dataset,
        point_radius=args.point_radius,
        show_point_names=args.show_point_names,
        show_mask_overlay=args.show_mask_overlay,
        temporal_obb_repair=not args.disable_temporal_obb_repair,
        obb_repair_window=max(5, int(args.obb_repair_window)),
        obb_repair_area_ratio=float(args.obb_repair_area_ratio),
        obb_repair_long_ratio=float(args.obb_repair_long_ratio),
        obb_repair_max_gap=max(1, int(args.obb_repair_max_gap)),
    )

    print("[DONE]")
    print(f"  experiment  : {experiment_dir}")
    print(f"  video       : {output_video}")
    print(f"  json        : {json_path}")
    print(f"  raw masks   : {raw_masks_dir}")
    if not args.disable_mask_refine:
        print(f"  refined masks: {refined_masks_dir}")
        if refined_masks_preview_dir:
            print(f"  refined preview: {refined_masks_preview_dir}")
    print(f"  stable masks: {stable_masks_dir}")
    if stable_masks_preview_dir:
        print(f"  stable preview: {stable_masks_preview_dir}")
    if export_xanylabeling:
        print(f"  x-anylabeling: {xanylabeling_dir} (optional legacy duplicate export)")
    else:
        print("  x-anylabeling: disabled (obb_dataset is the canonical dataset)")
    if not args.disable_obb_dataset_export:
        print(f"  OBB dataset : {obb_dataset_dir}")
        print(f"  OBB preview : {obb_preview_dir}")
    if export_pose_dataset:
        print(f"  Pose dataset: {pose_dataset_dir}")
        print(f"  Pose preview: {pose_preview_dir}")
    elif args.disable_pose_dataset_export and pose_classes:
        print("  Pose dataset: disabled by --disable-pose-dataset-export")
