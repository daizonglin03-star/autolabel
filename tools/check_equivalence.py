#!/usr/bin/env python3
"""Verify untouched core algorithm bodies remain AST-equivalent to the monolith.

The CLI orchestrator and v1.4 intentional upgrades are excluded: surface-pose
annotation, mask-isolated semantic recheck, mask-aware appearance descriptors,
and default-on pose catalog normalization.  Unchanged Locate/SAM/geometry and
remaining tracking/export helpers must still match the approved baseline.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "legacy" / "final_monolith.py"
PKG = ROOT / "video_obb_pipeline"
MAP = {'config.py': [], 'runtime.py': ['setup_project_imports', 'resolve_locate_config', '_looks_like_local_path', '_cuda_cleanup', '_cuda_mem_line', 'CudaMemoryPressure', '_cuda_mem_info_gb', 'recommend_sam_chunk_frames_for_gpu', 'enforce_vram_guard', '_is_cuda_oom', 'release_locate_worker', 'load_sam_builder', 'resolve_sam_checkpoint', 'available_ram_gb', 'enforce_ram_guard', '_video_signature', '_atomic_json_dump', '_load_locate_cache', '_save_locate_cache'], 'geometry.py': ['bbox_iou', 'bbox_center', 'bbox_area', 'center_distance_ratio', 'area_ratio', 'norm_xywh_to_xyxy', 'mask_bbox', 'normalize_mask', 'expand_bbox', 'binary_mask_iou', 'binary_mask_area_ratio', 'keep_component_overlapping', 'coarse_box_to_crop_cxcywh'], 'locate.py': ['load_locate_worker', 'parse_locate_boxes', '_normalize_label_text', '_map_raw_label_to_cfg', '_box1000_to_xyxy', '_det_rank', 'deduplicate', 'locate_batch', 'gray_small', 'estimate_view_change', 'run_locate_keyframes', 'save_locate_only_outputs'], 'visualization.py': ['track_color', 'label_color', 'colorize_instance_mask'], 'sam3.py': ['_to_numpy', 'load_sam_image_tools', 'choose_refined_mask', 'refine_masks_with_sam3_image', 'run_sam3', '_iter_video_chunk_files', '_sam_chunk_manifest_signature', 'run_sam3_chunked'], 'tracking.py': ['stitch_sam_tracks', 'match_one_frame', 'assign_track_labels', '_target_coverage', '_read_selected_video_frames', '_bbox_tuple', '_predict_box_with_motion', 'merge_static_track_fragments', '_bbox_intersection_area', 'merge_duplicate_handoff_tracks'], 'semantics.py': ['_v6_visual_feature42', '_v6_class_distances', 'collect_v6_visual_evidence', '_solve_exact_inventory_dp'], 'annotation.py': ['order_quad_image_corners', 'mask_to_rotation_box', 'mask_center_point', 'annotation_score', 'make_xany_rotation_shape', 'draw_rotation_and_points'], 'reference.py': ['_rotation_shape_bbox', '_parse_reference_frame_from_path', 'load_reference_annotation', '_intersection_metrics', 'apply_reference_labels', 'suppress_stable_tracks', 'draw_mask_and_box'], 'render.py': ['_rotation_box_axis_bbox', '_rotation_box_touches_border', 'maybe_repair_temporal_obb'], 'cli.py': []}
ASSIGN_MAP = {
    "config.py": [
        "BOX_RE", "REF_OR_BOX_RE", "DEFAULT_PROJECT_ROOT", "DEFAULT_XANY_SERVER_ROOT",
        "DEFAULT_LOCATE_CONFIG", "DEFAULT_LOCATE_CHECKPOINT", "DEFAULT_SAM_CHECKPOINT",
        "DEFAULT_OUTPUT_ROOT", "V6_VISUAL_FEATURE_MEAN", "V6_VISUAL_FEATURE_SCALE",
        "V6_VISUAL_PROTOTYPES", "V6_STATIC_INVENTORY", "V6_LABEL_COLORS_BGR",
    ],
    "reference.py": ["REFERENCE_PROMPTS"],
    "render.py": ["BOTTLE_OBB_REPAIR_LABELS"],
}

def defs(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = {}
    assigns = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[n.name] = ast.dump(n, include_attributes=False)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    assigns[t.id] = ast.dump(n, include_attributes=False)
    return out, assigns

legacy_defs, legacy_assigns = defs(LEGACY)
errors = []
count = 0
for module, names in MAP.items():
    current_defs, current_assigns = defs(PKG / module)
    for name in names:
        count += 1
        if name not in current_defs:
            errors.append(f"missing {module}:{name}")
        elif current_defs[name] != legacy_defs.get(name):
            errors.append(f"AST changed {module}:{name}")
    for name in ASSIGN_MAP.get(module, []):
        count += 1
        if current_assigns.get(name) != legacy_assigns.get(name):
            errors.append(f"assignment changed {module}:{name}")

if errors:
    print("FAILED")
    for e in errors:
        print(" -", e)
    raise SystemExit(1)
print(f"OK: {count} core definitions/assignments are AST-equivalent to legacy baseline")
print(
    "NOTE: v1.4 surface-pose and mask-aware semantic functions are intentional "
    "extensions; all compared core definitions remain unchanged"
)
