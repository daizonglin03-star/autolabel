"""SAM3 video tracking, memory-safe chunk execution, checkpointing, and image-mask refinement."""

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

from .geometry import (
    binary_mask_area_ratio,
    binary_mask_iou,
    coarse_box_to_crop_cxcywh,
    expand_bbox,
    keep_component_overlapping,
    mask_bbox,
    normalize_mask,
)
from .runtime import (
    _atomic_json_dump,
    _cuda_cleanup,
    _cuda_mem_line,
    _video_signature,
    available_ram_gb,
    enforce_ram_guard,
    enforce_vram_guard,
    load_sam_builder,
    resolve_sam_checkpoint,
)
from .visualization import colorize_instance_mask

def _to_numpy(value):
    """Convert numpy / torch / nested tensor outputs to CPU numpy safely."""
    if value is None:
        return None

    try:
        import torch

        if isinstance(value, np.ndarray):
            return value

        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
            # NumPy does not support torch.bfloat16 directly.
            if value.dtype == torch.bfloat16:
                value = value.float()
            return value.numpy()

        if isinstance(value, (list, tuple)):
            converted = [_to_numpy(v) for v in value]
            try:
                return np.stack(converted)
            except Exception:
                return np.asarray(converted)

    except Exception:
        pass

    return np.asarray(value)

def load_sam_image_tools(project_root):
    sam3_repo = os.path.join(os.path.abspath(project_root), "sam3Main")
    if sam3_repo not in sys.path:
        sys.path.insert(0, sam3_repo)

    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    return build_sam3_image_model, Sam3Processor

def choose_refined_mask(
    output,
    coarse_mask_crop,
    min_iou,
    min_area_ratio,
    min_long_extent_ratio=0.72,
):
    if output is None:
        return None, None, None

    masks = _to_numpy(output.get("masks", None))
    scores = _to_numpy(output.get("scores", None))

    if masks is None:
        return None, None, None

    masks = np.asarray(masks)
    if masks.size == 0:
        return None, None, None

    if masks.ndim == 4:
        masks = masks[:, 0]
    elif masks.ndim == 2:
        masks = masks[None, ...]

    scores = (
        np.asarray(scores).reshape(-1)
        if scores is not None
        else np.zeros((len(masks),), dtype=np.float32)
    )

    best = None

    for i, candidate in enumerate(masks):
        candidate = np.asarray(candidate, dtype=bool)

        if candidate.shape != coarse_mask_crop.shape:
            candidate = cv2.resize(
                candidate.astype(np.uint8),
                (coarse_mask_crop.shape[1], coarse_mask_crop.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

        candidate = keep_component_overlapping(
            candidate, coarse_mask_crop
        )

        if not candidate.any():
            continue

        iou = binary_mask_iou(candidate, coarse_mask_crop)
        aratio = binary_mask_area_ratio(candidate, coarse_mask_crop)

        # A high-resolution image refine can occasionally lock onto only the
        # visible top/body fragment of a bottle when the gripper occludes it.
        # Keep the video-tracking mask unless the candidate preserves enough of
        # the coarse mask's long-axis extent.  This is a geometry-only guard;
        # it does not change the semantic or tracking pipeline.
        coarse_box = mask_bbox(coarse_mask_crop)
        cand_box = mask_bbox(candidate)
        long_extent_ratio = 0.0
        if coarse_box is not None and cand_box is not None:
            coarse_long = max(
                1.0,
                float(coarse_box["x2"] - coarse_box["x1"]),
                float(coarse_box["y2"] - coarse_box["y1"]),
            )
            cand_long = max(
                1.0,
                float(cand_box["x2"] - cand_box["x1"]),
                float(cand_box["y2"] - cand_box["y1"]),
            )
            long_extent_ratio = float(cand_long / coarse_long)

        if (
            iou < min_iou
            or aratio < min_area_ratio
            or long_extent_ratio < float(min_long_extent_ratio)
        ):
            continue

        score = float(scores[i]) if i < len(scores) else 0.0
        quality = iou + 0.15 * score

        if best is None or quality > best[0]:
            best = (quality, candidate, score, iou)

    if best is None:
        return None, None, None

    return best[1], best[2], best[3]

def refine_masks_with_sam3_image(
    project_root,
    video,
    checkpoint,
    coarse_masks_dir,
    refined_masks_dir,
    refined_masks_preview_dir,
    sam_frames,
    track_labels,
    default_text_prompt,
    width,
    height,
    total_frames,
    crop_padding=0.20,
    resolution=1008,
    confidence_threshold=0.20,
    min_iou=0.45,
    min_area_ratio=0.55,
    min_long_extent_ratio=0.72,
    use_text_prompt=True,
    compile_model=False,
    cuda_cleanup_every=50,
    min_free_vram_gb=5.0,
):
    """
    Per-frame high-resolution boundary refinement.

    Track identity comes from SAM3 video tracking.
    This stage only refines each frame's object boundary.
    """
    build_sam3_image_model, Sam3Processor = load_sam_image_tools(
        project_root
    )
    checkpoint = resolve_sam_checkpoint(checkpoint)

    os.makedirs(refined_masks_dir, exist_ok=True)
    if refined_masks_preview_dir:
        os.makedirs(refined_masks_preview_dir, exist_ok=True)

    print("[REFINE] Loading SAM3 image model ...")

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    image_model = build_sam3_image_model(
        checkpoint_path=checkpoint,
        load_from_HF=False,
        device=device,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=compile_model,
    )

    processor = Sam3Processor(
        image_model,
        resolution=resolution,
        device=device,
        confidence_threshold=confidence_threshold,
    )
    if device == "cuda":
        _cuda_mem_line("REFINE-LOADED")
        enforce_vram_guard(min_free_vram_gb, where="after SAM3 image refine model load")

    def sam_amp_context():
        """
        SAM3 image inference needs CUDA BF16 autocast with this public model
        path; otherwise ViT activations can be BF16 while Linear weights remain
        FP32, causing mat1/mat2 dtype mismatch.
        """
        if device == "cuda":
            return torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            )
        return nullcontext()

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot reopen video for refinement: {video}")

    refined_count = 0
    fallback_count = 0

    try:
        for fid in range(total_frames):
            ok, frame = cap.read()
            if not ok:
                break

            coarse_path = os.path.join(
                coarse_masks_dir, f"{fid:06d}.png"
            )
            coarse_ids = cv2.imread(
                coarse_path, cv2.IMREAD_UNCHANGED
            )

            if coarse_ids is None:
                coarse_ids = np.zeros(
                    (height, width), dtype=np.uint16
                )

            refined_ids = np.zeros(
                (height, width), dtype=np.uint16
            )
            owner_quality = np.full(
                (height, width), -1e9, dtype=np.float32
            )

            objects = (
                sam_frames[fid]
                if fid < len(sam_frames)
                else []
            )

            for obj in objects:
                instance_value = int(obj["instance_value"])
                coarse_mask = coarse_ids == instance_value

                if not coarse_mask.any():
                    fallback_count += 1
                    continue

                coarse_box = mask_bbox(coarse_mask)
                if coarse_box is None:
                    fallback_count += 1
                    continue

                crop_box = expand_bbox(
                    coarse_box,
                    width,
                    height,
                    crop_padding,
                )

                x1, y1 = crop_box["x1"], crop_box["y1"]
                x2, y2 = crop_box["x2"], crop_box["y2"]

                if x2 - x1 < 8 or y2 - y1 < 8:
                    refined_ids[coarse_mask] = instance_value
                    fallback_count += 1
                    continue

                crop_bgr = frame[y1:y2, x1:x2]
                crop_rgb = cv2.cvtColor(
                    crop_bgr, cv2.COLOR_BGR2RGB
                )
                crop_pil = Image.fromarray(crop_rgb)
                coarse_crop = coarse_mask[y1:y2, x1:x2]

                geometric_box = coarse_box_to_crop_cxcywh(
                    coarse_crop
                )

                if geometric_box is None:
                    refined_ids[coarse_mask] = instance_value
                    fallback_count += 1
                    continue

                info = track_labels.get(
                    obj.get("track_id"), {}
                )
                semantic_prompt = (
                    info.get("prompt") or default_text_prompt
                )

                try:
                    # Keep the complete SAM3 image forward path under BF16
                    # autocast on CUDA. This fixes:
                    #   mat1 and mat2 must have the same dtype,
                    #   but got BFloat16 and Float
                    with sam_amp_context():
                        state = processor.set_image(crop_pil)

                        use_object_text = bool(
                            use_text_prompt
                            and semantic_prompt
                            and not info.get("geometric_only_refine", False)
                        )
                        if use_object_text:
                            state = processor.set_text_prompt(
                                state=state,
                                prompt=semantic_prompt,
                            )

                        output = processor.add_geometric_prompt(
                            box=geometric_box,
                            label=True,
                            state=state,
                        )

                    object_min_iou = (
                        min(float(min_iou), 0.28)
                        if info.get("color_geometry_recovery", False)
                        else float(min_iou)
                    )
                    object_min_area_ratio = (
                        min(float(min_area_ratio), 0.35)
                        if info.get("color_geometry_recovery", False)
                        else float(min_area_ratio)
                    )
                    object_min_long_extent_ratio = (
                        min(float(min_long_extent_ratio), 0.55)
                        if info.get("color_geometry_recovery", False)
                        else float(min_long_extent_ratio)
                    )

                    refined_crop, score, coarse_iou = choose_refined_mask(
                        output,
                        coarse_crop,
                        object_min_iou,
                        object_min_area_ratio,
                        min_long_extent_ratio=object_min_long_extent_ratio,
                    )

                except Exception as exc:
                    print(
                        f"\n[REFINE] frame={fid} "
                        f"track={obj.get('track_id')} failed: {exc}"
                    )
                    refined_crop = None
                    score = None
                    coarse_iou = None

                if refined_crop is None:
                    full_mask = coarse_mask
                    quality = 0.0
                    fallback_count += 1
                    obj["mask_refined"] = False
                    obj["refine_score"] = None
                    obj["refine_iou"] = None
                else:
                    full_mask = np.zeros(
                        (height, width), dtype=bool
                    )
                    full_mask[y1:y2, x1:x2] = refined_crop

                    # Never steal pixels already owned by another tracked object.
                    occupied_by_other = (
                        (coarse_ids != 0)
                        & (coarse_ids != instance_value)
                    )
                    full_mask[occupied_by_other] = False

                    quality = float(
                        (coarse_iou or 0.0)
                        + 0.15 * (score or 0.0)
                    )

                    refined_count += 1
                    obj["mask_refined"] = True
                    obj["refine_score"] = (
                        float(score)
                        if score is not None
                        else None
                    )
                    obj["refine_iou"] = (
                        float(coarse_iou)
                        if coarse_iou is not None
                        else None
                    )

                take = full_mask & (quality >= owner_quality)
                refined_ids[take] = instance_value
                owner_quality[take] = quality

            refined_path = os.path.join(
                refined_masks_dir, f"{fid:06d}.png"
            )
            cv2.imwrite(refined_path, refined_ids)

            # The uint16 instance-id PNG is intentionally machine-readable.
            # Also write an 8-bit BGR visualization so ordinary image viewers
            # do not show the mask as an almost-black image (IDs are usually
            # only 1..N in a 0..65535 uint16 range).
            if refined_masks_preview_dir:
                refined_preview = colorize_instance_mask(
                    refined_ids,
                    objects=objects,
                    track_labels=track_labels,
                    stable_id_mode=False,
                    draw_labels=True,
                )
                cv2.imwrite(
                    os.path.join(refined_masks_preview_dir, f"{fid:06d}.png"),
                    refined_preview,
                )

            # Update bbox for JSON/text placement only.
            for obj in objects:
                mask = (
                    refined_ids == int(obj["instance_value"])
                )
                box = mask_bbox(mask)
                if box is not None:
                    obj.update(box)

            print(
                f"\r[REFINE] {fid + 1:06d}/{total_frames:06d} "
                f"refined={refined_count} fallback={fallback_count}",
                end="",
                flush=True,
            )

            if device == "cuda" and int(cuda_cleanup_every) > 0 and (fid + 1) % int(cuda_cleanup_every) == 0:
                # Drop temporary crop/state references and return unused blocks to
                # CUDA without changing any mask/OBB decision.
                for _name in ("state", "output", "crop_pil", "crop_rgb", "refined_crop"):
                    if _name in locals():
                        try:
                            del locals()[_name]
                        except Exception:
                            pass
                gc.collect()
                torch.cuda.empty_cache()
                enforce_vram_guard(min_free_vram_gb, where=f"refine frame {fid}")
                if (fid + 1) % max(250, int(cuda_cleanup_every)) == 0:
                    _cuda_mem_line("REFINE")

    finally:
        cap.release()

    print()

    try:
        del processor
        del image_model
        gc.collect()

        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    return refined_masks_dir


def _color_recovery_candidates(frame, cfg):
    """Return strict green-can proposals for one frame.

    This fallback is intentionally SKU-specific and is only used after the
    normal SAM3 text path has failed.  It does not replace SAM3 globally.
    """
    h_img, w_img = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hh, ss, vv = cv2.split(hsv)

    hue_min = int(cfg.get("hue_min", 32))
    hue_max = int(cfg.get("hue_max", 92))
    sat_min = int(cfg.get("sat_min", 55))
    value_min = int(cfg.get("value_min", 45))

    green = (
        (hh >= hue_min)
        & (hh <= hue_max)
        & (ss >= sat_min)
        & (vv >= value_min)
    ).astype(np.uint8) * 255

    green = cv2.medianBlur(green, 3)
    kernel_size = max(3, int(cfg.get("morph_kernel", 5)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    green = cv2.morphologyEx(
        green,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=max(1, int(cfg.get("close_iterations", 2))),
    )

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        green, connectivity=8
    )
    min_component_area = max(
        int(cfg.get("min_component_area", 50)),
        int(round(w_img * h_img * float(cfg.get("min_component_area_ratio", 0.00004)))),
    )

    components = []
    for label_id in range(1, n_labels):
        x, y, w, h, area = [int(v) for v in stats[label_id]]
        if area < min_component_area or w < 4 or h < 6:
            continue
        components.append(
            {
                "x1": x,
                "y1": y,
                "x2": x + w,
                "y2": y + h,
                "green_area": int(area),
                "members": (int(label_id),),
            }
        )

    # Preserve every original component.  Pairwise merge is only an additional
    # proposal so black artwork splitting the can into two green lobes does not
    # delete an otherwise-good original component.
    proposals = list(components)
    for i, a in enumerate(components):
        aw = a["x2"] - a["x1"]
        ah = a["y2"] - a["y1"]
        for b in components[i + 1 :]:
            bw = b["x2"] - b["x1"]
            bh = b["y2"] - b["y1"]
            x_overlap = max(
                0,
                min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]),
            )
            y_overlap = max(
                0,
                min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]),
            )
            x_overlap_ratio = x_overlap / max(1.0, float(min(aw, bw)))
            y_overlap_ratio = y_overlap / max(1.0, float(min(ah, bh)))
            x_gap = max(
                0,
                max(a["x1"], b["x1"]) - min(a["x2"], b["x2"]),
            )
            y_gap = max(
                0,
                max(a["y1"], b["y1"]) - min(a["y2"], b["y2"]),
            )

            vertical_pair = (
                x_overlap_ratio >= float(cfg.get("merge_x_overlap", 0.35))
                and y_gap <= max(16.0, float(cfg.get("merge_y_gap_ratio", 0.35)) * max(ah, bh))
            )
            horizontal_pair = (
                y_overlap_ratio >= float(cfg.get("merge_y_overlap", 0.55))
                and x_gap <= max(12.0, float(cfg.get("merge_x_gap_ratio", 0.20)) * max(aw, bw))
            )
            if not (vertical_pair or horizontal_pair):
                continue

            x1 = min(a["x1"], b["x1"])
            y1 = min(a["y1"], b["y1"])
            x2 = max(a["x2"], b["x2"])
            y2 = max(a["y2"], b["y2"])
            merged_aspect = (x2 - x1) / max(1.0, float(y2 - y1))
            if not (
                float(cfg.get("merge_min_aspect", 0.25))
                <= merged_aspect
                <= float(cfg.get("merge_max_aspect", 1.10))
            ):
                continue
            if (x2 - x1) * (y2 - y1) > float(cfg.get("max_box_area_ratio", 0.12)) * w_img * h_img:
                continue

            proposals.append(
                {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "green_area": int(a["green_area"] + b["green_area"]),
                    "members": tuple(a["members"]) + tuple(b["members"]),
                }
            )

    min_aspect = float(cfg.get("min_aspect_ratio", 0.28))
    max_aspect = float(cfg.get("max_aspect_ratio", 1.05))
    expected_aspect = float(cfg.get("expected_aspect_ratio", 0.60))
    aspect_tolerance = max(0.05, float(cfg.get("aspect_score_tolerance", 0.50)))
    min_fill = float(cfg.get("min_green_fill", 0.10))
    min_box_area_ratio = float(cfg.get("min_box_area_ratio", 0.00035))
    max_box_area_ratio = float(cfg.get("max_box_area_ratio", 0.12))
    min_box_height = int(cfg.get("min_box_height", 28))
    min_box_width = int(cfg.get("min_box_width", 16))

    candidates = []
    for proposal in proposals:
        x1, y1, x2, y2 = (
            int(proposal["x1"]),
            int(proposal["y1"]),
            int(proposal["x2"]),
            int(proposal["y2"]),
        )
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        aspect = bw / float(bh)
        box_area = float(bw * bh)
        box_area_ratio = box_area / max(1.0, float(w_img * h_img))
        fill = float(proposal["green_area"]) / max(1.0, box_area)

        if not (min_aspect <= aspect <= max_aspect):
            continue
        if bw < min_box_width or bh < min_box_height:
            continue
        if not (min_box_area_ratio <= box_area_ratio <= max_box_area_ratio):
            continue
        if fill < min_fill:
            continue

        crop_hsv = hsv[y1:y2, x1:x2]
        crop_green = green[y1:y2, x1:x2] > 0
        if crop_hsv.size == 0 or crop_green.size == 0:
            continue

        top_h = max(1, int(round(0.25 * bh)))
        top_hsv = crop_hsv[:top_h]
        silver_top = float(
            np.mean((top_hsv[:, :, 1] < 70) & (top_hsv[:, :, 2] > 120))
        )
        green_vertical_coverage = float(
            np.mean(np.mean(crop_green, axis=1) > 0.12)
        )

        shape_score = max(
            0.0,
            1.0 - abs(aspect - expected_aspect) / aspect_tolerance,
        )
        fill_score = min(1.0, fill / max(1e-6, float(cfg.get("fill_score_norm", 0.45))))
        size_score = min(1.0, box_area_ratio / max(1e-6, float(cfg.get("size_score_norm", 0.015))))
        silver_score = min(1.0, silver_top / max(1e-6, float(cfg.get("silver_top_score_norm", 0.10))))

        score = (
            2.70 * shape_score
            + 1.70 * fill_score
            + 0.45 * green_vertical_coverage
            + 0.18 * size_score
            + 0.25 * silver_score
        )
        if x1 <= 2 or y1 <= 2 or x2 >= w_img - 2 or y2 >= h_img - 2:
            score -= 0.50

        candidates.append(
            {
                **proposal,
                "aspect": float(aspect),
                "green_fill": float(fill),
                "box_area": float(box_area),
                "box_area_ratio": float(box_area_ratio),
                "silver_top": float(silver_top),
                "green_vertical_coverage": float(green_vertical_coverage),
                "score": float(score),
            }
        )

    # Near-identical original/merged proposals are common.  Keep the best one.
    candidates.sort(key=lambda x: x["score"], reverse=True)
    deduped = []
    for cand in candidates:
        duplicate = False
        for old in deduped:
            ix1 = max(cand["x1"], old["x1"])
            iy1 = max(cand["y1"], old["y1"])
            ix2 = min(cand["x2"], old["x2"])
            iy2 = min(cand["y2"], old["y2"])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            union = cand["box_area"] + old["box_area"] - inter
            iou = float(inter / union) if union > 0 else 0.0
            if iou >= 0.88:
                duplicate = True
                break
        if not duplicate:
            deduped.append(cand)
        if len(deduped) >= max(1, int(cfg.get("max_candidates_per_frame", 10))):
            break

    return deduped


def _select_color_recovery_path(frame_candidates, width, height, cfg):
    """Viterbi-style single-object path through per-frame color proposals."""
    if not frame_candidates:
        return []

    missing_unary = float(cfg.get("missing_unary", -0.65))
    transition_motion_weight = float(cfg.get("transition_motion_weight", 1.30))
    transition_scale_weight = float(cfg.get("transition_scale_weight", 0.55))
    transition_aspect_weight = float(cfg.get("transition_aspect_weight", 0.25))
    missing_transition = float(cfg.get("missing_transition_penalty", 0.55))
    both_missing_transition = float(cfg.get("both_missing_transition_penalty", 0.12))
    max_motion_ratio = float(cfg.get("max_motion_ratio", 2.8))
    hard_motion_penalty = float(cfg.get("hard_motion_penalty", 2.5))

    state_lists = []
    back_arrays = []

    first_states = [None] + list(frame_candidates[0])
    first_scores = [missing_unary] + [float(c["score"]) for c in frame_candidates[0]]
    state_lists.append(first_states)
    back_arrays.append([-1] * len(first_states))

    prev_states = first_states
    prev_scores = first_scores

    for candidates in frame_candidates[1:]:
        curr_states = [None] + list(candidates)
        curr_scores = [-1e18] * len(curr_states)
        curr_back = [-1] * len(curr_states)

        for j, curr in enumerate(curr_states):
            unary = missing_unary if curr is None else float(curr["score"])
            for i, prev in enumerate(prev_states):
                if curr is None and prev is None:
                    transition = both_missing_transition
                elif curr is None or prev is None:
                    transition = missing_transition
                else:
                    pcx = 0.5 * (prev["x1"] + prev["x2"])
                    pcy = 0.5 * (prev["y1"] + prev["y2"])
                    ccx = 0.5 * (curr["x1"] + curr["x2"])
                    ccy = 0.5 * (curr["y1"] + curr["y2"])
                    distance = float(np.hypot(pcx - ccx, pcy - ccy))
                    ref_height = max(
                        35.0,
                        0.5
                        * (
                            (prev["y2"] - prev["y1"])
                            + (curr["y2"] - curr["y1"])
                        ),
                    )
                    motion_ratio = distance / ref_height
                    scale_delta = abs(
                        float(
                            np.log(
                                max(1.0, curr["box_area"])
                                / max(1.0, prev["box_area"])
                            )
                        )
                    )
                    aspect_delta = abs(float(curr["aspect"] - prev["aspect"]))
                    transition = (
                        transition_motion_weight * motion_ratio
                        + transition_scale_weight * scale_delta
                        + transition_aspect_weight * aspect_delta
                    )
                    if motion_ratio > max_motion_ratio:
                        transition += hard_motion_penalty

                value = prev_scores[i] + unary - transition
                if value > curr_scores[j]:
                    curr_scores[j] = value
                    curr_back[j] = i

        state_lists.append(curr_states)
        back_arrays.append(curr_back)
        prev_states = curr_states
        prev_scores = curr_scores

    best_state = int(np.argmax(np.asarray(prev_scores, dtype=np.float64)))
    path = [None] * len(frame_candidates)
    for frame_id in range(len(frame_candidates) - 1, -1, -1):
        path[frame_id] = state_lists[frame_id][best_state]
        if frame_id > 0:
            best_state = back_arrays[frame_id][best_state]

    return path


def _fill_color_recovery_gaps(path, max_gap):
    """Interpolate short missing runs so every useful frame gets a coarse box."""
    path = list(path)
    max_gap = max(0, int(max_gap))
    valid = [i for i, box in enumerate(path) if box is not None]
    if not valid:
        return path

    # Fill leading/trailing short gaps from the nearest valid proposal.
    first = valid[0]
    if first <= max_gap:
        for i in range(first):
            path[i] = dict(path[first])
    last = valid[-1]
    if len(path) - 1 - last <= max_gap:
        for i in range(last + 1, len(path)):
            path[i] = dict(path[last])

    valid = [i for i, box in enumerate(path) if box is not None]
    for left, right in zip(valid[:-1], valid[1:]):
        gap = right - left - 1
        if gap <= 0 or gap > max_gap:
            continue
        a = path[left]
        b = path[right]
        for k in range(1, gap + 1):
            t = k / float(gap + 1)
            interp = {}
            for key in ("x1", "y1", "x2", "y2"):
                interp[key] = int(round((1.0 - t) * a[key] + t * b[key]))
            bw = max(1, interp["x2"] - interp["x1"])
            bh = max(1, interp["y2"] - interp["y1"])
            interp.update(
                {
                    "aspect": bw / float(bh),
                    "box_area": float(bw * bh),
                    "score": float(min(a.get("score", 0.0), b.get("score", 0.0)) - 0.20),
                    "green_fill": float(0.5 * (a.get("green_fill", 0.0) + b.get("green_fill", 0.0))),
                    "interpolated": True,
                }
            )
            path[left + k] = interp

    return path


def _expand_color_recovery_box(box, width, height, cfg):
    x1, y1, x2, y2 = map(float, (box["x1"], box["y1"], box["x2"], box["y2"]))
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_x = float(cfg.get("pad_x", 0.06)) * bw
    pad_top = float(cfg.get("pad_top", 0.10)) * bh
    pad_bottom = float(cfg.get("pad_bottom", 0.04)) * bh
    return {
        "x1": max(0, int(np.floor(x1 - pad_x))),
        "y1": max(0, int(np.floor(y1 - pad_top))),
        "x2": min(int(width), int(np.ceil(x2 + pad_x))),
        "y2": min(int(height), int(np.ceil(y2 + pad_bottom))),
    }


def recover_single_target_with_color_geometry(
    video,
    masks_dir,
    preview_dir,
    width,
    height,
    total_frames,
    config=None,
):
    """Recover one green soda can without text grounding.

    The normal pipeline remains LocateAnything + SAM3.  This is a last-resort
    fallback for one-SKU capture videos where the target is clearly green but
    too small for SAM3 text grounding.  It builds a temporally-consistent green
    can box, writes a coarse one-instance mask, and lets the existing SAM3 image
    refinement stage turn that geometric box into a precise object mask.
    """
    cfg = dict(config or {})
    os.makedirs(masks_dir, exist_ok=True)
    if preview_dir:
        os.makedirs(preview_dir, exist_ok=True)

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for color recovery: {video}")

    frame_candidates = []
    frames_read = 0
    try:
        for fid in range(int(total_frames)):
            ok, frame = cap.read()
            if not ok:
                break
            frame_candidates.append(_color_recovery_candidates(frame, cfg))
            frames_read += 1
    finally:
        cap.release()

    if frames_read <= 0:
        return [[] for _ in range(int(total_frames))], {}, {
            "success": False,
            "reason": "no_frames",
        }

    while len(frame_candidates) < int(total_frames):
        frame_candidates.append([])

    path = _select_color_recovery_path(
        frame_candidates,
        int(width),
        int(height),
        cfg,
    )
    raw_detected = sum(box is not None for box in path)
    path = _fill_color_recovery_gaps(
        path,
        max_gap=int(cfg.get("interpolate_max_gap", 8)),
    )
    filled_detected = sum(box is not None for box in path)

    min_recovered_frames = max(
        1,
        int(cfg.get("min_recovered_frames", max(3, round(frames_read * 0.15)))),
    )
    if filled_detected < min_recovered_frames:
        # Still write empty machine-readable masks so downstream behavior is
        # deterministic and old masks cannot leak into this attempt.
        blank = np.zeros((int(height), int(width)), dtype=np.uint16)
        for fid in range(int(total_frames)):
            cv2.imwrite(os.path.join(masks_dir, f"{fid:06d}.png"), blank)
        return [[] for _ in range(int(total_frames))], {}, {
            "success": False,
            "reason": "insufficient_color_path",
            "raw_detected_frames": int(raw_detected),
            "recovered_frames": int(filled_detected),
            "min_recovered_frames": int(min_recovered_frames),
        }

    # Optional temporal median smoothing of the recovered rectangle coordinates.
    smooth_window = max(1, int(cfg.get("smooth_window", 5)))
    if smooth_window % 2 == 0:
        smooth_window += 1
    radius = smooth_window // 2
    smoothed = list(path)
    for fid, box in enumerate(path):
        if box is None:
            continue
        neighbors = [
            path[j]
            for j in range(max(0, fid - radius), min(len(path), fid + radius + 1))
            if path[j] is not None
        ]
        if len(neighbors) >= 2:
            new_box = dict(box)
            for key in ("x1", "y1", "x2", "y2"):
                new_box[key] = int(round(float(np.median([b[key] for b in neighbors]))))
            smoothed[fid] = new_box
    path = smoothed

    sam_frames = [[] for _ in range(int(total_frames))]
    instance_value = 1
    track_id = 0
    raw_uid = "color_recovery:0"

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot reopen video for color recovery: {video}")

    recovered_scores = []
    try:
        for fid in range(int(total_frames)):
            ok, frame = cap.read()
            if not ok:
                frame = None

            id_mask = np.zeros((int(height), int(width)), dtype=np.uint16)
            proposal = path[fid] if fid < len(path) else None
            if proposal is not None:
                box = _expand_color_recovery_box(
                    proposal,
                    int(width),
                    int(height),
                    cfg,
                )
                if box["x2"] > box["x1"] and box["y2"] > box["y1"]:
                    # A tight rectangle is deliberate: it is a geometric prompt,
                    # not the final segmentation.  The normal SAM3 image refine
                    # stage runs immediately afterwards and replaces it whenever
                    # the geometric prompt succeeds.
                    id_mask[
                        box["y1"] : box["y2"],
                        box["x1"] : box["x2"],
                    ] = instance_value
                    proposal_score = float(proposal.get("score", 0.0))
                    recovered_scores.append(proposal_score)
                    sam_frames[fid] = [
                        {
                            "raw_obj_id": 0,
                            "raw_uid": raw_uid,
                            "segment_id": -2,
                            "instance_value": instance_value,
                            "score": float(np.clip(proposal_score / 5.0, 0.0, 0.99)),
                            "track_id": track_id,
                            **box,
                        }
                    ]

                    if preview_dir and frame is not None:
                        preview = frame.copy()
                        cv2.rectangle(
                            preview,
                            (box["x1"], box["y1"]),
                            (box["x2"], box["y2"]),
                            (0, 255, 255),
                            2,
                        )
                        cv2.putText(
                            preview,
                            f"color-recovery score={proposal_score:.2f}",
                            (box["x1"], max(18, box["y1"] - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        cv2.imwrite(
                            os.path.join(preview_dir, f"{fid:06d}.jpg"),
                            preview,
                        )

            cv2.imwrite(
                os.path.join(masks_dir, f"{fid:06d}.png"),
                id_mask,
            )
    finally:
        cap.release()

    return sam_frames, {raw_uid: track_id}, {
        "success": True,
        "reason": "color_geometry_path",
        "raw_detected_frames": int(raw_detected),
        "recovered_frames": int(filled_detected),
        "total_frames": int(total_frames),
        "mean_score": float(np.mean(recovered_scores)) if recovered_scores else 0.0,
        "median_score": float(np.median(recovered_scores)) if recovered_scores else 0.0,
    }


def _rank_locate_seed(det):
    feat = det.get("detection_gate") or {}
    return (
        1 if det.get("verified", False) else 0,
        float(feat.get("gate_score", -1.0e6)),
        float(feat.get("green", 0.0)),
        float(det.get("verify_iou", 0.0)),
        float(det.get("locate_score") or 0.0),
        float((det.get("x2", 0) - det.get("x1", 0)) * (det.get("y2", 0) - det.get("y1", 0))),
    )


def _build_locate_box_track(
    locate_frames,
    total_frames,
    width,
    height,
    max_anchor_gap=25,
    max_edge_gap=20,
    smooth_window=3,
):
    """Interpolate a dense bbox path from LocateAnything keyframe detections."""
    anchors = []
    for key, dets in (locate_frames or {}).items():
        try:
            fid = int(key)
        except Exception:
            continue
        if not (0 <= fid < int(total_frames)) or not dets:
            continue
        det = max(dets, key=_rank_locate_seed)
        box = np.asarray(
            [det["x1"], det["y1"], det["x2"], det["y2"]],
            dtype=np.float32,
        )
        anchors.append((fid, box, det))

    anchors.sort(key=lambda x: x[0])
    if not anchors:
        return [None] * int(total_frames), {}, []

    # Collapse duplicate frame IDs deterministically.
    by_fid = {}
    for fid, box, det in anchors:
        old = by_fid.get(fid)
        if old is None or _rank_locate_seed(det) > _rank_locate_seed(old[1]):
            by_fid[fid] = (box, det)
    anchors = [(fid, *by_fid[fid]) for fid in sorted(by_fid)]

    anchor_ids = np.asarray([x[0] for x in anchors], dtype=np.float32)
    anchor_boxes = np.stack([x[1] for x in anchors], axis=0)
    dense = np.zeros((int(total_frames), 4), dtype=np.float32)
    xs = np.arange(int(total_frames), dtype=np.float32)
    for j in range(4):
        dense[:, j] = np.interp(xs, anchor_ids, anchor_boxes[:, j])

    # Optional tiny median smoothing suppresses one-keyframe VLM box jitter
    # without changing the semantic authority of LocateAnything.
    win = max(1, int(smooth_window))
    if win > 1 and len(dense) >= 3:
        if win % 2 == 0:
            win += 1
        radius = win // 2
        smoothed = dense.copy()
        for i in range(len(dense)):
            a = max(0, i - radius)
            b = min(len(dense), i + radius + 1)
            smoothed[i] = np.median(dense[a:b], axis=0)
        dense = smoothed

    valid = np.zeros((int(total_frames),), dtype=bool)
    ids = [x[0] for x in anchors]
    for i, fid in enumerate(ids):
        valid[fid] = True
        if i + 1 < len(ids):
            nxt = ids[i + 1]
            if nxt - fid <= max(1, int(max_anchor_gap)):
                valid[fid:nxt + 1] = True
    first = ids[0]
    last = ids[-1]
    valid[max(0, first - int(max_edge_gap)):first + 1] = True
    valid[last:min(int(total_frames), last + int(max_edge_gap) + 1)] = True

    out = []
    for fid in range(int(total_frames)):
        if not valid[fid]:
            out.append(None)
            continue
        x1, y1, x2, y2 = dense[fid]
        x1 = int(np.clip(round(float(x1)), 0, int(width) - 2))
        y1 = int(np.clip(round(float(y1)), 0, int(height) - 2))
        x2 = int(np.clip(round(float(x2)), x1 + 1, int(width) - 1))
        y2 = int(np.clip(round(float(y2)), y1 + 1, int(height) - 1))
        out.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2})

    anchor_map = {fid: det for fid, _, det in anchors}
    return out, anchor_map, anchors


def _box_to_crop_cxcywh(box, crop_box):
    cw = max(1.0, float(crop_box["x2"] - crop_box["x1"]))
    ch = max(1.0, float(crop_box["y2"] - crop_box["y1"]))
    x1 = float(box["x1"] - crop_box["x1"])
    y1 = float(box["y1"] - crop_box["y1"])
    x2 = float(box["x2"] - crop_box["x1"])
    y2 = float(box["y2"] - crop_box["y1"])
    cx = ((x1 + x2) * 0.5) / cw
    cy = ((y1 + y2) * 0.5) / ch
    bw = (x2 - x1) / cw
    bh = (y2 - y1) / ch
    return [
        float(np.clip(cx, 0.0, 1.0)),
        float(np.clip(cy, 0.0, 1.0)),
        float(np.clip(bw, 1e-6, 1.0)),
        float(np.clip(bh, 1e-6, 1.0)),
    ]


def _choose_box_prompt_mask(output, crop_h, crop_w, geometric_box, min_box_coverage=0.20):
    if output is None:
        return None, None
    masks = _to_numpy(output.get("masks", None))
    scores = _to_numpy(output.get("scores", None))
    if masks is None:
        return None, None
    masks = np.asarray(masks)
    if masks.size == 0:
        return None, None
    if masks.ndim == 4:
        masks = masks[:, 0]
    elif masks.ndim == 2:
        masks = masks[None, ...]
    scores = (
        np.asarray(scores).reshape(-1)
        if scores is not None
        else np.zeros((len(masks),), dtype=np.float32)
    )

    cx, cy, bw, bh = [float(x) for x in geometric_box]
    x1 = int(np.clip(round((cx - bw * 0.5) * crop_w), 0, crop_w - 1))
    y1 = int(np.clip(round((cy - bh * 0.5) * crop_h), 0, crop_h - 1))
    x2 = int(np.clip(round((cx + bw * 0.5) * crop_w), x1 + 1, crop_w))
    y2 = int(np.clip(round((cy + bh * 0.5) * crop_h), y1 + 1, crop_h))
    box_mask = np.zeros((crop_h, crop_w), dtype=bool)
    box_mask[y1:y2, x1:x2] = True
    box_area = max(1.0, float(box_mask.sum()))

    best = None
    for idx, raw in enumerate(masks):
        cand = np.asarray(raw, dtype=bool)
        if cand.shape != (crop_h, crop_w):
            cand = cv2.resize(
                cand.astype(np.uint8),
                (crop_w, crop_h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        cand = keep_component_overlapping(cand, box_mask)
        if not cand.any():
            continue
        inter = float(np.logical_and(cand, box_mask).sum())
        cand_area = max(1.0, float(cand.sum()))
        union = cand_area + box_area - inter
        iou = inter / max(1.0, union)
        box_coverage = inter / box_area
        area_ratio = cand_area / box_area
        if box_coverage < float(min_box_coverage):
            continue
        if area_ratio < 0.15 or area_ratio > 2.20:
            continue
        score = float(scores[idx]) if idx < len(scores) else 0.0
        quality = 1.8 * iou + 0.9 * box_coverage - 0.25 * abs(1.0 - area_ratio) + 0.15 * score
        if best is None or quality > best[0]:
            best = (quality, cand, score)
    if best is None:
        return None, None
    return best[1], best[2]


def run_sam3_from_locate_boxes(
    project_root,
    video,
    checkpoint,
    locate_frames,
    masks_dir,
    width,
    height,
    total_frames,
    class_prompt=None,
    crop_padding=0.18,
    confidence_threshold=0.20,
    resolution=1008,
    max_anchor_gap=25,
    max_edge_gap=20,
    smooth_window=3,
    min_box_coverage=0.20,
    use_text_prompt=False,
    fallback_to_box_mask=True,
    preview_dir=None,
    compile_model=False,
    min_free_vram_gb=5.0,
):
    """Segment every frame from LocateAnything boxes using SAM3 image prompts.

    LocateAnything is the *only* target discovery/identity stage here.  SAM3 is
    used as a geometry engine: each interpolated Locate HBB becomes a positive
    box prompt, and the resulting mask is converted downstream to an OBB.
    """
    boxes, anchor_map, anchors = _build_locate_box_track(
        locate_frames=locate_frames,
        total_frames=total_frames,
        width=width,
        height=height,
        max_anchor_gap=max_anchor_gap,
        max_edge_gap=max_edge_gap,
        smooth_window=smooth_window,
    )
    os.makedirs(masks_dir, exist_ok=True)
    if preview_dir:
        os.makedirs(preview_dir, exist_ok=True)

    if not anchors:
        print("[LOCATE->SAM3] no LocateAnything anchors; writing empty masks.")
        empty = np.zeros((height, width), dtype=np.uint16)
        for fid in range(int(total_frames)):
            cv2.imwrite(os.path.join(masks_dir, f"{fid:06d}.png"), empty)
        return [[] for _ in range(int(total_frames))], {}, {
            "anchors": 0,
            "segmented": 0,
            "box_fallback": 0,
            "missing": int(total_frames),
        }

    print(
        f"[LOCATE->SAM3] anchors={len(anchors)} first={anchors[0][0]} "
        f"last={anchors[-1][0]} max_gap={max_anchor_gap}"
    )

    build_model, Sam3Processor = load_sam_image_tools(project_root)
    checkpoint = resolve_sam_checkpoint(checkpoint)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[LOCATE->SAM3] Loading SAM3 image model on {device} ...")
    image_model = build_model(
        checkpoint_path=checkpoint,
        load_from_HF=False,
        device=device,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=compile_model,
    )
    processor = Sam3Processor(
        image_model,
        resolution=int(resolution),
        device=device,
        confidence_threshold=float(confidence_threshold),
    )

    try:
        if device == "cuda":
            amp_ctx_factory = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
        else:
            amp_ctx_factory = nullcontext
    except Exception:
        amp_ctx_factory = nullcontext

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot reopen video for Locate-driven SAM3: {video}")

    sam_frames = [[] for _ in range(int(total_frames))]
    segmented = 0
    fallback_count = 0
    missing = 0

    try:
        for fid in range(int(total_frames)):
            ok, frame = cap.read()
            if not ok:
                break
            box = boxes[fid] if fid < len(boxes) else None
            id_mask = np.zeros((height, width), dtype=np.uint16)
            obj = None
            source = "none"
            if box is not None:
                crop_box = expand_bbox(box, width, height, float(crop_padding))
                x1, y1 = crop_box["x1"], crop_box["y1"]
                x2, y2 = crop_box["x2"], crop_box["y2"]
                crop_bgr = frame[y1:y2, x1:x2]
                if crop_bgr.size:
                    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                    crop_pil = Image.fromarray(crop_rgb)
                    geom = _box_to_crop_cxcywh(box, crop_box)
                    chosen = None
                    score = None
                    try:
                        with amp_ctx_factory():
                            state = processor.set_image(crop_pil)
                            if use_text_prompt and class_prompt:
                                state = processor.set_text_prompt(
                                    state=state,
                                    prompt=str(class_prompt),
                                )
                            output = processor.add_geometric_prompt(
                                box=geom,
                                label=True,
                                state=state,
                            )
                        chosen, score = _choose_box_prompt_mask(
                            output,
                            crop_bgr.shape[0],
                            crop_bgr.shape[1],
                            geom,
                            min_box_coverage=min_box_coverage,
                        )
                    except Exception as exc:
                        print(f"\n[LOCATE->SAM3] frame={fid} box prompt failed: {exc}")

                    full_mask = None
                    if chosen is not None:
                        full_mask = np.zeros((height, width), dtype=bool)
                        full_mask[y1:y2, x1:x2] = chosen
                        source = "sam3_box"
                        segmented += 1
                    elif fallback_to_box_mask:
                        full_mask = np.zeros((height, width), dtype=bool)
                        full_mask[box["y1"]:box["y2"], box["x1"]:box["x2"]] = True
                        source = "locate_box_fallback"
                        fallback_count += 1

                    if full_mask is not None and full_mask.any():
                        id_mask[full_mask] = 1
                        mbox = mask_bbox(full_mask)
                        if mbox is not None:
                            obj = {
                                "raw_obj_id": 1,
                                "raw_uid": "locate_target",
                                "segment_id": 0,
                                "instance_value": 1,
                                "score": None if score is None else float(score),
                                "mask_source": source,
                                "locate_seeded": True,
                                "locate_anchor": bool(fid in anchor_map),
                                "locate_box": dict(box),
                                **mbox,
                            }
                if obj is None:
                    missing += 1
            else:
                missing += 1

            cv2.imwrite(os.path.join(masks_dir, f"{fid:06d}.png"), id_mask)
            if obj is not None:
                sam_frames[fid] = [obj]

            if preview_dir:
                preview = frame.copy()
                if box is not None:
                    cv2.rectangle(
                        preview,
                        (int(box["x1"]), int(box["y1"])),
                        (int(box["x2"]), int(box["y2"])),
                        (0, 165, 255),
                        2,
                    )
                    cv2.putText(
                        preview,
                        "Locate anchor" if fid in anchor_map else "Locate interp",
                        (int(box["x1"]), max(18, int(box["y1"]) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 165, 255),
                        2,
                        cv2.LINE_AA,
                    )
                if obj is not None:
                    contours, _ = cv2.findContours(
                        (id_mask > 0).astype(np.uint8),
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE,
                    )
                    cv2.drawContours(preview, contours, -1, (0, 255, 0), 2)
                    cv2.putText(
                        preview,
                        source,
                        (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.70,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
                cv2.imwrite(os.path.join(preview_dir, f"{fid:06d}.jpg"), preview)

            print(
                f"\r[LOCATE->SAM3] frame={fid + 1:06d}/{int(total_frames):06d} "
                f"source={source:20s}",
                end="",
                flush=True,
            )

            if device == "cuda" and (fid + 1) % 25 == 0:
                enforce_vram_guard(min_free_vram_gb, where=f"locate-driven frame {fid}")
    finally:
        cap.release()
        print()
        try:
            del processor
            del image_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    debug = {
        "anchors": len(anchors),
        "segmented": int(segmented),
        "box_fallback": int(fallback_count),
        "missing": int(missing),
    }
    print(
        f"[LOCATE->SAM3] done anchors={debug['anchors']} "
        f"sam3_masks={debug['segmented']} box_fallback={debug['box_fallback']} "
        f"missing={debug['missing']}"
    )
    return sam_frames, {"locate_target": 1}, debug

def run_sam3(
    project_root,
    video,
    sam_text,
    checkpoint,
    threshold,
    max_objects,
    use_fa3,
    compile_model,
    masks_dir,
    width,
    height,
    total_frames,
):
    """
    SAM3 (sam3.pt) full-video text-prompt segmentation + tracking.

    LocateAnything is used separately for semantic category labels.
    """
    build_sam3_predictor = load_sam_builder(project_root)
    checkpoint = resolve_sam_checkpoint(checkpoint)

    os.makedirs(masks_dir, exist_ok=True)

    print("[SAM3] Loading model ...")
    print(f"[SAM3] checkpoint = {checkpoint}")

    predictor = build_sam3_predictor(
        version="sam3",
        checkpoint_path=checkpoint,
        max_num_objects=max_objects,
        use_fa3=use_fa3,
        use_rope_real=True,
        compile=compile_model,
        warm_up=compile_model,
        async_loading_frames=True,
    )

    response = predictor.handle_request(
        {
            "type": "start_session",
            "resource_path": video,
        }
    )

    sid = response["session_id"]

    sam_frames = [[] for _ in range(total_frames)]
    raw_instance_value = {}
    next_value = 1

    def save_outputs(response_obj):
        nonlocal next_value

        if response_obj is None:
            return

        fid = int(response_obj["frame_index"])
        if not (0 <= fid < total_frames):
            return

        outputs = response_obj.get("outputs", {}) or {}

        obj_ids = _to_numpy(outputs.get("out_obj_ids", []))
        obj_ids = np.asarray(obj_ids, dtype=np.int64).reshape(-1)

        masks = _to_numpy(outputs.get("out_binary_masks", []))
        masks = np.asarray(masks)

        probs = _to_numpy(outputs.get("out_probs", None))
        probs = None if probs is None else np.asarray(probs).reshape(-1)

        id_mask = np.zeros((height, width), dtype=np.uint16)
        objects = []

        for i, raw_id in enumerate(obj_ids):
            if i >= len(masks):
                continue

            obj_id = int(raw_id)
            mask = normalize_mask(masks[i], width, height)

            if not mask.any():
                continue

            if obj_id not in raw_instance_value:
                if next_value >= 65535:
                    raise RuntimeError("Too many objects for uint16 instance masks")
                raw_instance_value[obj_id] = next_value
                next_value += 1

            value = raw_instance_value[obj_id]
            id_mask[mask] = value

            # Use mask-derived bbox for matching/stitching/JSON.
            # It is NOT drawn in the output video.
            box = mask_bbox(mask)
            if box is None:
                continue

            score = None
            if probs is not None and i < len(probs):
                score = float(probs[i])

            objects.append(
                {
                    "raw_obj_id": obj_id,
                    "raw_uid": str(obj_id),
                    "segment_id": 0,
                    "instance_value": value,
                    "score": score,
                    **box,
                }
            )

        cv2.imwrite(
            os.path.join(masks_dir, f"{fid:06d}.png"),
            id_mask,
        )

        sam_frames[fid] = objects

        print(
            f"\r[SAM3] frame={fid:06d}/{total_frames:06d} "
            f"objects={len(objects):03d}",
            end="",
            flush=True,
        )

    try:
        response = predictor.handle_request(
            {
                "type": "add_prompt",
                "session_id": sid,
                "frame_index": 0,
                "text": sam_text,
                "output_prob_thresh": threshold,
            }
        )

        save_outputs(response)

        request = {
            "type": "propagate_in_video",
            "session_id": sid,
            "propagation_direction": "forward",
            "start_frame_index": 0,
            "max_frame_num_to_track": total_frames,
            "output_prob_thresh": threshold,
        }

        for stream_response in predictor.handle_stream_request(request):
            save_outputs(stream_response)

    finally:
        print()
        try:
            predictor.handle_request(
                {
                    "type": "close_session",
                    "session_id": sid,
                }
            )
        except Exception:
            pass

    try:
        predictor.shutdown()
    except Exception:
        pass

    try:
        import torch
        del predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    empty = np.zeros((height, width), dtype=np.uint16)
    for fid in range(total_frames):
        path = os.path.join(masks_dir, f"{fid:06d}.png")
        if not os.path.exists(path):
            cv2.imwrite(path, empty)

    return sam_frames, raw_instance_value

def _iter_video_chunk_files(
    video,
    temp_dir,
    chunk_frames,
    overlap_frames,
    fps,
    width,
    height,
):
    """Create one temporary chunk at a time while scanning the source once.

    Only the overlap tail is retained in RAM.  The overlap is fed to the next
    SAM3 session as warm-up context, but its outputs are discarded so every
    global frame is emitted exactly once.
    """
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for chunking: {video}")

    os.makedirs(temp_dir, exist_ok=True)
    overlap_frames = max(0, min(int(overlap_frames), int(chunk_frames) - 1))
    tail = []
    next_global = 0
    chunk_idx = 0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    try:
        while True:
            chunk_path = os.path.join(temp_dir, f"sam_chunk_{chunk_idx:05d}.mp4")
            writer = cv2.VideoWriter(
                chunk_path,
                fourcc,
                float(fps),
                (int(width), int(height)),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Cannot create temporary SAM chunk: {chunk_path}")

            keep_local_start = len(tail)
            if tail:
                chunk_start = int(tail[0][0])
                for _, old_frame in tail:
                    writer.write(old_frame)
            else:
                chunk_start = int(next_global)

            rolling = deque(tail, maxlen=max(1, overlap_frames)) if overlap_frames > 0 else None
            local_count = keep_local_start
            new_count = 0
            last_global = chunk_start - 1

            try:
                while local_count < int(chunk_frames):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    gid = int(next_global)
                    next_global += 1
                    writer.write(frame)
                    local_count += 1
                    new_count += 1
                    last_global = gid
                    if rolling is not None:
                        rolling.append((gid, frame))
            finally:
                writer.release()

            if new_count <= 0:
                try:
                    os.remove(chunk_path)
                except OSError:
                    pass
                break

            if overlap_frames > 0 and rolling is not None:
                tail = list(rolling)
            else:
                tail = []

            meta = {
                "chunk_idx": int(chunk_idx),
                "path": chunk_path,
                "global_start": int(chunk_start),
                "global_end": int(last_global),
                "local_frames": int(local_count),
                "keep_local_start": int(keep_local_start),
                "keep_global_start": int(chunk_start + keep_local_start),
            }
            yield meta
            chunk_idx += 1
    finally:
        cap.release()

def _sam_chunk_manifest_signature(
    video,
    sam_text,
    checkpoint,
    threshold,
    max_objects,
    use_fa3,
    compile_model,
    chunk_frames,
    overlap_frames,
    width,
    height,
    total_frames,
):
    return {
        "video": _video_signature(video),
        "sam_text": str(sam_text),
        "checkpoint": os.path.abspath(checkpoint) if checkpoint else None,
        "threshold": float(threshold),
        "max_objects": int(max_objects),
        "use_fa3": bool(use_fa3),
        "compile_model": bool(compile_model),
        "chunk_frames": int(chunk_frames),
        "overlap_frames": int(overlap_frames),
        "width": int(width),
        "height": int(height),
        "total_frames": int(total_frames),
    }

def run_sam3_chunked(
    project_root,
    video,
    sam_text,
    checkpoint,
    threshold,
    max_objects,
    use_fa3,
    compile_model,
    masks_dir,
    width,
    height,
    total_frames,
    fps,
    chunk_frames,
    overlap_frames,
    state_dir,
    resume=True,
    min_available_ram_gb=8.0,
    min_free_vram_gb=5.0,
    vram_check_every=8,
    keep_temp_chunks=False,
):
    """Run the same SAM3 prompt/propagation logic in bounded-memory sessions.

    Only execution is chunked.  Returned ``sam_frames`` has the exact same data
    structure consumed by the existing stable-ID stitching, temporal voting,
    refinement, OBB and export stages.
    """
    build_sam3_predictor = load_sam_builder(project_root)
    checkpoint = resolve_sam_checkpoint(checkpoint)
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(state_dir, exist_ok=True)

    signature = _sam_chunk_manifest_signature(
        video=video,
        sam_text=sam_text,
        checkpoint=checkpoint,
        threshold=threshold,
        max_objects=max_objects,
        use_fa3=use_fa3,
        compile_model=compile_model,
        chunk_frames=chunk_frames,
        overlap_frames=overlap_frames,
        width=width,
        height=height,
        total_frames=total_frames,
    )
    manifest_path = os.path.join(state_dir, "manifest.json")
    manifest_ok = False
    if resume and os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                old_manifest = json.load(f)
            manifest_ok = old_manifest.get("signature") == signature
            if not manifest_ok:
                print("[SAM3-CHUNK] checkpoint signature changed; starting fresh.")
        except Exception:
            manifest_ok = False
    _atomic_json_dump(manifest_path, {"version": 1, "signature": signature})

    sam_frames = [[] for _ in range(total_frames)]
    raw_instance_value = {}
    next_global_instance_value = 1

    print("[SAM3] Chunked execution will reload the predictor per chunk for bounded VRAM.")
    print(f"[SAM3] checkpoint = {checkpoint}")
    predictor = None

    temp_root = tempfile.mkdtemp(prefix="sam3_chunks_", dir=state_dir)

    def load_state(state_path):
        with open(state_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        for key, objects in payload.get("frames", {}).items():
            gid = int(key)
            if 0 <= gid < total_frames:
                sam_frames[gid] = objects
        return int(payload.get("max_instance_value", 0))

    try:
        for meta in _iter_video_chunk_files(
            video=video,
            temp_dir=temp_root,
            chunk_frames=chunk_frames,
            overlap_frames=overlap_frames,
            fps=fps,
            width=width,
            height=height,
        ):
            chunk_idx = int(meta["chunk_idx"])
            chunk_path = meta["path"]
            state_path = os.path.join(state_dir, f"chunk_{chunk_idx:05d}.json")

            if manifest_ok and resume and os.path.isfile(state_path):
                try:
                    max_value = load_state(state_path)
                    next_global_instance_value = max(next_global_instance_value, max_value + 1)
                    print(
                        f"[SAM3-CHUNK] resume chunk={chunk_idx:03d} "
                        f"global={meta['keep_global_start']}..{meta['global_end']}"
                    )
                    if not keep_temp_chunks:
                        try:
                            os.remove(chunk_path)
                        except OSError:
                            pass
                    continue
                except Exception as exc:
                    print(f"[SAM3-CHUNK] bad state {state_path}: {exc}; recomputing.")

            enforce_ram_guard(min_available_ram_gb, where=f"before SAM chunk {chunk_idx}")
            available = available_ram_gb()
            if available is not None:
                print(
                    f"[SAM3-CHUNK] chunk={chunk_idx:03d} "
                    f"global={meta['global_start']}..{meta['global_end']} "
                    f"keep_from={meta['keep_global_start']} "
                    f"RAM_available={available:.1f} GiB"
                )
            else:
                print(
                    f"[SAM3-CHUNK] chunk={chunk_idx:03d} "
                    f"global={meta['global_start']}..{meta['global_end']} "
                    f"keep_from={meta['keep_global_start']}"
                )

            # SAM3 can retain substantial CUDA state after a video session.
            # Rebuild per chunk so VRAM usage cannot grow across a long video.
            _cuda_cleanup()
            _cuda_mem_line(f"SAM3-CHUNK-{chunk_idx:03d}-PRELOAD")
            enforce_vram_guard(min_free_vram_gb, where=f"before SAM3 chunk {chunk_idx} model load")
            print(f"[SAM3] loading predictor for chunk={chunk_idx:03d} ...")
            predictor = build_sam3_predictor(
                version="sam3",
                checkpoint_path=checkpoint,
                max_num_objects=max_objects,
                use_fa3=use_fa3,
                use_rope_real=True,
                compile=compile_model,
                warm_up=compile_model,
                async_loading_frames=True,
            )
            _cuda_mem_line(f"SAM3-CHUNK-{chunk_idx:03d}-LOADED")
            enforce_vram_guard(min_free_vram_gb, where=f"after SAM3 chunk {chunk_idx} model load")
            response = predictor.handle_request(
                {"type": "start_session", "resource_path": chunk_path}
            )
            sid = response["session_id"]
            local_value_by_raw = {}
            chunk_saved = {}

            def save_chunk_output(response_obj):
                nonlocal next_global_instance_value
                if response_obj is None:
                    return
                local_fid = int(response_obj["frame_index"])
                if local_fid < int(meta["keep_local_start"]):
                    return
                global_fid = int(meta["global_start"]) + local_fid
                if not (0 <= global_fid < total_frames):
                    return

                outputs = response_obj.get("outputs", {}) or {}
                obj_ids = np.asarray(
                    _to_numpy(outputs.get("out_obj_ids", [])),
                    dtype=np.int64,
                ).reshape(-1)
                masks = np.asarray(_to_numpy(outputs.get("out_binary_masks", [])))
                probs = _to_numpy(outputs.get("out_probs", None))
                probs = None if probs is None else np.asarray(probs).reshape(-1)

                id_mask = np.zeros((height, width), dtype=np.uint16)
                objects = []
                for i, raw_id in enumerate(obj_ids):
                    if i >= len(masks):
                        continue
                    obj_id = int(raw_id)
                    mask = normalize_mask(masks[i], width, height)
                    if not mask.any():
                        continue
                    if obj_id not in local_value_by_raw:
                        if next_global_instance_value >= 65535:
                            raise RuntimeError("Too many objects for uint16 instance masks")
                        local_value_by_raw[obj_id] = next_global_instance_value
                        next_global_instance_value += 1
                    value = int(local_value_by_raw[obj_id])
                    id_mask[mask] = value
                    box = mask_bbox(mask)
                    if box is None:
                        continue
                    score = None
                    if probs is not None and i < len(probs):
                        score = float(probs[i])
                    raw_uid = f"chunk{chunk_idx}:{obj_id}"
                    raw_instance_value[raw_uid] = value
                    objects.append(
                        {
                            "raw_obj_id": obj_id,
                            "raw_uid": raw_uid,
                            "segment_id": chunk_idx,
                            "instance_value": value,
                            "score": score,
                            **box,
                        }
                    )

                cv2.imwrite(
                    os.path.join(masks_dir, f"{global_fid:06d}.png"),
                    id_mask,
                )
                sam_frames[global_fid] = objects
                chunk_saved[str(global_fid)] = objects

                if global_fid % 10 == 0:
                    enforce_ram_guard(
                        min_available_ram_gb,
                        where=f"SAM chunk {chunk_idx} frame {global_fid}",
                    )
                if int(vram_check_every) > 0 and local_fid % int(vram_check_every) == 0:
                    enforce_vram_guard(
                        min_free_vram_gb,
                        where=f"SAM chunk {chunk_idx} local frame {local_fid}",
                    )
                print(
                    f"\r[SAM3] chunk={chunk_idx:03d} "
                    f"frame={global_fid:06d}/{total_frames:06d} "
                    f"objects={len(objects):03d}",
                    end="",
                    flush=True,
                )

            try:
                first_response = predictor.handle_request(
                    {
                        "type": "add_prompt",
                        "session_id": sid,
                        "frame_index": 0,
                        "text": sam_text,
                        "output_prob_thresh": threshold,
                    }
                )
                save_chunk_output(first_response)
                request = {
                    "type": "propagate_in_video",
                    "session_id": sid,
                    "propagation_direction": "forward",
                    "start_frame_index": 0,
                    "max_frame_num_to_track": int(meta["local_frames"]),
                    "output_prob_thresh": threshold,
                }
                for stream_response in predictor.handle_stream_request(request):
                    save_chunk_output(stream_response)
            finally:
                print()
                try:
                    if predictor is not None:
                        predictor.handle_request(
                            {"type": "close_session", "session_id": sid}
                        )
                except Exception:
                    pass
                try:
                    if predictor is not None:
                        predictor.shutdown()
                except Exception:
                    pass
                predictor = None
                _cuda_cleanup()
                _cuda_mem_line(f"SAM3-CHUNK-{chunk_idx:03d}-RELEASE")

            _atomic_json_dump(
                state_path,
                {
                    "chunk_idx": chunk_idx,
                    "meta": meta,
                    "frames": chunk_saved,
                    "max_instance_value": int(next_global_instance_value - 1),
                },
            )
            if not keep_temp_chunks:
                try:
                    os.remove(chunk_path)
                except OSError:
                    pass

    finally:
        try:
            if predictor is not None:
                predictor.shutdown()
        except Exception:
            pass
        predictor = None
        _cuda_cleanup()
        if not keep_temp_chunks:
            shutil.rmtree(temp_root, ignore_errors=True)

    empty = np.zeros((height, width), dtype=np.uint16)
    for fid in range(total_frames):
        path = os.path.join(masks_dir, f"{fid:06d}.png")
        if not os.path.exists(path):
            cv2.imwrite(path, empty)

    return sam_frames, raw_instance_value
