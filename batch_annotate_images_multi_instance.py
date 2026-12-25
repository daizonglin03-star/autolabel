#!/usr/bin/env python3
"""Image-native auto annotation following the validated static_6_11 video logic.

Primary idea (single-image adaptation of the old video pipeline):

    image
      -> one closed-set multi-class LocateAnything query
      -> per-class recovery until the configured instance-count target is met
      -> tiled recovery only for classes still below that instance target
      -> SAM3 Image with Locate HBB as geometric prompt
      -> mask-isolated appearance sanity / semantic correction
      -> mask -> OBB
      -> optional 4-corner Pose
      -> X-AnyLabeling JSON

Unlike the previous image script, this file does NOT run every SKU on every tile.
That is intentionally avoided because it is slow and causes forced single-class
false positives.  The primary semantic decision comes from one closed-set
multi-class LocateAnything pass, matching the spirit of the old v6/v1.4 video
pipeline.  Single-class and tiled Locate are recovery only.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from video_obb_pipeline.annotation import (
    annotation_keypoints,
    make_xany_point_shape,
    make_xany_rotation_shape,
    mask_to_rotation_box,
    write_xanylabeling_json,
)
from video_obb_pipeline.config import (
    DEFAULT_LOCATE_CHECKPOINT,
    DEFAULT_LOCATE_CONFIG,
    DEFAULT_PROJECT_ROOT,
    DEFAULT_SAM_CHECKPOINT,
    DEFAULT_XANY_SERVER_ROOT,
)
from video_obb_pipeline.geometry import bbox_iou
from video_obb_pipeline.locate import (
    _box1000_to_xyxy,
    _detection_gate_config,
    _map_raw_label_to_cfg,
    _passes_detection_gate,
    _tile_windows,
    deduplicate,
    load_locate_worker,
    locate_batch,
)
from video_obb_pipeline.runtime import release_locate_worker, resolve_sam_checkpoint
from video_obb_pipeline.sam3 import _choose_box_prompt_mask, load_sam_image_tools
from video_obb_pipeline.semantics import (
    _v6_profile_color_features,
    evaluate_catalog_appearance_rule,
)
from video_obb_pipeline.sku_config import class_pose_enabled, load_sku_config


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Image auto annotation: closed-set LocateAnything -> missing-class "
            "recovery -> SAM3 Image -> appearance sanity -> OBB/Pose"
        )
    )
    p.add_argument("--input-dir", required=True)
    p.add_argument("--sku-config", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--batch-size", type=int, default=8,
                   help="Batch size for the primary multi-class Locate pass")
    p.add_argument("--nms-iou", type=float, default=0.60)
    p.add_argument("--candidate-iou", type=float, default=None,
                   help="IoU used to collect overlapping semantic candidates")
    p.add_argument("--disable-recovery", action="store_true",
                   help="Disable missing-class full-frame and tiled recovery")
    p.add_argument("--disable-tile-recovery", action="store_true")

    p.add_argument("--project-root", default=DEFAULT_PROJECT_ROOT)
    p.add_argument("--xany-server-root", default=DEFAULT_XANY_SERVER_ROOT)
    p.add_argument("--locate-config", default=DEFAULT_LOCATE_CONFIG)
    p.add_argument("--locate-checkpoint", default=DEFAULT_LOCATE_CHECKPOINT)
    p.add_argument("--locate-device", default=None)
    p.add_argument("--locate-dtype", default=None)
    p.add_argument("--disable-locate-native-batch", action="store_true")
    p.add_argument("--locate-attn", default="sdpa")
    p.add_argument("--locate-vision-attn", default="sdpa")
    p.add_argument("--locate-scheduler", default="pipeline")
    p.add_argument("--locate-group-size", type=int, default=0)
    p.add_argument("--locate-max-new-tokens", type=int, default=512)

    p.add_argument("--sam-checkpoint", default=DEFAULT_SAM_CHECKPOINT)
    p.add_argument("--sam-resolution", type=int, default=None)
    p.add_argument("--sam-confidence", type=float, default=None)
    p.add_argument("--sam-crop-padding", type=float, default=None)
    p.add_argument("--sam-min-box-coverage", type=float, default=None)
    p.add_argument("--sam-compile", action="store_true")

    p.add_argument("--force", action="store_true")
    p.add_argument("--reuse-locate-cache", action="store_true",
                   help="Reuse output/cache/locate_results.json if it exists")
    p.add_argument("--no-preview", action="store_true")
    return p.parse_args()


def list_images(root: str, recursive: bool):
    root_p = Path(root)
    if not root_p.is_dir():
        raise FileNotFoundError(root)
    it = root_p.rglob("*") if recursive else root_p.glob("*")
    out = [p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    out.sort(key=lambda p: str(p).lower())
    if not out:
        raise RuntimeError(f"No images found in: {root}")
    return out


def load_raw_yaml(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("SKU YAML root must be a mapping")
    return data


def cfg_by_label(classes):
    return {str(c["label"]): c for c in classes}


def expand_xyxy(box, width, height, padding):
    x1, y1, x2, y2 = [float(box[k]) for k in ("x1", "y1", "x2", "y2")]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    return {
        "x1": max(0, int(np.floor(x1 - bw * padding))),
        "y1": max(0, int(np.floor(y1 - bh * padding))),
        "x2": min(width, int(np.ceil(x2 + bw * padding))),
        "y2": min(height, int(np.ceil(y2 + bh * padding))),
    }


def box_to_crop_cxcywh(box, crop):
    cw = max(1.0, float(crop["x2"] - crop["x1"]))
    ch = max(1.0, float(crop["y2"] - crop["y1"]))
    x1 = float(box["x1"] - crop["x1"])
    y1 = float(box["y1"] - crop["y1"])
    x2 = float(box["x2"] - crop["x1"])
    y2 = float(box["y2"] - crop["y1"])
    return [
        float(np.clip(((x1 + x2) * 0.5) / cw, 0.0, 1.0)),
        float(np.clip(((y1 + y2) * 0.5) / ch, 0.0, 1.0)),
        float(np.clip((x2 - x1) / cw, 1e-6, 1.0)),
        float(np.clip((y2 - y1) / ch, 1e-6, 1.0)),
    ]


def rectangle_mask(height, width, box):
    mask = np.zeros((height, width), dtype=bool)
    x1 = max(0, min(width - 1, int(round(box["x1"]))))
    y1 = max(0, min(height - 1, int(round(box["y1"]))))
    x2 = max(x1 + 1, min(width, int(round(box["x2"]))))
    y2 = max(y1 + 1, min(height, int(round(box["y2"]))))
    mask[y1:y2, x1:x2] = True
    return mask


def _det_rank(det):
    feat = det.get("detection_gate") or {}
    score = det.get("locate_score")
    score = 0.0 if score is None else float(score)
    return (
        1 if det.get("verified", False) else 0,
        float(feat.get("gate_score", 0.0)),
        score,
        float(det.get("priority", 0)),
        float((det["x2"] - det["x1"]) * (det["y2"] - det["y1"])),
    )


def attach_candidate_labels(dets, iou_threshold=0.35):
    """Preserve closed-set ambiguity before NMS, like track candidate_labels."""
    for det in dets:
        labels = {str(det.get("label", ""))}
        for other in dets:
            if other is det:
                continue
            if bbox_iou(det, other) >= float(iou_threshold):
                labels.add(str(other.get("label", "")))
        labels.discard("")
        det["candidate_labels"] = sorted(labels)
    return dets


def apply_per_class_limits(dets, classes):
    class_map = cfg_by_label(classes)
    grouped = defaultdict(list)
    for d in dets:
        grouped[str(d.get("label", ""))].append(d)

    out = []
    for label, rows in grouped.items():
        cfg = class_map.get(label, {})
        gate = _detection_gate_config(cfg)
        limit = int((gate or {}).get("max_detections_per_frame", 0) or 0)
        rows = sorted(rows, key=_det_rank, reverse=True)
        if limit > 0:
            rows = rows[:limit]
        out.extend(rows)
    out.sort(key=lambda x: (x["y1"], x["x1"], str(x.get("label", ""))))
    return out


def parse_multiclass_result(result, frame, classes):
    """Parse ONE closed-set multi-class LocateAnything result."""
    h, w = frame.shape[:2]
    out = []
    if not isinstance(result, dict):
        return out
    for item in result.get("detections", []) or []:
        cfg = _map_raw_label_to_cfg(item.get("label"), classes)
        if cfg is None:
            continue
        box = _box1000_to_xyxy(item.get("box_1000"), w, h)
        if box is None:
            continue
        keep, gate_feat = _passes_detection_gate(frame, box, cfg)
        if not keep:
            continue
        box.update(
            label=cfg["label"],
            display=cfg["display"],
            prompt=cfg["prompt"],
            priority=cfg.get("priority", 0),
            locate_score=item.get("score"),
            verified=True,
            verify_iou=1.0,
            locate_source="multiclass",
        )
        if gate_feat is not None:
            box["detection_gate"] = gate_feat
        out.append(box)
    return out


def locate_multiclass_batch(worker, frames, classes):
    images = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    prompts = [cfg["prompt"] for cfg in classes]
    results = worker.detect_batch(
        [(img, prompts) for img in images],
        verbose=False,
        generation_mode="hybrid",
    )
    return [parse_multiclass_result(r, f, classes) for r, f in zip(results, frames)]


def merge_detections(base, extra, classes, nms_iou, candidate_iou):
    rows = [dict(x) for x in (list(base) + list(extra))]
    if not rows:
        return []
    attach_candidate_labels(rows, candidate_iou)
    rows = deduplicate(rows, nms_iou)
    rows = apply_per_class_limits(rows, classes)
    return rows


def recover_full_frame(worker, frame, cfg, nms_iou):
    rows = locate_batch(
        worker=worker,
        frames=[frame],
        class_config=[cfg],
        nms_iou=nms_iou,
        semantic_verify=False,
        semantic_verify_iou=0.35,
    )[0]
    for d in rows:
        d["locate_source"] = "single_class_recovery"
    return rows


def recover_tiles(worker, frame, cfg, tile_cfg, nms_iou):
    """Tile only ONE still-missing SKU on ONE image."""
    if not isinstance(tile_cfg, dict) or not bool(tile_cfg.get("enabled", False)):
        return []

    h, w = frame.shape[:2]
    tile_w = max(160, int(tile_cfg.get("tile_width", 384)))
    tile_h = max(160, int(tile_cfg.get("tile_height", 384)))
    overlap = float(tile_cfg.get("overlap", 0.25))
    batch_size = max(1, int(tile_cfg.get("batch_size", 8)))
    reject_clipped = bool(tile_cfg.get("reject_clipped", True))
    edge_tol = max(1, int(tile_cfg.get("edge_tolerance_px", 3)))

    crops = []
    metas = []
    for x1, y1, x2, y2 in _tile_windows(w, h, tile_w, tile_h, overlap):
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        crops.append(crop)
        metas.append((x1, y1, x2, y2))

    mapped = []
    for start in range(0, len(crops), batch_size):
        part = crops[start:start + batch_size]
        part_meta = metas[start:start + batch_size]
        results = locate_batch(
            worker=worker,
            frames=part,
            class_config=[cfg],
            nms_iou=nms_iou,
            semantic_verify=False,
            semantic_verify_iou=0.35,
        )
        for dets, crop, meta in zip(results, part, part_meta):
            ox, oy, tx2, ty2 = meta
            ch, cw = crop.shape[:2]
            for det in dets:
                if reject_clipped:
                    clipped_left = det["x1"] <= edge_tol and ox > 0
                    clipped_top = det["y1"] <= edge_tol and oy > 0
                    clipped_right = det["x2"] >= cw - 1 - edge_tol and tx2 < w
                    clipped_bottom = det["y2"] >= ch - 1 - edge_tol and ty2 < h
                    if clipped_left or clipped_top or clipped_right or clipped_bottom:
                        continue
                d = dict(det)
                d["x1"] = int(np.clip(int(det["x1"]) + ox, 0, w - 1))
                d["y1"] = int(np.clip(int(det["y1"]) + oy, 0, h - 1))
                d["x2"] = int(np.clip(int(det["x2"]) + ox, 0, w))
                d["y2"] = int(np.clip(int(det["y2"]) + oy, 0, h))
                if d["x2"] <= d["x1"] or d["y2"] <= d["y1"]:
                    continue
                d["locate_source"] = "tile_recovery"
                d["tile_xyxy"] = [int(ox), int(oy), int(tx2), int(ty2)]
                mapped.append(d)
    return deduplicate(mapped, nms_iou)


def present_labels(dets):
    return {str(d.get("label", "")) for d in dets if str(d.get("label", ""))}


def label_counts(dets):
    return Counter(str(d.get("label", "")) for d in dets if str(d.get("label", "")))


def labels_below_minimum(dets, expected_labels, min_instances_per_class):
    counts = label_counts(dets)
    need = []
    for label in expected_labels:
        target = max(1, int(min_instances_per_class.get(label, 1)))
        if int(counts.get(label, 0)) < target:
            need.append(label)
    return need, counts


def apply_mask_appearance_sanity(frame, det, mask, classes, appearance_cfg, strict=True):
    """Single-image counterpart of the old mask-isolated track sanity stage."""
    if not appearance_cfg or not bool(appearance_cfg.get("enabled", False)):
        return str(det.get("label")), None, "disabled"

    rules = list(appearance_cfg.get("rules", []) or [])
    if not rules:
        return str(det.get("label")), None, "no_rules"

    feat = _v6_profile_color_features(frame, det, instance_mask=mask)
    if feat is None:
        return (None if strict else str(det.get("label"))), None, "no_features"

    current = str(det.get("label", ""))
    candidates = set(det.get("candidate_labels") or [current])
    candidates.add(current)

    matched = []
    for rule in rules:
        if evaluate_catalog_appearance_rule(rule, feat, candidates):
            matched.append(str(rule["target"]))

    if current in matched:
        return current, feat, "confirmed"
    if len(set(matched)) == 1:
        return matched[0], feat, "corrected"
    if strict:
        return None, feat, "rejected"
    return current, feat, "unconfirmed"


def draw_locate_debug(frame, dets, class_map):
    out = frame.copy()
    for det in dets:
        label = str(det.get("label", ""))
        cfg = class_map.get(label, {})
        color = tuple(int(x) for x in cfg.get("color_bgr", (0, 200, 255)))
        p1 = (int(det["x1"]), int(det["y1"]))
        p2 = (int(det["x2"]), int(det["y2"]))
        cv2.rectangle(out, p1, p2, color, 2)
        src = str(det.get("locate_source", "locate"))
        txt = f"{label} [{src}]"
        cv2.putText(out, txt, (p1[0], max(18, p1[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    return out


def draw_preview(frame, objects):
    out = frame.copy()
    for obj in objects:
        color = tuple(int(x) for x in obj["color_bgr"])
        pts = np.asarray(obj["rotation_box"]["points"], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, color, 2, cv2.LINE_AA)
        p0 = tuple(np.asarray(obj["rotation_box"]["points"][0], dtype=int))
        cv2.putText(out, obj["label"], (p0[0], max(18, p0[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
        for _, pt in obj.get("keypoints", {}).items():
            cv2.circle(out, (int(round(pt[0])), int(round(pt[1]))),
                       4, color, -1, cv2.LINE_AA)
    return out


def main():
    args = parse_args()
    images = list_images(args.input_dir, args.recursive)
    sku = load_sku_config(args.sku_config)
    raw_yaml = load_raw_yaml(args.sku_config)

    classes = sku["classes"]
    class_map = cfg_by_label(classes)
    pipeline = sku.get("pipeline") or {}
    appearance_cfg = sku.get("appearance_sanity") or {}
    tile_cfg = pipeline.get("locate_tiling") or {}
    sam_cfg = pipeline.get("locate_driven_sam") or {}
    image_cfg = raw_yaml.get("image_pipeline") or {}
    if not isinstance(image_cfg, dict):
        image_cfg = {}

    expected_labels = image_cfg.get("expected_labels") or []
    expected_labels = [str(x) for x in expected_labels if str(x) in class_map]
    if not expected_labels:
        expected_labels = [str(c["label"]) for c in classes]

    candidate_iou = float(
        args.candidate_iou
        if args.candidate_iou is not None
        else image_cfg.get("candidate_iou", 0.35)
    )
    strict_appearance = bool(image_cfg.get("strict_appearance_reject", True))
    allow_appearance_correction = bool(image_cfg.get("allow_appearance_correction", False))
    recovery_enabled = bool(image_cfg.get("missing_class_recovery", True)) and not args.disable_recovery
    tile_recovery_enabled = bool(image_cfg.get("tile_recovery", True)) and not args.disable_tile_recovery

    # Multi-instance global-view mode: the old script only checked whether a
    # class was present at least once. That is insufficient when the same SKU
    # appears on several shelf levels. The YAML can now declare the minimum
    # number of instances we should actively search for. Recovery never forces
    # output: all candidates must still pass detection gates, SAM3 and the final
    # mask-isolated appearance sanity stage.
    raw_min_instances = image_cfg.get("min_instances_per_class") or {}
    if not isinstance(raw_min_instances, dict):
        raise ValueError("image_pipeline.min_instances_per_class must be a mapping")
    min_instances_per_class = {
        label: max(1, int(raw_min_instances.get(label, 1)))
        for label in expected_labels
    }

    out_root = Path(args.output_dir)
    dataset_dir = out_root / "dataset"
    preview_dir = out_root / "preview"
    locate_debug_dir = out_root / "locate_debug"
    mask_dir = out_root / "masks"
    cache_dir = out_root / "cache"
    for d in (dataset_dir, locate_debug_dir, mask_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    if not args.no_preview:
        preview_dir.mkdir(parents=True, exist_ok=True)

    locate_cache_path = cache_dir / "locate_results.json"
    locate_results = {}
    if args.reuse_locate_cache and locate_cache_path.is_file():
        with open(locate_cache_path, "r", encoding="utf-8") as f:
            locate_results = json.load(f)
        print(f"[LOCATE] reused cache: {locate_cache_path}")

    missing_paths = [p for p in images if str(p) not in locate_results]
    if missing_paths:
        LocateAnythingWorker = load_locate_worker(
            xany_server_root=args.xany_server_root,
            locate_config=args.locate_config,
        )
        print(f"[LOCATE] loading model for {len(missing_paths)} uncached image(s) ...")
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

        try:
            for start in range(0, len(missing_paths), max(1, args.batch_size)):
                batch_paths = missing_paths[start:start + max(1, args.batch_size)]
                frames, valid_paths = [], []
                for p in batch_paths:
                    frame = cv2.imread(str(p), cv2.IMREAD_COLOR)
                    if frame is None:
                        print(f"[WARN] cannot read: {p}")
                        continue
                    frames.append(frame)
                    valid_paths.append(p)
                if not frames:
                    continue

                # ----------------------------------------------------------
                # A. ONE closed-set multi-class query per image.
                # ----------------------------------------------------------
                batch_dets = locate_multiclass_batch(worker, frames, classes)

                for p, frame, dets in zip(valid_paths, frames, batch_dets):
                    dets = merge_detections([], dets, classes, args.nms_iou, candidate_iou)
                    need_recovery, counts = labels_below_minimum(
                        dets, expected_labels, min_instances_per_class
                    )
                    print(
                        f"[LOCATE-MULTI] {p.name}: det={len(dets)} "
                        f"labels={dict(counts)} need_recovery={need_recovery} "
                        f"targets={min_instances_per_class}"
                    )

                    # ------------------------------------------------------
                    # B. Full-frame recovery for classes that have fewer
                    #    instances than the requested global-view minimum.
                    #    This is the key difference from the previous script,
                    #    which stopped as soon as it found ONE instance.
                    # ------------------------------------------------------
                    if recovery_enabled and need_recovery:
                        for label in list(need_recovery):
                            rows = recover_full_frame(
                                worker, frame, class_map[label], float(args.nms_iou)
                            )
                            if rows:
                                dets = merge_detections(
                                    dets, rows, classes, args.nms_iou, candidate_iou
                                )
                        need_recovery, counts = labels_below_minimum(
                            dets, expected_labels, min_instances_per_class
                        )

                    # ------------------------------------------------------
                    # C. Tiled recovery only for classes that are STILL below
                    #    their requested instance count after the full-frame
                    #    single-class recovery. This recovers small/far shelf
                    #    instances without running every SKU on every tile.
                    # ------------------------------------------------------
                    if recovery_enabled and tile_recovery_enabled and need_recovery:
                        for label in list(need_recovery):
                            rows = recover_tiles(
                                worker, frame, class_map[label], tile_cfg, float(args.nms_iou)
                            )
                            if rows:
                                dets = merge_detections(
                                    dets, rows, classes, args.nms_iou, candidate_iou
                                )
                        need_recovery, counts = labels_below_minimum(
                            dets, expected_labels, min_instances_per_class
                        )

                    locate_results[str(p)] = dets
                    cv2.imwrite(
                        str(locate_debug_dir / p.name),
                        draw_locate_debug(frame, dets, class_map),
                    )
                    print(
                        f"[LOCATE-FINAL] {p.name}: det={len(dets)} "
                        f"labels={dict(label_counts(dets))} "
                        f"still_below_target={need_recovery}"
                    )

                with open(locate_cache_path, "w", encoding="utf-8") as f:
                    json.dump(locate_results, f, ensure_ascii=False, indent=2)
        finally:
            release_locate_worker(worker)
            del worker
            gc.collect()

    # ----------------------------------------------------------------------
    # Stage 2: SAM3 Image segmentation -> mask-isolated sanity -> OBB/Pose.
    # ----------------------------------------------------------------------
    build_sam3_image_model, Sam3Processor = load_sam_image_tools(args.project_root)
    checkpoint = resolve_sam_checkpoint(args.sam_checkpoint)

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SAM3-IMAGE] loading on {device} ...")
    image_model = build_sam3_image_model(
        checkpoint_path=checkpoint,
        load_from_HF=False,
        device=device,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=bool(args.sam_compile),
    )

    resolution = int(
        args.sam_resolution if args.sam_resolution is not None
        else sam_cfg.get("resolution", 1008)
    )
    confidence = float(
        args.sam_confidence if args.sam_confidence is not None
        else sam_cfg.get("confidence_threshold", 0.16)
    )
    crop_padding = float(
        args.sam_crop_padding if args.sam_crop_padding is not None
        else sam_cfg.get("crop_padding", 0.18)
    )
    min_box_coverage = float(
        args.sam_min_box_coverage if args.sam_min_box_coverage is not None
        else sam_cfg.get("min_box_coverage", 0.14)
    )
    fallback_to_box = bool(sam_cfg.get("fallback_to_box_mask", False))

    processor = Sam3Processor(
        image_model,
        resolution=resolution,
        device=device,
        confidence_threshold=confidence,
    )

    def amp_context():
        if device == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    total_objects = 0
    total_shapes = 0
    empty_images = 0
    rejected_by_appearance = 0
    corrected_by_appearance = 0

    try:
        for idx, p in enumerate(images, 1):
            json_out = dataset_dir / f"{p.stem}.json"
            img_out = dataset_dir / p.name
            if json_out.exists() and not args.force:
                print(f"[SKIP] {p.name} (JSON exists; use --force to overwrite)")
                continue

            frame = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            h, w = frame.shape[:2]
            dets = list(locate_results.get(str(p), []))
            shapes = []
            preview_objects = []
            id_mask = np.zeros((h, w), dtype=np.uint16)

            kept_index = 0
            for det in dets:
                label = str(det.get("label", ""))
                cfg = class_map.get(label)
                if cfg is None:
                    continue

                crop = expand_xyxy(det, w, h, crop_padding)
                x1, y1, x2, y2 = crop["x1"], crop["y1"], crop["x2"], crop["y2"]
                if x2 - x1 < 8 or y2 - y1 < 8:
                    continue

                crop_bgr = frame[y1:y2, x1:x2]
                crop_pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
                geometric_box = box_to_crop_cxcywh(det, crop)

                refined = None
                sam_score = None
                try:
                    with amp_context():
                        state = processor.set_image(crop_pil)
                        output = processor.add_geometric_prompt(
                            box=geometric_box,
                            label=True,
                            state=state,
                        )
                    refined_crop, sam_score = _choose_box_prompt_mask(
                        output,
                        crop_h=y2 - y1,
                        crop_w=x2 - x1,
                        geometric_box=geometric_box,
                        min_box_coverage=min_box_coverage,
                    )
                    if refined_crop is not None:
                        refined = np.zeros((h, w), dtype=bool)
                        refined[y1:y2, x1:x2] = refined_crop
                except Exception as exc:
                    print(f"[SAM3-IMAGE] {p.name} {label} failed: {exc}")

                if refined is None:
                    if not fallback_to_box:
                        continue
                    refined = rectangle_mask(h, w, det)

                # ----------------------------------------------------------
                # Original-style mask-isolated appearance sanity.
                # ----------------------------------------------------------
                final_label, appearance_feat, appearance_status = apply_mask_appearance_sanity(
                    frame=frame,
                    det=det,
                    mask=refined,
                    classes=classes,
                    appearance_cfg=appearance_cfg,
                    strict=strict_appearance,
                )
                if final_label is None:
                    rejected_by_appearance += 1
                    print(
                        f"[SANITY-REJECT] {p.name}: {label} "
                        f"candidates={det.get('candidate_labels', [label])} "
                        f"feat={appearance_feat}"
                    )
                    continue
                if final_label != label:
                    if not allow_appearance_correction:
                        # For the strict three-SKU dataset, a semantic mismatch
                        # is safer to reject than to relabel. Per-class recovery
                        # can still find the true object independently.
                        rejected_by_appearance += 1
                        print(
                            f"[SANITY-REJECT-CROSSCLASS] {p.name}: "
                            f"{label} matched={final_label} feat={appearance_feat}"
                        )
                        continue
                    corrected_by_appearance += 1
                    print(f"[SANITY-CORRECT] {p.name}: {label} -> {final_label}")
                    label = final_label
                    cfg = class_map[label]

                rotation_box = mask_to_rotation_box(refined)
                if rotation_box is None:
                    continue

                kept_index += 1
                group_id = int(kept_index)
                shapes.append(
                    make_xany_rotation_shape(
                        class_label=label,
                        rotation_box=rotation_box,
                        track_id=group_id,
                        score=sam_score,
                    )
                )

                keypoints = {}
                if class_pose_enabled(cfg):
                    keypoints = annotation_keypoints(
                        rotation_box=rotation_box,
                        mask=refined,
                        class_label=label,
                        keypoint_mode=cfg.get("keypoint_mode", "corners"),
                        surface_inset_quantile=float(cfg.get("pose_surface_inset", 0.08)),
                        temporal_state=None,
                        track_id=group_id,
                        frame_id=0,
                        temporal_alpha=float(cfg.get("pose_temporal_alpha", 0.20)),
                        temporal_max_step_ratio=float(cfg.get("pose_temporal_max_step_ratio", 0.04)),
                    )
                    kp_order = ["top-left", "bottom-left", "top-right", "bottom-right"]
                    for kp_i, kp_name in enumerate(kp_order):
                        key = f"{label} {kp_name}"
                        if key not in keypoints:
                            continue
                        shapes.append(
                            make_xany_point_shape(
                                point_label=key,
                                point=keypoints[key],
                                track_id=group_id,
                                score=sam_score,
                                keypoint_name=kp_name,
                                keypoint_index=kp_i,
                                pose_enabled=True,
                                keypoint_source="single_image_sam3_mask",
                            )
                        )

                id_mask[refined] = np.uint16(min(group_id, 65535))
                preview_objects.append({
                    "label": label,
                    "rotation_box": rotation_box,
                    "keypoints": keypoints,
                    "color_bgr": cfg.get("color_bgr", (0, 200, 255)),
                    "appearance_status": appearance_status,
                })
                total_objects += 1

            shutil.copy2(p, img_out)
            mode = "mixed_pose_obb" if any(class_pose_enabled(c) for c in classes) else "obb"
            write_xanylabeling_json(
                json_file=str(json_out),
                image_name=p.name,
                image_width=w,
                image_height=h,
                shapes=shapes,
                dataset_profile=sku["name"],
                annotation_mode=mode,
            )
            cv2.imwrite(str(mask_dir / f"{p.stem}.png"), id_mask)
            if not args.no_preview:
                cv2.imwrite(str(preview_dir / p.name), draw_preview(frame, preview_objects))

            total_shapes += len(shapes)
            if not preview_objects:
                empty_images += 1
            print(
                f"[IMAGE] {idx:04d}/{len(images):04d} {p.name}: "
                f"objects={len(preview_objects)} shapes={len(shapes)}"
            )
    finally:
        try:
            del processor
            del image_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    summary = {
        "input_dir": os.path.abspath(args.input_dir),
        "sku_config": os.path.abspath(args.sku_config),
        "profile": sku["name"],
        "images": len(images),
        "objects": total_objects,
        "shapes": total_shapes,
        "empty_images": empty_images,
        "appearance_rejected": rejected_by_appearance,
        "appearance_corrected": corrected_by_appearance,
        "locate_strategy": {
            "primary": "one_closed_set_multiclass_query_per_image",
            "missing_class_recovery": recovery_enabled,
            "tile_recovery": tile_recovery_enabled,
            "expected_labels": expected_labels,
            "candidate_iou": candidate_iou,
            "min_instances_per_class": min_instances_per_class,
            "allow_appearance_correction": allow_appearance_correction,
        },
        "sam": {
            "resolution": resolution,
            "confidence_threshold": confidence,
            "crop_padding": crop_padding,
            "min_box_coverage": min_box_coverage,
            "fallback_to_box_mask": fallback_to_box,
        },
        "output_dir": os.path.abspath(args.output_dir),
    }
    with open(out_root / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("[DONE]", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
