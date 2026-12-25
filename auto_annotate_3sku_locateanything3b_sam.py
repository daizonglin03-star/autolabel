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
The primary semantic decision comes from one closed-set multi-class LocateAnything
pass, matching the spirit of the old v6/v1.4 video pipeline.  Single-class
queries are used only as sparse missing-class recovery after that pass, and their
results still pass the same geometry and appearance gates before export.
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

# Keep host-side image decoding and OpenCV work saturated on the target host.
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "32")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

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
    _detection_gate_features,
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
    p.add_argument("--max-images", type=int, default=0,
                   help="Process only the first N sorted images (0 means all)")
    p.add_argument("--batch-size", type=int, default=8,
                   help="Batch size for the primary multi-class Locate pass")
    p.add_argument("--nms-iou", type=float, default=0.50,
                   help="Within-class NMS IoU; 0.50 removes nested tile proposals")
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


def locate_multiclass_tiles(worker, frame, classes, tile_cfg, nms_iou):
    """Run the SAME closed-set multi-class query on overlapping tiles.

    This is the still-image replacement for temporal multi-frame recall. It does
    not force any single SKU. Each tile is judged against the full closed set,
    which avoids the single-class hallucinations seen in recovery mode.
    """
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
        results = locate_multiclass_batch(worker, part, classes)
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
                d["locate_source"] = "multiclass_tile"
                d["tile_xyxy"] = [int(ox), int(oy), int(tx2), int(ty2)]
                mapped.append(d)
    return deduplicate(mapped, nms_iou)


def merge_detections(base, extra, classes, nms_iou, candidate_iou):
    rows = [dict(x) for x in (list(base) + list(extra))]
    if not rows:
        return []
    attach_candidate_labels(rows, candidate_iou)
    rows = deduplicate(rows, nms_iou)
    # Remove nested same-class proposals emitted by overlapping tiles.
    for i, current in enumerate(rows):
        for j, other in enumerate(rows):
            if i == j or other.get("label") != current.get("label"):
                continue
            ix1 = max(float(current["x1"]), float(other["x1"]))
            iy1 = max(float(current["y1"]), float(other["y1"]))
            ix2 = min(float(current["x2"]), float(other["x2"]))
            iy2 = min(float(current["y2"]), float(other["y2"]))
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_current = max(1.0, (float(current["x2"]) - float(current["x1"])) * (float(current["y2"]) - float(current["y1"])))
            area_other = max(1.0, (float(other["x2"]) - float(other["x1"])) * (float(other["y2"]) - float(other["y1"])))
            if inter / min(area_current, area_other) >= 0.72:
                if area_current < area_other * 0.82:
                    current["_drop_nested"] = True
                elif area_other < area_current * 0.82:
                    other["_drop_nested"] = True

            # A recovery query can return a narrow, shifted slice of the same
            # tall can. IoU alone is too low for those proposals, so merge
            # same-class boxes whose centers are close and whose x-ranges
            # overlap. Distinct shelf instances are vertically separated.
            cw = max(1.0, float(current["x2"]) - float(current["x1"]))
            ch = max(1.0, float(current["y2"]) - float(current["y1"]))
            ow = max(1.0, float(other["x2"]) - float(other["x1"]))
            oh = max(1.0, float(other["y2"]) - float(other["y1"]))
            cx_delta = abs(
                (float(current["x1"]) + float(current["x2"])) * 0.5
                - (float(other["x1"]) + float(other["x2"])) * 0.5
            )
            cy_delta = abs(
                (float(current["y1"]) + float(current["y2"])) * 0.5
                - (float(other["y1"]) + float(other["y2"])) * 0.5
            )
            x_overlap = max(
                0.0,
                min(float(current["x2"]), float(other["x2"]))
                - max(float(current["x1"]), float(other["x1"])),
            )
            if (
                x_overlap >= 0.10 * min(cw, ow)
                and cx_delta <= 0.90 * max(cw, ow)
                and cy_delta <= 0.65 * max(ch, oh)
            ):
                if _det_rank(current) >= _det_rank(other):
                    other["_drop_near_duplicate"] = True
                else:
                    current["_drop_near_duplicate"] = True
    rows = [
        row
        for row in rows
        if not row.pop("_drop_nested", False)
        and not row.pop("_drop_near_duplicate", False)
    ]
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

    # A small edge-clipped package can be invisible at the full-frame scale.
    # Allow a SKU to opt into a denser recovery grid without making every
    # class pay the extra LocateAnything cost on every image.
    recovery_cfg = ((cfg.get("metadata") or {}).get("recovery_tiling") or {})
    if not isinstance(recovery_cfg, dict):
        recovery_cfg = {}

    h, w = frame.shape[:2]
    tile_w = max(160, int(recovery_cfg.get("tile_width", tile_cfg.get("tile_width", 384))))
    tile_h = max(160, int(recovery_cfg.get("tile_height", tile_cfg.get("tile_height", 384))))
    overlap = float(recovery_cfg.get("overlap", tile_cfg.get("overlap", 0.25)))
    batch_size = max(1, int(recovery_cfg.get("batch_size", tile_cfg.get("batch_size", 8))))
    reject_clipped = bool(recovery_cfg.get("reject_clipped", tile_cfg.get("reject_clipped", True)))
    edge_tol = max(1, int(recovery_cfg.get("edge_tolerance_px", tile_cfg.get("edge_tolerance_px", 3))))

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


def labels_below_minimum(
    dets,
    expected_labels,
    min_instances_per_class,
    ambiguity_iou=0.50,
    ignore_ambiguous=False,
):
    """Count only spatially unambiguous detections for recovery decisions.

    Closed-set and single-class recovery can emit two labels for the same
    physical bottle. Such a pair must not satisfy a multi-instance target,
    otherwise tiled recovery is skipped before the real second object is found.
    The final export still keeps its normal NMS and appearance gates.
    """
    counts = Counter()
    for det in dets:
        label = str(det.get("label", ""))
        if not label:
            continue
        ambiguous = ignore_ambiguous and any(
            str(other.get("label", "")) != label
            and bbox_iou(det, other) >= float(ambiguity_iou)
            for other in dets
        )
        if not ambiguous:
            counts[label] += 1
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
        # A catalog may opt into narrowly scoped cross-class correction. This
        # is useful when a small red Ya Tudou bag is proposed as Lays, while
        # preventing the same colour rule from relabelling a blue Oreo box.
        correction_from = rule.get("correction_from")
        if (
            str(rule.get("target", "")) != current
            and correction_from
            and current not in {str(x) for x in correction_from}
        ):
            continue
        if evaluate_catalog_appearance_rule(rule, feat, candidates):
            matched.append(str(rule["target"]))

    if current in matched:
        return current, feat, "confirmed"
    if len(set(matched)) == 1:
        return matched[0], feat, "corrected"
    if strict:
        return None, feat, "rejected"
    return current, feat, "unconfirmed"


def _oreo_hbb_appearance_rescue(det, feat, width, height):
    """Accept a strong Oreo Locate box when SAM's mask fails appearance QA.

    The box-level color check is deliberately stricter than the normal SKU
    rule. It covers small or horizontal cartons whose SAM mask drops a face,
    while rejecting blue/green shelf items and unrelated packages.
    """
    if str(det.get("label", "")) != "oreo_box":
        return False
    if "oreo_box" not in {str(x) for x in (det.get("candidate_labels") or [])}:
        return False
    feat = feat or {}
    blue = float(feat.get("blue", 0.0))
    pink = float(feat.get("pink", 0.0))
    edge = (
        float(det.get("x1", 0.0)) <= 2.0
        or float(det.get("y1", 0.0)) <= 2.0
        or float(det.get("x2", width)) >= float(width - 2)
        or float(det.get("y2", height)) >= float(height - 2)
    )
    strong_face = blue >= 0.20 and pink >= 0.18
    clipped_face = edge and (
        (blue >= 0.60 and pink >= 0.06)
        or (blue >= 0.04 and pink >= 0.45)
    )
    return (
        (strong_face or clipped_face)
        and float(feat.get("dark", 0.0)) >= 0.03
        and float(feat.get("green", 0.0)) < 0.12
        and float(feat.get("orange", 0.0)) < 0.16
        and float(feat.get("yellow", 0.0)) < 0.12
    )


def _lays_hbb_appearance_rescue(det, feat):
    """Accept a Locate Lays box when SAM drops the red logo pixels."""
    if str(det.get("label", "")) != "lays_classic":
        return False
    if "lays_classic" not in {str(x) for x in (det.get("candidate_labels") or [])}:
        return False
    feat = feat or {}
    return (
        float(feat.get("yellow", 0.0)) >= 0.45
        and float(feat.get("red", 0.0)) >= 0.025
        and float(feat.get("dark", 0.0)) < 0.40
        and float(feat.get("green", 0.0)) < 0.12
        and float(feat.get("blue", 0.0)) < 0.18
        and 0.65 <= float(feat.get("aspect", 0.0)) <= 1.55
    )


def _yatudou_hbb_appearance_rescue(det, feat):
    """Keep an edge-clipped Ya Tudou bag when SAM misses its red package face."""
    if str(det.get("label", "")) != "ya_tudou_red_bag":
        return False
    if "ya_tudou_red_bag" not in {str(x) for x in (det.get("candidate_labels") or [])}:
        return False
    feat = feat or {}
    box_aspect = (
        max(1.0, float(det.get("x2", 0.0)) - float(det.get("x1", 0.0)))
        / max(1.0, float(det.get("y2", 1.0)) - float(det.get("y1", 0.0)))
    )
    red = float(feat.get("red", 0.0))
    orange = float(feat.get("orange", 0.0))
    if red < 0.40 and orange >= 0.40:
        return False
    return (
        red >= 0.25
        and orange >= 0.12
        and float(feat.get("blue", 0.0)) < 0.10
        and float(feat.get("green", 0.0)) < 0.10
        and float(feat.get("dark", 0.0)) < 0.68
        and 0.30 <= float(feat.get("aspect", box_aspect)) <= 1.80
    )


def _color_fallback_detections(
    frame, classes, existing, fallback_cfg, allowed_labels=None
):
    """Recover package-shaped color regions when LocateAnything misses a SKU.

    Abnormal shelf frames can contain a small blue carton or a partly cropped
    yellow bag that the closed-set model does not return at all.  These regions
    are only proposals: SAM3 and the normal appearance checks still decide
    whether they become annotations.
    """
    if not isinstance(fallback_cfg, dict) or not bool(fallback_cfg.get("enabled", False)):
        return []

    h, w = frame.shape[:2]
    image_area = float(max(1, h * w))
    min_area = float(fallback_cfg.get("min_component_area_fraction", 0.004)) * image_area
    max_box_fraction = float(fallback_cfg.get("max_component_box_fraction", 0.38))
    max_per_class = max(1, int(fallback_cfg.get("max_candidates_per_class", 8)))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    masks = {
        "lays_classic": ((hue >= 15) & (hue < 39) & (sat > 65) & (val > 80)),
        "ya_tudou_red_bag": (((hue < 10) | (hue > 170)) & (sat > 75) & (val > 55)),
        "oreo_box": ((hue >= 90) & (hue < 135) & (sat > 55) & (val > 55)),
    }
    class_map = cfg_by_label(classes)
    allowed = (
        {str(x) for x in allowed_labels}
        if allowed_labels is not None
        else set(class_map)
    )
    proposals = []
    for label, mask in masks.items():
        if label not in class_map or label not in allowed:
            continue
        binary = (mask.astype(np.uint8) * 255)
        # Close small print gaps while keeping separate shelf products apart.
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1
        )
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        rows = []
        for idx in range(1, count):
            x, y, bw, bh, area = [int(v) for v in stats[idx]]
            box_area = max(1, bw * bh)
            area_fraction = float(area) / image_area
            fill = float(area) / float(box_area)
            if area < min_area or area_fraction > max_box_fraction:
                continue
            if bw < 45 or bh < 35 or bw / max(1.0, float(w)) > 0.55:
                continue
            if bh / max(1.0, float(h)) > 0.55:
                continue
            if fill < 0.22:
                continue

            # Blue bottle fragments are narrow/small; real Oreo cartons have a
            # broad connected blue face.  Red bottle caps/bodies are similarly
            # rejected unless the region is large or clearly package-wide.
            if label == "oreo_box" and (area_fraction < 0.0055 or bw < 70):
                continue
            if label == "ya_tudou_red_bag" and (
                area < 1400 or (bw < 90 and area < 3000)
            ):
                continue
            if label == "lays_classic" and (
                bw < 60 or bh < 45 or (y > 2 and y + bh < h - 2)
            ):
                continue

            pad_x = max(1, int(round(bw * 0.015)))
            pad_y = max(1, int(round(bh * 0.015)))
            det = {
                "x1": max(0, x - pad_x),
                "y1": max(0, y - pad_y),
                "x2": min(w, x + bw + pad_x),
                "y2": min(h, y + bh + pad_y),
                "label": label,
                "display": class_map[label]["display"],
                "prompt": class_map[label]["prompt"],
                "priority": class_map[label].get("priority", 0),
                "locate_score": None,
                "verified": False,
                "verify_iou": 0.0,
                "locate_source": "color_fallback",
                "candidate_labels": [label],
            }
            gate_feat = _detection_gate_features(frame, det)
            if gate_feat is not None:
                det["detection_gate"] = gate_feat
            if any(
                str(old.get("label", "")) == label and bbox_iou(det, old) >= 0.25
                for old in existing
            ):
                continue
            rows.append((float(area), det))
        rows.sort(key=lambda item: item[0], reverse=True)
        proposals.extend(det for _, det in rows[:max_per_class])
    return proposals


def _lays_color_fallback_rescue(det, feat, width, height):
    if str(det.get("label", "")) != "lays_classic" or det.get("locate_source") != "color_fallback":
        return False
    feat = feat or {}
    return (
        float(det.get("y1", 0.0)) <= 2.0
        and float(feat.get("yellow", 0.0)) >= 0.40
        and float(feat.get("dark", 0.0)) < 0.30
        and float(feat.get("green", 0.0)) < 0.15
        and float(feat.get("blue", 0.0)) < 0.20
    )


def _oreo_color_fallback_rescue(det, feat):
    if str(det.get("label", "")) != "oreo_box" or det.get("locate_source") != "color_fallback":
        return False
    feat = feat or {}
    return (
        float(feat.get("blue", 0.0)) >= 0.32
        and float(feat.get("dark", 0.0)) >= 0.10
        and float(feat.get("green", 0.0)) < 0.12
        and float(feat.get("orange", 0.0)) < 0.28
        and float(feat.get("yellow", 0.0)) < 0.18
    )


def _yatudou_color_fallback_rescue(det, feat):
    if str(det.get("label", "")) != "ya_tudou_red_bag" or det.get("locate_source") != "color_fallback":
        return False
    feat = feat or {}
    return (
        float(feat.get("red", 0.0)) >= 0.30
        and float(feat.get("orange", 0.0)) < 0.40
        and float(feat.get("dark", 0.0)) < 0.75
        and float(feat.get("blue", 0.0)) < 0.10
        and float(feat.get("green", 0.0)) < 0.10
    )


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
    if args.max_images > 0:
        images = images[:args.max_images]
        if not images:
            raise RuntimeError("--max-images selected no images")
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
    spatial_multiclass_tiling = bool(image_cfg.get("spatial_multiclass_tiling", True))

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
                # A. ONE closed-set multi-class query per full image.
                # ----------------------------------------------------------
                batch_dets = locate_multiclass_batch(worker, frames, classes)

                for p, frame, dets in zip(valid_paths, frames, batch_dets):
                    dets = merge_detections([], dets, classes, args.nms_iou, candidate_iou)
                    full_counts = label_counts(dets)

                    # ------------------------------------------------------
                    # B. Run the SAME closed-set multi-class query on spatial
                    #    tiles. There is NO single-class forced recovery and no
                    #    assumed per-image inventory count. This is critical for
                    #    changing viewpoints where 0/1/2 instances may be visible.
                    # ------------------------------------------------------
                    tile_rows = []
                    if spatial_multiclass_tiling:
                        tile_rows = locate_multiclass_tiles(
                            worker, frame, classes, tile_cfg, float(args.nms_iou)
                        )
                        if tile_rows:
                            dets = merge_detections(
                                dets, tile_rows, classes, args.nms_iou, candidate_iou
                            )

                    # Recovery is deliberately sparse: only classes still
                    # below their configured minimum are queried with the
                    # existing single-class full-frame/tile helpers.
                    min_instances = {
                        str(label): max(1, int(value))
                        for label, value in (image_cfg.get("min_instances_per_class") or {}).items()
                        if str(label) in class_map
                    }
                    if not min_instances:
                        min_instances = {str(label): 1 for label in expected_labels}
                    need_recovery, _ = labels_below_minimum(
                        dets,
                        expected_labels,
                        min_instances,
                        candidate_iou,
                        bool(image_cfg.get("ignore_ambiguous_recovery_candidates", False)),
                    )
                    recovery_enabled = bool(image_cfg.get("missing_class_recovery", False))
                    tile_recovery_enabled = bool(image_cfg.get("tile_recovery", False))
                    if recovery_enabled and not args.disable_recovery:
                        for label in list(need_recovery):
                            rows = recover_full_frame(
                                worker, frame, class_map[label], float(args.nms_iou)
                            )
                            if rows:
                                dets = merge_detections(
                                    dets, rows, classes, args.nms_iou, candidate_iou
                                )
                        need_recovery, _ = labels_below_minimum(
                            dets,
                            expected_labels,
                            min_instances,
                            candidate_iou,
                            bool(image_cfg.get("ignore_ambiguous_recovery_candidates", False)),
                        )
                    if recovery_enabled and tile_recovery_enabled and not args.disable_tile_recovery:
                        for label in list(need_recovery):
                            rows = recover_tiles(
                                worker, frame, class_map[label], tile_cfg, float(args.nms_iou)
                            )
                            if rows:
                                dets = merge_detections(
                                    dets, rows, classes, args.nms_iou, candidate_iou
                                )

                    # A color-region proposal is a last-mile recall aid for
                    # partly hidden cartons/bags that LocateAnything omits.
                    # It is still passed through SAM3 and appearance sanity
                    # below, so it cannot directly create an annotation.
                    fallback_labels, _ = labels_below_minimum(
                        dets,
                        expected_labels,
                        min_instances,
                        candidate_iou,
                        bool(image_cfg.get("ignore_ambiguous_recovery_candidates", False)),
                    )
                    # A second Lays package touching an image edge can be
                    # missed even when another Lays instance is present.
                    fallback_labels = set(fallback_labels)
                    fallback_labels.add("lays_classic")
                    fallback_rows = _color_fallback_detections(
                        frame,
                        classes,
                        dets,
                        image_cfg.get("color_fallback_recovery") or {},
                        allowed_labels=fallback_labels,
                    )
                    if fallback_rows:
                        dets = merge_detections(
                            dets, fallback_rows, classes, args.nms_iou, candidate_iou
                        )

                    locate_results[str(p)] = dets
                    cv2.imwrite(
                        str(locate_debug_dir / p.name),
                        draw_locate_debug(frame, dets, class_map),
                    )
                    print(
                        f"[LOCATE-FINAL] {p.name}: full={dict(full_counts)} "
                        f"tile_added={len(tile_rows)} final={dict(label_counts(dets))}"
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
            dets.sort(
                key=lambda det: (
                    -int(bool(det.get("verified", False))),
                    -float((det.get("detection_gate") or {}).get("gate_score", 0.0)),
                    float(
                        max(1.0, float(det.get("x2", 0)) - float(det.get("x1", 0)))
                        * max(1.0, float(det.get("y2", 0)) - float(det.get("y1", 0)))
                    ),
                )
            )
            shapes = []
            preview_objects = []
            id_mask = np.zeros((h, w), dtype=np.uint16)
            accepted_masks = defaultdict(list)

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
                if final_label is None and label in {
                    "oreo_box", "lays_classic", "ya_tudou_red_bag"
                }:
                    hbb_mask = rectangle_mask(h, w, det)
                    hbb_label, hbb_feat, hbb_status = apply_mask_appearance_sanity(
                        frame=frame,
                        det=det,
                        mask=hbb_mask,
                        classes=classes,
                        appearance_cfg=appearance_cfg,
                        strict=strict_appearance,
                    )
                    rescue = (
                        (
                            _oreo_hbb_appearance_rescue(det, hbb_feat, w, h)
                            or _oreo_color_fallback_rescue(det, hbb_feat)
                        )
                        if label == "oreo_box"
                        else (
                            (
                                _lays_hbb_appearance_rescue(det, hbb_feat)
                                or _lays_hbb_appearance_rescue(
                                    det, det.get("detection_gate") or {}
                                )
                                or _lays_color_fallback_rescue(det, hbb_feat, w, h)
                            )
                            if label == "lays_classic"
                            else (
                                _yatudou_hbb_appearance_rescue(det, hbb_feat)
                                or _yatudou_color_fallback_rescue(det, hbb_feat)
                            )
                        )
                    )
                    if rescue:
                        refined = hbb_mask
                        final_label = label
                        appearance_feat = hbb_feat
                        appearance_status = f"{label}_hbb_rescue"
                        print(
                            f"[SANITY-HBB-RESCUE] {p.name}: {label} "
                            f"box={[det['x1'], det['y1'], det['x2'], det['y2']]} "
                            f"feat={hbb_feat}"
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

                mask_area = int(np.count_nonzero(refined))
                if mask_area > 0:
                    duplicate = False
                    for old_mask in accepted_masks[label]:
                        intersection = int(np.count_nonzero(refined & old_mask))
                        if intersection / float(min(mask_area, int(np.count_nonzero(old_mask)))) >= 0.78:
                            duplicate = True
                            break
                    if duplicate:
                        print(f"[SUPPRESS-DUPLICATE] {p.name}: {label}")
                        continue
                    accepted_masks[label].append(refined.copy())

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
                    for point_name, point in list(keypoints.items()):
                        keypoints[point_name] = [
                            float(np.clip(point[0], 0, w - 1)),
                            float(np.clip(point[1], 0, h - 1)),
                        ]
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
            "spatial_multiclass_tiling": spatial_multiclass_tiling,
            "single_class_recovery": bool(image_cfg.get("missing_class_recovery", False)) and not args.disable_recovery,
            "tile_recovery": bool(image_cfg.get("tile_recovery", False)) and not args.disable_tile_recovery,
            "min_instances_per_class": image_cfg.get("min_instances_per_class") or {},
            "expected_labels": expected_labels,
            "candidate_iou": candidate_iou,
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
