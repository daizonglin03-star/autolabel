"""Temporal OBB repair and final video/JSON/OBB-dataset/mask-preview export."""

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

from .annotation import (
    POSE_KEYPOINT_NAMES,
    annotation_keypoints,
    annotation_score,
    make_xany_point_shape,
    make_xany_rotation_shape,
    mask_to_rotation_box,
    order_quad_image_corners,
    write_xanylabeling_json,
)
from .geometry import bbox_center
from .reference import draw_mask_and_box
from .sku_config import class_pose_enabled
from .visualization import colorize_instance_mask

BOTTLE_OBB_REPAIR_LABELS = {
    "sprite_green",
    "wuyishan_mineral_water",
    "coca_cola_classic",
    "arctic_ocean_orange_soda",
}

def _rotation_box_axis_bbox(rotation_box, width, height):
    if not rotation_box or not rotation_box.get("points"):
        return None
    pts = np.asarray(rotation_box["points"], dtype=np.float32).reshape(-1, 2)
    if len(pts) == 0:
        return None
    return {
        "x1": int(max(0, np.floor(np.min(pts[:, 0])))),
        "y1": int(max(0, np.floor(np.min(pts[:, 1])))),
        "x2": int(min(width, np.ceil(np.max(pts[:, 0])))),
        "y2": int(min(height, np.ceil(np.max(pts[:, 1])))),
    }

def _rotation_box_touches_border(rotation_box, width, height, margin=2.0):
    box = _rotation_box_axis_bbox(rotation_box, width, height)
    if box is None:
        return False
    return (
        box["x1"] <= margin
        or box["y1"] <= margin
        or box["x2"] >= width - margin
        or box["y2"] >= height - margin
    )

def _make_rotation_box(center, rect_width, rect_height, angle_deg, width, height):
    rect = (
        (float(center[0]), float(center[1])),
        (max(1.0, float(rect_width)), max(1.0, float(rect_height))),
        float(angle_deg),
    )
    pts = cv2.boxPoints(rect).astype(np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0.0, float(max(0, width - 1)))
    pts[:, 1] = np.clip(pts[:, 1], 0.0, float(max(0, height - 1)))
    pts = order_quad_image_corners(pts)
    # Keep direction consistent with the normalized TL -> TR edge, matching
    # mask_to_rotation_box and the four-corner pose semantics.
    tl, tr, _br, _bl = pts
    direction = float(
        np.arctan2(float(tr[1] - tl[1]), float(tr[0] - tl[0]))
        % (2.0 * np.pi)
    )
    return {
        "points": [[float(x), float(y)] for x, y in pts.tolist()],
        "direction": direction,
        "center": [float(center[0]), float(center[1])],
        "width": float(rect_width),
        "height": float(rect_height),
        "angle_opencv_deg": float(angle_deg),
    }

def maybe_repair_temporal_obb(
    fid,
    track_id,
    class_label,
    rotation_box,
    obj,
    state,
    width,
    height,
    window=25,
    area_ratio_threshold=0.58,
    long_ratio_threshold=0.68,
    max_gap=75,
):
    """Repair a temporarily truncated bottle OBB using its own recent history.

    This changes only the exported/drawn OBB, never the SAM mask or stable ID.
    It is useful when a gripper occludes the middle/lower bottle and the current
    visible mask collapses to the upper half.
    """
    if class_label not in BOTTLE_OBB_REPAIR_LABELS:
        return rotation_box, False, "mask"

    history = state.setdefault(int(track_id), deque(maxlen=max(10, int(window) * 3)))
    current = rotation_box
    if current is None:
        if not history:
            return current, False, "mask"
        # If the current mask disappeared completely but tracking still emitted
        # an object, use its bbox center as a conservative anchor.
        cx, cy = bbox_center(obj)
        current_center = (float(cx), float(cy))
        current_long = 0.0
        current_short = 0.0
        current_area = 0.0
        current_angle = float(history[-1]["angle"])
        current_w = 0.0
        current_h = 0.0
        touches = False
    else:
        current_center = tuple(map(float, current.get("center", bbox_center(obj))))
        current_w = float(current.get("width", 0.0) or 0.0)
        current_h = float(current.get("height", 0.0) or 0.0)
        current_long = max(current_w, current_h)
        current_short = max(1.0, min(current_w, current_h))
        current_area = current_long * current_short
        current_angle = float(current.get("angle_opencv_deg", 0.0) or 0.0)
        touches = _rotation_box_touches_border(current, width, height)

    recent = [x for x in history if int(fid) - int(x["fid"]) <= int(window)]
    if len(recent) < 5:
        if current is not None and not touches and current_long > 1.0:
            history.append(
                {
                    "fid": int(fid), "center": current_center,
                    "long": current_long, "short": current_short,
                    "area": current_area, "width": current_w, "height": current_h,
                    "angle": current_angle,
                }
            )
        return current, False, "mask"

    med_long = float(np.median([x["long"] for x in recent]))
    med_short = float(np.median([x["short"] for x in recent]))
    med_area = float(np.median([x["area"] for x in recent]))

    suspicious = (
        current is None
        or current_long < float(long_ratio_threshold) * max(1.0, med_long)
        or current_area < float(area_ratio_threshold) * max(1.0, med_area)
    )

    if not suspicious or touches:
        if current is not None and not touches:
            history.append(
                {
                    "fid": int(fid), "center": current_center,
                    "long": current_long, "short": current_short,
                    "area": current_area, "width": current_w, "height": current_h,
                    "angle": current_angle,
                }
            )
        return current, False, "mask"

    last = history[-1]
    gap = int(fid) - int(last["fid"])
    if gap <= 0 or gap > int(max_gap):
        return current, False, "mask"

    # Predict center motion from the last two trusted OBBs.  Fall back to the
    # current partial-mask center if the extrapolation becomes implausible.
    pred_x, pred_y = map(float, last["center"])
    if len(history) >= 2:
        prev = history[-2]
        dt = max(1, int(last["fid"]) - int(prev["fid"]))
        vx = (float(last["center"][0]) - float(prev["center"][0])) / dt
        vy = (float(last["center"][1]) - float(prev["center"][1])) / dt
        pred_x += vx * gap
        pred_y += vy * gap

    if current is not None:
        dist = float(np.hypot(pred_x - current_center[0], pred_y - current_center[1]))
        if dist > 0.80 * max(1.0, med_long):
            pred_x = 0.5 * pred_x + 0.5 * current_center[0]
            pred_y = 0.5 * pred_y + 0.5 * current_center[1]
    else:
        # Keep the predicted center inside the image.
        pred_x = float(np.clip(pred_x, 0.0, width - 1.0))
        pred_y = float(np.clip(pred_y, 0.0, height - 1.0))

    target_long = max(current_long, 0.96 * med_long)
    target_short = max(current_short, 0.88 * med_short)

    if current is not None and current_w >= current_h:
        rw, rh = target_long, target_short
    elif current is not None:
        rw, rh = target_short, target_long
    elif float(last["width"]) >= float(last["height"]):
        rw, rh = target_long, target_short
    else:
        rw, rh = target_short, target_long

    repaired = _make_rotation_box(
        (pred_x, pred_y), rw, rh, current_angle, width, height
    )
    return repaired, True, "temporal_history"

def render_and_save(
    video,
    output_video,
    json_path,
    raw_masks_dir,
    stable_masks_dir,
    stable_masks_preview_dir,
    sam_frames,
    track_labels,
    match_records,
    raw_to_stable,
    class_config,
    width,
    height,
    fps,
    dataset_profile="all",
    xanylabeling_dir=None,
    export_xanylabeling=True,
    obb_dataset_dir=None,
    obb_preview_dir=None,
    export_obb_dataset=True,
    pose_dataset_dir=None,
    pose_preview_dir=None,
    export_pose_dataset=False,
    point_radius=4,
    show_point_names=False,
    show_mask_overlay=False,
    temporal_obb_repair=True,
    obb_repair_window=25,
    obb_repair_area_ratio=0.58,
    obb_repair_long_ratio=0.68,
    obb_repair_max_gap=75,
):
    os.makedirs(stable_masks_dir, exist_ok=True)
    if stable_masks_preview_dir:
        os.makedirs(stable_masks_preview_dir, exist_ok=True)

    if export_xanylabeling:
        if not xanylabeling_dir:
            raise ValueError(
                "xanylabeling_dir is required when export_xanylabeling=True"
            )
        os.makedirs(xanylabeling_dir, exist_ok=True)

    if export_obb_dataset:
        if not obb_dataset_dir:
            raise ValueError("obb_dataset_dir is required when export_obb_dataset=True")
        if not obb_preview_dir:
            raise ValueError("obb_preview_dir is required when export_obb_dataset=True")
        os.makedirs(obb_dataset_dir, exist_ok=True)
        os.makedirs(obb_preview_dir, exist_ok=True)

    if export_pose_dataset:
        if not pose_dataset_dir:
            raise ValueError("pose_dataset_dir is required when export_pose_dataset=True")
        if not pose_preview_dir:
            raise ValueError("pose_preview_dir is required when export_pose_dataset=True")
        os.makedirs(pose_dataset_dir, exist_ok=True)
        os.makedirs(pose_preview_dir, exist_ok=True)

    class_by_label = {
        cfg["label"]: cfg
        for cfg in class_config
    }

    cap = cv2.VideoCapture(video)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        output_video,
        fourcc,
        fps,
        (width, height),
    )

    if not cap.isOpened() or not writer.isOpened():
        raise RuntimeError(
            "Cannot open input or output video"
        )

    frames_json = []
    fid = 0
    temporal_obb_state = {}
    pose_temporal_state = {}
    temporal_obb_repair_count = 0

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                break

            # Keep an untouched frame for training/export datasets.
            annotation_image = frame.copy()
            # Separate review image containing only OBB + class/track text.
            obb_preview = frame.copy()
            # Pose review keeps all OBBs but adds four ordered corner points
            # only for SKU classes whose per-class pose switch is enabled.
            pose_preview = frame.copy() if export_pose_dataset else None

            raw_mask_path = os.path.join(
                raw_masks_dir,
                f"{fid:06d}.png",
            )

            raw_ids = cv2.imread(
                raw_mask_path,
                cv2.IMREAD_UNCHANGED,
            )

            if raw_ids is None:
                raw_ids = np.zeros(
                    (height, width),
                    dtype=np.uint16,
                )

            stable_ids = np.zeros(
                (height, width),
                dtype=np.uint16,
            )

            objs = (
                sam_frames[fid]
                if fid < len(sam_frames)
                else []
            )

            frame_json = []
            xany_shapes = []
            obb_shapes = []
            pose_shapes = []

            for obj in objs:
                track_id = obj["track_id"]

                info = track_labels.get(
                    track_id,
                    {
                        "label": "unknown_product",
                        "display": "unknown",
                    },
                )

                class_label = info["label"]

                mask = (
                    raw_ids == obj["instance_value"]
                )

                stable_value = track_id + 1

                if stable_value >= 65535:
                    raise RuntimeError(
                        "Too many stable track IDs for uint16 masks"
                    )

                stable_ids[mask] = stable_value

                rotation_box = mask_to_rotation_box(mask)
                obb_repaired = False
                obb_source = "mask"
                if temporal_obb_repair:
                    rotation_box, obb_repaired, obb_source = maybe_repair_temporal_obb(
                        fid=fid,
                        track_id=track_id,
                        class_label=class_label,
                        rotation_box=rotation_box,
                        obj=obj,
                        state=temporal_obb_state,
                        width=width,
                        height=height,
                        window=obb_repair_window,
                        area_ratio_threshold=obb_repair_area_ratio,
                        long_ratio_threshold=obb_repair_long_ratio,
                        max_gap=obb_repair_max_gap,
                    )
                    if obb_repaired:
                        temporal_obb_repair_count += 1

                cfg = class_by_label.get(class_label)

                # Only the classes defined in the annotation spec receive
                # exported annotations.
                is_spec_class = cfg is not None
                pose_enabled = bool(cfg is not None and class_pose_enabled(cfg))

                keypoints_2d = {}

                if (
                    is_spec_class
                    and cfg.get("has_keypoints", False)
                ):
                    keypoints_2d = annotation_keypoints(
                        rotation_box=rotation_box,
                        mask=mask,
                        class_label=class_label,
                        keypoint_mode=cfg.get(
                            "keypoint_mode",
                            "corners",
                        ),
                        # Backward-compatible argument only. v1.8 no longer
                        # moves corner points inward; Pose uses semantic
                        # silhouette support plus motion-compensated stability.
                        surface_inset_quantile=float(
                            cfg.get("pose_surface_inset", 0.08)
                        ),
                        temporal_state=pose_temporal_state,
                        track_id=track_id,
                        frame_id=fid,
                        temporal_alpha=float(
                            cfg.get("pose_temporal_alpha", 0.20)
                        ),
                        temporal_max_step_ratio=float(
                            cfg.get("pose_temporal_max_step_ratio", 0.04)
                        ),
                    )

                frame = draw_mask_and_box(
                    frame,
                    mask,
                    obj,
                    info,
                    rotation_box=rotation_box,
                    keypoints=keypoints_2d,
                    point_radius=point_radius,
                    show_point_names=show_point_names,
                    show_mask_overlay=show_mask_overlay,
                )

                # OBB review frame: no mask overlay and no keypoint clutter.
                obb_preview = draw_mask_and_box(
                    obb_preview,
                    mask,
                    obj,
                    info,
                    rotation_box=rotation_box,
                    keypoints={},
                    point_radius=point_radius,
                    show_point_names=False,
                    show_mask_overlay=False,
                )

                if export_pose_dataset:
                    pose_preview = draw_mask_and_box(
                        pose_preview,
                        mask,
                        obj,
                        info,
                        rotation_box=rotation_box,
                        keypoints=(keypoints_2d if pose_enabled else {}),
                        point_radius=point_radius,
                        show_point_names=show_point_names,
                        show_mask_overlay=False,
                    )

                score = annotation_score(obj)

                # IMPORTANT: build the canonical OBB dataset independently
                # of the optional legacy X-AnyLabeling export.  The previous
                # clean-output revision incorrectly placed obb_shapes.append()
                # inside `if export_xanylabeling`, so with the default
                # X-AnyLabeling export disabled every OBB JSON was written with
                # an empty `shapes` list.
                if is_spec_class and rotation_box is not None:
                    rotation_shape = make_xany_rotation_shape(
                        class_label=class_label,
                        rotation_box=rotation_box,
                        track_id=track_id,
                        score=score,
                        face_rule="one_face",
                    )

                    # Canonical training dataset: always append OBB shapes when
                    # OBB export is enabled, regardless of legacy export mode.
                    if export_obb_dataset:
                        obb_shapes.append(dict(rotation_shape))

                    if export_pose_dataset:
                        # Pose dataset intentionally preserves the OBB for every
                        # configured SKU.  Only pose-enabled classes receive the
                        # four point shapes, so one video may mix OBB-only and
                        # OBB+Pose SKU annotations without changing the detector.
                        pose_rotation = dict(rotation_shape)
                        # Keep per-shape attributes empty so X-AnyLabeling does
                        # not draw the metadata as large blue overlay text.
                        pose_rotation["attributes"] = {}
                        pose_shapes.append(pose_rotation)

                        if pose_enabled:
                            for kp_index, kp_name in enumerate(POSE_KEYPOINT_NAMES):
                                kp_label = f"{class_label} {kp_name}"
                                point = keypoints_2d.get(kp_label)
                                if point is None:
                                    continue
                                pose_shapes.append(
                                    make_xany_point_shape(
                                        point_label=kp_label,
                                        point=point,
                                        track_id=track_id,
                                        score=score,
                                        face_rule=cfg.get(
                                            "keypoint_face",
                                            "fixed_face",
                                        ),
                                        keypoint_name=kp_name,
                                        keypoint_index=kp_index,
                                        pose_enabled=True,
                                        keypoint_source="true_extent_external_contour",
                                    )
                                )

                    # Optional legacy export additionally keeps keypoints.
                    if export_xanylabeling:
                        xany_shapes.append(dict(rotation_shape))
                        if cfg.get("has_keypoints", False):
                            for kp_label, point in keypoints_2d.items():
                                xany_shapes.append(
                                    make_xany_point_shape(
                                        point_label=kp_label,
                                        point=point,
                                        track_id=track_id,
                                        score=score,
                                        face_rule=(
                                            "object_center"
                                            if cfg.get("keypoint_mode") == "center"
                                            else cfg.get(
                                                "keypoint_face",
                                                "fixed_face",
                                            )
                                        ),
                                    )
                                )

                frame_json.append(
                    {
                        "track_id": track_id,
                        "raw_sam_id": obj["raw_obj_id"],
                        "raw_sam_uid": obj.get(
                            "raw_uid",
                            str(obj["raw_obj_id"]),
                        ),
                        "sam_segment_id": obj.get("segment_id"),
                        "stable_instance_value": stable_value,
                        "label": class_label,
                        "display": info["display"],
                        # Keep bbox consistent with a temporally repaired OBB.
                        "bbox_xyxy": (
                            [
                                _rotation_box_axis_bbox(rotation_box, width, height)["x1"],
                                _rotation_box_axis_bbox(rotation_box, width, height)["y1"],
                                _rotation_box_axis_bbox(rotation_box, width, height)["x2"],
                                _rotation_box_axis_bbox(rotation_box, width, height)["y2"],
                            ]
                            if obb_repaired and rotation_box is not None
                            else [obj["x1"], obj["y1"], obj["x2"], obj["y2"]]
                        ),
                        # Annotation-spec output.
                        "shape_type": "rotation",
                        "rotation": rotation_box,
                        "obb_repaired": bool(obb_repaired),
                        "obb_source": obb_source,
                        "keypoints_shape_type": (
                            "point"
                            if keypoints_2d
                            else None
                        ),
                        "keypoint_mode": (
                            cfg.get("keypoint_mode")
                            if cfg is not None
                            else None
                        ),
                        "keypoints_2d": keypoints_2d,
                        "keypoint_face": (
                            cfg.get("keypoint_face")
                            if cfg is not None
                            else None
                        ),
                        "pose_enabled": bool(pose_enabled),
                        "pose_keypoint_order": (
                            list(POSE_KEYPOINT_NAMES) if pose_enabled else []
                        ),
                        "pose_keypoints": (
                            [
                                {
                                    "index": idx,
                                    "name": name,
                                    "point": keypoints_2d.get(
                                        f"{class_label} {name}"
                                    ),
                                }
                                for idx, name in enumerate(POSE_KEYPOINT_NAMES)
                            ]
                            if pose_enabled
                            else []
                        ),
                        "sam_score": obj.get("score"),
                        "mask_refined": obj.get(
                            "mask_refined",
                            False,
                        ),
                        "refine_score": obj.get("refine_score"),
                        "refine_iou": obj.get("refine_iou"),
                        "stable_mask_file": os.path.join(
                            stable_masks_dir,
                            f"{fid:06d}.png",
                        ),
                    }
                )

            stable_mask_path = os.path.join(
                stable_masks_dir,
                f"{fid:06d}.png",
            )

            cv2.imwrite(
                stable_mask_path,
                stable_ids,
            )

            if stable_masks_preview_dir:
                stable_preview = colorize_instance_mask(
                    stable_ids,
                    objects=objs,
                    track_labels=track_labels,
                    stable_id_mode=True,
                    draw_labels=True,
                )
                cv2.imwrite(
                    os.path.join(stable_masks_preview_dir, f"{fid:06d}.png"),
                    stable_preview,
                )

            if export_xanylabeling:
                image_name = f"{fid:06d}.jpg"
                image_path = os.path.join(
                    xanylabeling_dir,
                    image_name,
                )
                label_path = os.path.join(
                    xanylabeling_dir,
                    f"{fid:06d}.json",
                )

                cv2.imwrite(
                    image_path,
                    annotation_image,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )

                write_xanylabeling_json(
                    json_file=label_path,
                    image_name=image_name,
                    image_width=width,
                    image_height=height,
                    shapes=xany_shapes,
                    dataset_profile=dataset_profile,
                    annotation_mode="legacy_xany",
                )

            if export_obb_dataset:
                obb_image_name = f"frame_{fid:06d}.jpg"
                obb_json_name = f"frame_{fid:06d}.json"
                obb_preview_name = f"frame_{fid:06d}_obb.jpg"

                # Regression guard: if this frame contains exportable
                # annotation objects, the OBB JSON must not silently be empty.
                expected_obb = sum(
                    1
                    for item in frame_json
                    if item.get("label") in class_by_label
                    and item.get("rotation") is not None
                )
                if expected_obb != len(obb_shapes):
                    raise RuntimeError(
                        f"OBB export mismatch at frame {fid}: "
                        f"expected {expected_obb} rotation shapes, "
                        f"built {len(obb_shapes)}"
                    )

                cv2.imwrite(
                    os.path.join(obb_dataset_dir, obb_image_name),
                    annotation_image,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                write_xanylabeling_json(
                    json_file=os.path.join(obb_dataset_dir, obb_json_name),
                    image_name=obb_image_name,
                    image_width=width,
                    image_height=height,
                    shapes=obb_shapes,
                    dataset_profile=dataset_profile,
                    annotation_mode="obb",
                )
                cv2.imwrite(
                    os.path.join(obb_preview_dir, obb_preview_name),
                    obb_preview,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )

            if export_pose_dataset:
                pose_image_name = f"frame_{fid:06d}.jpg"
                pose_json_name = f"frame_{fid:06d}.json"
                pose_preview_name = f"frame_{fid:06d}_pose.jpg"

                expected_pose_points = sum(
                    4
                    for item in frame_json
                    if item.get("pose_enabled")
                    and item.get("rotation") is not None
                )
                expected_pose_rotations = sum(
                    1
                    for item in frame_json
                    if item.get("label") in class_by_label
                    and item.get("rotation") is not None
                )
                actual_pose_points = sum(
                    1 for shape in pose_shapes
                    if shape.get("shape_type") == "point"
                )
                actual_pose_rotations = sum(
                    1 for shape in pose_shapes
                    if shape.get("shape_type") == "rotation"
                )
                if (
                    actual_pose_points != expected_pose_points
                    or actual_pose_rotations != expected_pose_rotations
                ):
                    raise RuntimeError(
                        f"Pose export mismatch at frame {fid}: "
                        f"rotations expected/actual="
                        f"{expected_pose_rotations}/{actual_pose_rotations}, "
                        f"points expected/actual="
                        f"{expected_pose_points}/{actual_pose_points}"
                    )

                cv2.imwrite(
                    os.path.join(pose_dataset_dir, pose_image_name),
                    annotation_image,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                write_xanylabeling_json(
                    json_file=os.path.join(pose_dataset_dir, pose_json_name),
                    image_name=pose_image_name,
                    image_width=width,
                    image_height=height,
                    shapes=pose_shapes,
                    dataset_profile=dataset_profile,
                    annotation_mode="pose",
                )
                cv2.imwrite(
                    os.path.join(pose_preview_dir, pose_preview_name),
                    pose_preview,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )

            cv2.putText(
                frame,
                f"Products: {len(objs)}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            writer.write(frame)

            frames_json.append(
                {
                    "frame_id": fid,
                    "detections": frame_json,
                }
            )

            print(
                f"\r[RENDER] "
                f"{fid + 1:06d}/{len(sam_frames):06d}",
                end="",
                flush=True,
            )

            fid += 1

    finally:
        cap.release()
        writer.release()

    print()
    if temporal_obb_repair:
        print(f"[OBB-REPAIR] repaired frame-objects={temporal_obb_repair_count}")

    data = {
        "video": os.path.abspath(video),
        "width": width,
        "height": height,
        "fps": fps,
        "dataset_profile": dataset_profile,
        "annotation_spec": {
            "object_shape_type": "rotation",
            "rotation_rule": "one visible face",
            "keypoint_shape_type": "point",
            "rectangular_keypoints": list(POSE_KEYPOINT_NAMES),
            "pose_keypoint_order": list(POSE_KEYPOINT_NAMES),
            "pose_control_field": "pose_enabled",
            "rotational_keypoints": [
                "center",
            ],
            "rotational_keypoint_classes": [
                "Chicken Jerky",
                "Oriental Leaf",
            ],
        },
        "pipeline": {
            "semantic_detector": "LocateAnything-3B",
            "segment_tracker": "SAM3 video predictor + text prompt",
            "viewpoint_aware": True,
            "rotation_box_source": "final instance mask minAreaRect",
            "pose_keypoint_source": "true top/base external SAM contour + motion-compensated constrained temporal snap",
            "xanylabeling_export": bool(export_xanylabeling),
            "obb_dataset_export": bool(export_obb_dataset),
            "pose_dataset_export": bool(export_pose_dataset),
        },
        "classes": class_config,
        "track_labels": {
            str(k): v
            for k, v in track_labels.items()
        },
        "raw_sam_to_stable_track": {
            str(k): int(v)
            for k, v in raw_to_stable.items()
        },
        "label_matches": match_records,
        "frames": frames_json,
    }

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2,
        )
