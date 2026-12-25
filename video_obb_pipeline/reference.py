"""Annotation catalog/profile definitions plus optional reference-label compatibility helpers."""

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

from .annotation import draw_rotation_and_points
from .geometry import bbox_center
from .visualization import label_color

REFERENCE_PROMPTS = {
    "coca_cola_classic": (
        "Coca-Cola classic bottle with red Coca-Cola label"
    ),
    "oreo_strawberry": (
        "Oreo strawberry flavor cookies, blue and pink Oreo package"
    ),
    "sprite_green": (
        "Sprite green lemon-lime soda bottle, transparent green bottle"
    ),
    "wuyishan_mineral_water": (
        "Wuyi Shan mineral water bottle, clear bottle with white label"
    ),
    "lays_BBQ": (
        "Lay's barbecue flavor potato chips, red brown BBQ Lay's bag"
    ),
    "lays_classic": (
        "Lay's classic original potato chips, classic Lay's chips package"
    ),
    "arctic_ocean_orange_soda": (
        "Arctic Ocean orange soda, orange yellow bottle or can"
    ),
}

def _rotation_shape_bbox(shape):
    points = np.asarray(shape.get("points", []), dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] < 2:
        return None

    xs = points[:, 0]
    ys = points[:, 1]
    return {
        "x1": float(xs.min()),
        "y1": float(ys.min()),
        "x2": float(xs.max()),
        "y2": float(ys.max()),
    }

def _parse_reference_frame_from_path(path):
    name = os.path.basename(path or "")
    match = re.search(r"frame[_-]?(\d+)", name, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None

def load_reference_annotation(path, reference_frame=None):
    """
    Load one trusted X-AnyLabeling/LabelMe OBB annotation as a semantic anchor.

    The reference is NOT used to replace SAM3 geometry.  It only provides:
      1) the exact class vocabulary / canonical label names;
      2) one trusted frame on which stable SAM tracks can be assigned labels.
    """
    if not path:
        return None

    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Reference annotation not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    items = []
    for shape in data.get("shapes", []):
        label = str(shape.get("label", "")).strip()
        if not label:
            continue
        box = _rotation_shape_bbox(shape)
        if box is None:
            continue
        items.append(
            {
                "label": label,
                "points": shape.get("points", []),
                **box,
            }
        )

    if not items:
        raise ValueError(
            f"Reference annotation contains no usable shapes: {path}"
        )

    if reference_frame is None:
        reference_frame = _parse_reference_frame_from_path(path)

    if reference_frame is None:
        raise ValueError(
            "Cannot infer reference frame from file name. "
            "Please pass --reference-frame, e.g. --reference-frame 11."
        )

    labels = []
    seen = set()
    for item in items:
        if item["label"] not in seen:
            labels.append(item["label"])
            seen.add(item["label"])

    return {
        "path": path,
        "frame_id": int(reference_frame),
        "image_width": int(data.get("imageWidth", 0) or 0),
        "image_height": int(data.get("imageHeight", 0) or 0),
        "labels": labels,
        "items": items,
    }

def build_reference_catalog(reference_spec):
    """
    Build the semantic class list directly from the trusted annotation.

    Exact canonical labels are kept in the output JSON/video so the generated
    annotation uses the same names as the user's ground truth.
    """
    if not reference_spec:
        raise ValueError("reference_spec is required")

    catalog = []
    for label in reference_spec["labels"]:
        prompt = REFERENCE_PROMPTS.get(
            label,
            label.replace("_", " "),
        )
        catalog.append(
            {
                "prompt": prompt,
                "label": label,
                "display": label,
                "priority": 120,
                "annotation_type": "rotation",
                # v1.4: pose is enabled by default for every SKU unless an
                # external catalog explicitly opts out.  Points are generated
                # from the current instance mask, not copied from the reference.
                "has_keypoints": True,
                "keypoint_mode": "corners",
                "keypoint_face": "fixed_face",
                "pose_enabled": True,
            }
        )
    return catalog

def _intersection_metrics(a, b):
    ix1 = max(float(a["x1"]), float(b["x1"]))
    iy1 = max(float(a["y1"]), float(b["y1"]))
    ix2 = min(float(a["x2"]), float(b["x2"]))
    iy2 = min(float(a["y2"]), float(b["y2"]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    aa = max(
        1.0,
        (float(a["x2"]) - float(a["x1"]))
        * (float(a["y2"]) - float(a["y1"])),
    )
    bb = max(
        1.0,
        (float(b["x2"]) - float(b["x1"]))
        * (float(b["y2"]) - float(b["y1"])),
    )
    union = aa + bb - inter
    iou = inter / union if union > 0 else 0.0
    cov_a = inter / aa
    cov_b = inter / bb
    return float(iou), float(cov_a), float(cov_b)

def apply_reference_labels(
    track_labels,
    sam_frames,
    class_config,
    reference_spec,
    min_iou=0.20,
    min_coverage=0.55,
):
    """
    Calibrate stable-track semantics with one trusted OBB frame.

    The trusted frame is treated as authoritative for BOTH class identity and
    instance count on that frame:
      * every trusted OBB can select at most one SAM stable track;
      * a SAM track can select at most one trusted OBB;
      * weaker duplicate/fragment tracks on the trusted frame are suppressed;
      * SAM tracks on the trusted frame that match no trusted OBB are suppressed.

    Tracks not visible on the trusted frame are left to the original temporal
    LocateAnything voting, so the rest of the colleague pipeline still works.
    """
    if not reference_spec:
        return track_labels, [], set(), set()

    fid = int(reference_spec["frame_id"])
    if fid < 0 or fid >= len(sam_frames):
        raise ValueError(
            f"Reference frame {fid} is outside video range 0..{len(sam_frames)-1}"
        )

    cfg = {x["label"]: x for x in class_config}
    objects = sam_frames[fid]
    ref_items = reference_spec["items"]

    # Build every plausible SAM-track <-> trusted-OBB pair, then solve a greedy
    # one-to-one assignment by descending geometry score.  Because the trusted
    # frame is hand-corrected, this is substantially safer than propagating a
    # weak semantic guess from LocateAnything.
    candidates = []
    for si, sam in enumerate(objects):
        scx, scy = bbox_center(sam)
        sdiag = max(
            1.0,
            float(
                np.hypot(
                    float(sam["x2"] - sam["x1"]),
                    float(sam["y2"] - sam["y1"]),
                )
            ),
        )

        for ri, ref in enumerate(ref_items):
            iou, sam_cov, ref_cov = _intersection_metrics(sam, ref)
            rcx, rcy = bbox_center(ref)
            rdiag = max(
                1.0,
                float(
                    np.hypot(
                        float(ref["x2"] - ref["x1"]),
                        float(ref["y2"] - ref["y1"]),
                    )
                ),
            )
            center_dist = float(np.hypot(scx - rcx, scy - rcy))
            center_norm = center_dist / max(sdiag, rdiag, 1.0)

            sam_center_in_ref = (
                ref["x1"] <= scx <= ref["x2"]
                and ref["y1"] <= scy <= ref["y2"]
            )
            ref_center_in_sam = (
                sam["x1"] <= rcx <= sam["x2"]
                and sam["y1"] <= rcy <= sam["y2"]
            )

            valid = (
                iou >= float(min_iou)
                or sam_cov >= float(min_coverage)
                or ref_cov >= float(min_coverage)
                or (sam_center_in_ref and sam_cov >= 0.35)
                or (ref_center_in_sam and ref_cov >= 0.35)
            )
            if not valid:
                continue

            score = (
                2.50 * iou
                + 1.40 * sam_cov
                + 0.60 * ref_cov
                + (0.30 if sam_center_in_ref else 0.0)
                + (0.10 if ref_center_in_sam else 0.0)
                - 0.20 * min(center_norm, 2.0)
            )
            candidates.append(
                (
                    float(score),
                    si,
                    ri,
                    float(iou),
                    float(sam_cov),
                    float(ref_cov),
                    float(center_norm),
                )
            )

    candidates.sort(key=lambda x: x[0], reverse=True)
    used_sam = set()
    used_ref = set()
    assignments = []

    for item in candidates:
        score, si, ri, iou, sam_cov, ref_cov, center_norm = item
        if si in used_sam or ri in used_ref:
            continue
        used_sam.add(si)
        used_ref.add(ri)
        assignments.append(item)

    records = []
    matched_track_ids = set()
    for score, si, ri, iou, sam_cov, ref_cov, center_norm in assignments:
        sam = objects[si]
        ref = ref_items[ri]
        label = ref["label"]
        c = cfg.get(label)
        if c is None:
            continue

        tid = int(sam["track_id"])
        matched_track_ids.add(tid)
        previous = dict(track_labels.get(tid, {}))
        previous_candidates = previous.get("candidate_labels", [])

        track_labels[tid] = {
            "label": label,
            "display": c["display"],
            "prompt": c["prompt"],
            "vote_count": previous.get("vote_count", 0),
            "vote_weight": previous.get("vote_weight", 0.0),
            "mean_iou": previous.get("mean_iou", 0.0),
            "verify_count": previous.get("verify_count", 0),
            "mean_verify_iou": previous.get("mean_verify_iou", 0.0),
            "mean_locate_score": previous.get("mean_locate_score"),
            "mean_sam_coverage": previous.get("mean_sam_coverage", 0.0),
            "semantic_margin": previous.get("semantic_margin", 0.0),
            "candidate_labels": previous_candidates,
            "label_source": "reference_annotation",
            "reference_frame": fid,
            "reference_object_index": int(ri),
            "reference_match_score": float(score),
            "reference_iou": float(iou),
            "reference_sam_coverage": float(sam_cov),
            "reference_gt_coverage": float(ref_cov),
            "reference_center_distance": float(center_norm),
        }
        records.append(
            {
                "frame_id": fid,
                "track_id": tid,
                "raw_sam_id": sam.get("raw_obj_id"),
                "label": label,
                "iou": float(iou),
                "geometry_score": float(score),
                "verified": True,
                "verify_iou": float(iou),
                "locate_score": None,
                "source": "reference_annotation",
                "reference_object_index": int(ri),
                "sam_coverage": float(sam_cov),
                "reference_coverage": float(ref_cov),
            }
        )

    # The hand-corrected frame defines the authoritative object set. Any SAM
    # track visible there but not selected by the one-to-one assignment is a
    # duplicate fragment or false positive relative to the supplied ground truth.
    reference_visible_ids = {int(obj["track_id"]) for obj in objects}
    suppressed_track_ids = reference_visible_ids - matched_track_ids

    print(
        f"[REFERENCE] frame={fid} GT objects={len(ref_items)} "
        f"SAM objects={len(objects)} matched_objects={len(used_ref)} "
        f"matched_tracks={len(matched_track_ids)} "
        f"suppressed_tracks={len(suppressed_track_ids)}"
    )
    if suppressed_track_ids:
        print(
            "[REFERENCE] suppress stable tracks: "
            + ", ".join(f"T{x:03d}" for x in sorted(suppressed_track_ids))
        )

    return track_labels, records, matched_track_ids, suppressed_track_ids

def suppress_stable_tracks(sam_frames, track_labels, match_records, track_ids):
    """Remove trusted-frame false/duplicate tracks from all later outputs."""
    track_ids = {int(x) for x in track_ids}
    if not track_ids:
        return track_labels, match_records

    for fid in range(len(sam_frames)):
        sam_frames[fid] = [
            obj
            for obj in sam_frames[fid]
            if int(obj.get("track_id", -1)) not in track_ids
        ]

    for tid in track_ids:
        track_labels.pop(tid, None)

    match_records[:] = [
        item
        for item in match_records
        if int(item.get("track_id", -1)) not in track_ids
    ]
    return track_labels, match_records

def build_annotation_catalog(dataset_profile):
    """Build the semantic catalog without requiring any external annotation file.

    The original v1-v5/all profiles are preserved for colleague compatibility.
    The v6 profile is corrected from the trusted frame_000011_obb.json supplied
    during development.  Only its *class vocabulary/names* are embedded here;
    no frame coordinates, object positions, or annotation file are needed at
    runtime.

    Correct v6 closed set:
      sprite_green, wuyishan_mineral_water, arctic_ocean_orange_soda,
      oreo_strawberry, lays_BBQ, lays_classic, coca_cola_classic.
    """

    legacy_classes = [
        {"prompt": "Chicken Jerky", "label": "Chicken Jerky", "display": "Chicken Jerky", "priority": 100},
        {"prompt": "Lay's Chips", "label": "Lay's Chips", "display": "Lay's Chips", "priority": 80},
        {"prompt": "Oreo Cookie", "label": "Oreo Cookie", "display": "Oreo Cookie", "priority": 90},
        {"prompt": "Oreo Crisp", "label": "Oreo Crisp", "display": "Oreo Crisp", "priority": 100},
        {"prompt": "Pocky", "label": "Pocky", "display": "Pocky", "priority": 100},
        {"prompt": "Prune", "label": "Prune", "display": "Prune", "priority": 100},
        {"prompt": "Oreo Strawberry Cookie", "label": "Oreo Strawberry Cookie", "display": "Oreo Strawberry Cookie", "priority": 120},
        {"prompt": "Lay's Original Chips", "label": "Lay's Original Chips", "display": "Lay's Original Chips", "priority": 120},
        {"prompt": "Lay's BBQ Chips", "label": "Lay's BBQ Chips", "display": "Lay's BBQ Chips", "priority": 120},
        {"prompt": "Copico Potato Chips Original Flavour", "label": "Copico Potato Chips Original Flavour", "display": "Copico Potato Chips Original Flavour", "priority": 110},
        {"prompt": "Copico Potato Chips Barbecue Flavour", "label": "Copico Potato Chips Barbecue Flavour", "display": "Copico Potato Chips Barbecue Flavour", "priority": 110},
        {"prompt": "Oriental Leaf", "label": "Oriental Leaf", "display": "Oriental Leaf", "priority": 100},
        {"prompt": "Wuyi Mineral Water", "label": "Wuyi Mineral Water", "display": "Wuyi Mineral Water", "priority": 100},
        {"prompt": "Arctic Orange Soda", "label": "Arctic Orange Soda", "display": "Arctic Orange Soda", "priority": 100},
        {"prompt": "Tongrentang Tea", "label": "Tongrentang Tea", "display": "Tongrentang Tea", "priority": 100},
        {"prompt": "Coca-Cola", "label": "Coca-Cola", "display": "Coca-Cola", "priority": 100},
        {"prompt": "Sprite", "label": "Sprite", "display": "Sprite", "priority": 100},
    ]

    # Built-in corrected v6 vocabulary. Prompts are deliberately descriptive
    # but contain no commas/newlines because the local LocateAnything backend
    # uses those characters as category separators.
    corrected_v6 = [
        {
            "prompt": "Sprite green lemon lime soda bottle with transparent green plastic and Sprite logo",
            "label": "sprite_green",
            "display": "sprite_green",
            "priority": 120,
            "aliases": ["Sprite", "Sprite green", "green Sprite bottle", "sprite_green", "雪碧"],
        },
        {
            "prompt": "Wuyi Shan mineral water bottle with white blue green mountain label",
            "label": "wuyishan_mineral_water",
            "display": "wuyishan_mineral_water",
            "priority": 120,
            "aliases": ["Wuyi Mineral Water", "Wuyi Shan mineral water", "wuyishan_mineral_water", "武夷山矿泉水", "武夷山"],
        },
        {
            "prompt": "Arctic Ocean orange soda drink with orange yellow package and Arctic Ocean branding",
            "label": "arctic_ocean_orange_soda",
            "display": "arctic_ocean_orange_soda",
            "priority": 120,
            "aliases": ["Arctic Orange Soda", "Arctic Ocean orange soda", "Arctic Ocean", "arctic_ocean_orange_soda", "北冰洋橙汁汽水", "北冰洋"],
        },
        {
            "prompt": "Oreo strawberry flavor cookie package with Oreo branding and strawberry design",
            "label": "oreo_strawberry",
            "display": "oreo_strawberry",
            "priority": 125,
            "aliases": ["Oreo Strawberry Cookie", "Oreo strawberry", "Oreo strawberry cookie", "oreo_strawberry", "奥利奥草莓"],
        },
        {
            "prompt": "Lay's barbecue flavor potato chips bag with red brown barbecue package",
            "label": "lays_BBQ",
            "display": "lays_BBQ",
            "priority": 125,
            "aliases": ["Lay's BBQ Chips", "Lay's barbecue chips", "Lay's BBQ", "lays_BBQ", "乐事烧烤味薯片", "乐事烧烤味"],
        },
        {
            "prompt": "Lay's classic original potato chips bag with classic original Lay's package",
            "label": "lays_classic",
            "display": "lays_classic",
            "priority": 125,
            "aliases": ["Lay's Original Chips", "Lay's Classic", "Lay's classic original", "lays_classic", "乐事经典原味薯片", "乐事原味"],
        },
        {
            "prompt": "Coca Cola classic drink bottle with Coca Cola logo and dark red black label",
            "label": "coca_cola_classic",
            "display": "coca_cola_classic",
            "priority": 120,
            "aliases": ["Coca-Cola", "Coca Cola", "Coke", "Coca Cola classic", "coca_cola_classic", "可口可乐"],
        },
    ]

    legacy_profile_classes = {
        "all": {x["label"] for x in legacy_classes},
        "v1": {"Chicken Jerky", "Lay's Chips", "Oreo Cookie", "Oriental Leaf", "Pocky", "Oreo Crisp", "Prune"},
        "v2": {"Oreo Crisp", "Pocky", "Oreo Cookie"},
        "v3": {"Wuyi Mineral Water", "Arctic Orange Soda", "Tongrentang Tea", "Lay's Original Chips", "Lay's BBQ Chips", "Oreo Strawberry Cookie", "Copico Potato Chips Original Flavour", "Copico Potato Chips Barbecue Flavour"},
        "v4": {"Arctic Orange Soda", "Lay's Original Chips", "Oreo Strawberry Cookie"},
        "v5": {"Arctic Orange Soda", "Lay's Original Chips", "Oreo Strawberry Cookie"},
        # Keep the colleague's original v6 available explicitly.
        "v6_legacy": {"Lay's Original Chips", "Coca-Cola", "Sprite", "Wuyi Mineral Water", "Oreo Strawberry Cookie", "Arctic Orange Soda"},
    }

    if dataset_profile in {"v6", "v6_corrected"}:
        class_config = [dict(x) for x in corrected_v6]
        for cfg in class_config:
            cfg["annotation_type"] = "rotation"
            cfg["has_keypoints"] = True
            cfg["keypoint_mode"] = "corners"
            cfg["keypoint_face"] = "fixed_face"
            cfg["pose_enabled"] = True
        return class_config

    if dataset_profile not in legacy_profile_classes:
        raise ValueError(f"Unknown dataset profile: {dataset_profile}")

    labels = legacy_profile_classes[dataset_profile]
    class_config = [dict(x) for x in legacy_classes if x["label"] in labels]

    # v1.4 default: every SKU receives four surface pose anchors.  Old
    # profile-specific keypoint subsets are intentionally retired; an external
    # SKU YAML can still opt a class out with pose_enabled:false.
    for cfg in class_config:
        cfg["annotation_type"] = "rotation"
        cfg["has_keypoints"] = True
        cfg["keypoint_mode"] = "corners"
        cfg["pose_enabled"] = True

    for cfg in class_config:
        cfg["keypoint_face"] = "fixed_face"

    return class_config

def draw_mask_and_box(
    frame,
    mask,
    obj,
    label_info,
    rotation_box=None,
    keypoints=None,
    point_radius=4,
    show_point_names=False,
    show_mask_overlay=False,
    temporal_obb_repair=True,
    obb_repair_window=25,
    obb_repair_area_ratio=0.58,
    obb_repair_long_ratio=0.68,
    obb_repair_max_gap=75,
):
    """
    Render according to the supplied annotation specification:
      * object: rotation
      * keypoint: point
    """
    track_id = obj["track_id"]
    color = np.asarray(
        label_color(label_info.get("label"), track_id),
        dtype=np.float32,
    )
    c = tuple(map(int, color))

    # Optional debug-only mask visualization. It is NOT part of the exported
    # X-AnyLabeling annotation.
    if show_mask_overlay and mask.any():
        pixels = frame[mask].astype(np.float32)
        frame[mask] = np.clip(
            pixels * 0.72 + color * 0.28,
            0,
            255,
        ).astype(np.uint8)

    frame = draw_rotation_and_points(
        frame,
        rotation_box,
        keypoints or {},
        c,
        point_radius=point_radius,
        show_point_names=show_point_names,
    )

    # Put class/track text near the top-most OBB point.
    if rotation_box:
        pts = np.asarray(rotation_box["points"])
        x = int(round(float(pts[:, 0].min())))
        y = int(round(float(pts[:, 1].min())))
    else:
        x = int(obj["x1"])
        y = int(obj["y1"])

    text = f"T{track_id:03d} {label_info['display']}"

    (tw, th), baseline = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        1,
    )

    tx = max(0, x)
    ty = max(th + 6, y)

    cv2.rectangle(
        frame,
        (tx, ty - th - 5),
        (tx + tw + 6, ty + baseline),
        c,
        -1,
    )

    cv2.putText(
        frame,
        text,
        (tx + 3, ty - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

    return frame
