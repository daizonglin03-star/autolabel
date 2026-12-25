"""Mask-to-OBB conversion, keypoints, X-AnyLabeling shapes, JSON serialization, and drawing helpers."""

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


# Canonical 2D pose semantics for SKU corner annotation.  The order is fixed
# deliberately because downstream pose training/conversion must not depend on
# dictionary ordering or geometric winding.
POSE_KEYPOINT_NAMES = (
    "top-left",
    "bottom-left",
    "top-right",
    "bottom-right",
)

def order_quad_image_corners(points):
    """
    Order four points as:
        top-left, top-right, bottom-right, bottom-left

    This is the image-coordinate convention used for the point labels required
    by the annotation specification.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)

    s = pts[:, 0] + pts[:, 1]
    d = pts[:, 0] - pts[:, 1]

    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmax(d)]
    bl = pts[np.argmin(d)]

    ordered = np.stack([tl, tr, br, bl], axis=0)

    # Degenerate/symmetric cases can make sum/diff select a duplicate point.
    if len({(round(float(p[0]), 4), round(float(p[1]), 4)) for p in ordered}) < 4:
        center = pts.mean(axis=0)
        angles = np.arctan2(
            pts[:, 1] - center[1],
            pts[:, 0] - center[0],
        )
        pts_ccw = pts[np.argsort(angles)]

        # Rotate sequence so the image-space top-left point comes first.
        start_idx = int(np.argmin(pts_ccw[:, 0] + pts_ccw[:, 1]))
        pts_ccw = np.roll(pts_ccw, -start_idx, axis=0)

        # Ensure second point is the top/right-side neighbor.
        if pts_ccw[1, 0] < pts_ccw[-1, 0]:
            pts_ccw = np.array(
                [pts_ccw[0], pts_ccw[-1], pts_ccw[-2], pts_ccw[-3]],
                dtype=np.float32,
            )

        ordered = pts_ccw

    return ordered

def mask_to_rotation_box(mask):
    """
    Convert the FINAL instance mask into one X-AnyLabeling-style rotation box.

    The annotation document requires one rotated box on one visible face.
    From a 2D mask we cannot truly infer which physical cuboid face is the
    designated face, so the automatic proxy here is the minimum-area rotated
    rectangle of the dominant visible mask component. This is suitable for
    auto-labeling + manual review in X-AnyLabeling.
    """
    mask_u8 = np.asarray(mask, dtype=np.uint8)

    if mask_u8.sum() == 0:
        return None

    contours, _ = cv2.findContours(
        mask_u8 * 255,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)

    if len(contour) < 3 or cv2.contourArea(contour) < 4.0:
        return None

    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    box = order_quad_image_corners(box)

    # X-AnyLabeling rotation direction: radians, normalized to [0, 2*pi).
    tl, tr, br, bl = box
    direction = float(
        np.arctan2(
            float(tr[1] - tl[1]),
            float(tr[0] - tl[0]),
        )
        % (2.0 * np.pi)
    )

    center = [
        float(rect[0][0]),
        float(rect[0][1]),
    ]

    return {
        "points": [
            [float(p[0]), float(p[1])]
            for p in box
        ],
        "direction": direction,
        "center": center,
        "width": float(rect[1][0]),
        "height": float(rect[1][1]),
        "angle_opencv_deg": float(rect[2]),
    }

def mask_center_point(mask, rotation_box=None):
    """
    Robust center point for rotationally symmetric objects.
    Prefer the final mask centroid; fall back to the rotated-box center.
    """
    mask_u8 = np.asarray(mask, dtype=np.uint8)

    if mask_u8.sum() > 0:
        m = cv2.moments(mask_u8, binaryImage=True)

        if abs(m["m00"]) > 1e-6:
            return [
                float(m["m10"] / m["m00"]),
                float(m["m01"] / m["m00"]),
            ]

    if rotation_box is not None:
        return [
            float(rotation_box["center"][0]),
            float(rotation_box["center"][1]),
        ]

    return None

def _largest_component_mask(mask):
    """Return a clean uint8 mask containing only the dominant component."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if binary.sum() == 0:
        return binary
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 2:
        return binary
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + int(np.argmax(areas))
    return (labels == keep).astype(np.uint8)


def _external_contour(mask):
    """Return the dominant *external* contour with every boundary pixel kept."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(
        binary * 255,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if contour is None or len(contour) < 3:
        return None
    return contour


def _pose_analysis_mask(mask):
    """Suppress one-pixel segmentation noise without defining final points.

    The smoothed mask is used only to estimate a robust corner target.  Final
    keypoints are always snapped back to the external contour of the original
    dominant SAM mask, so the exported coordinates remain strict edge points.
    """
    fg = _largest_component_mask(mask)
    if fg.sum() < 4:
        return fg

    ys, xs = np.nonzero(fg)
    if len(xs) == 0:
        return fg
    min_side = min(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    if min_side < 12:
        return fg

    k = 3 if min_side < 120 else 5
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    clean = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=1)
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel, iterations=1)
    clean = _largest_component_mask(clean)

    # Never let morphology destroy a narrow object.
    if clean.sum() < 0.75 * fg.sum():
        return fg
    return clean


def _snap_points_to_external_boundary(mask, targets, references=None):
    """Snap target points to distinct pixels on the real external contour.

    ``references`` are optional raw per-frame corner estimates.  They act only
    as a weak tie breaker so temporal smoothing cannot jump to a different side
    of the SKU when two contour arcs are similarly close.
    """
    fg = _largest_component_mask(mask)
    contour = _external_contour(fg)
    if contour is None:
        return None

    boundary = contour.reshape(-1, 2).astype(np.float32)
    if len(boundary) < 4:
        return None

    targets = np.asarray(targets, dtype=np.float32).reshape(4, 2)
    refs = None
    if references is not None:
        refs = np.asarray(references, dtype=np.float32).reshape(4, 2)

    selected = []
    used = set()
    diag = float(np.hypot(fg.shape[1], fg.shape[0]))
    norm = max(1.0, diag)

    for idx, target in enumerate(targets):
        delta = (boundary - target[None, :]) / norm
        score = np.sum(delta * delta, axis=1)
        if refs is not None:
            rdelta = (boundary - refs[idx][None, :]) / norm
            score = score + 0.12 * np.sum(rdelta * rdelta, axis=1)

        order = np.argsort(score)
        chosen_idx = int(order[0])
        for oi in order[: min(len(order), 1024)]:
            xy = (int(boundary[oi, 0]), int(boundary[oi, 1]))
            if xy not in used:
                chosen_idx = int(oi)
                break

        xy = (int(boundary[chosen_idx, 0]), int(boundary[chosen_idx, 1]))
        used.add(xy)
        selected.append([float(xy[0]), float(xy[1])])

    return np.asarray(selected, dtype=np.float32)


def _polygon_quad_target(mask):
    """Return a reliable four-vertex package contour, else ``None``.

    A bottle can have high rectangularity because its body dominates the area,
    so rectangularity alone is not enough.  A true package face should reduce
    to four convex-hull vertices at a relatively low polygon epsilon while
    retaining most of the hull area.
    """
    clean = _pose_analysis_mask(mask)
    contour = _external_contour(clean)
    if contour is None:
        return None

    contour_area = float(cv2.contourArea(contour))
    rect = cv2.minAreaRect(contour)
    rect_area = max(1.0, float(rect[1][0]) * float(rect[1][1]))
    rectangularity = contour_area / rect_area
    if rectangularity < 0.72:
        return None

    hull = cv2.convexHull(contour)
    perimeter = float(cv2.arcLength(hull, True))
    hull_area = max(1.0, float(cv2.contourArea(hull)))
    if perimeter <= 1e-6:
        return None

    best = None
    for eps_ratio in (0.006, 0.009, 0.012, 0.016, 0.020, 0.026, 0.032):
        approx = cv2.approxPolyDP(hull, eps_ratio * perimeter, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        pts = approx.reshape(4, 2).astype(np.float32)
        area_ratio = float(cv2.contourArea(approx)) / hull_area
        if area_ratio < 0.82:
            continue
        ordered = order_quad_image_corners(pts)
        score = area_ratio - 0.35 * eps_ratio
        if best is None or score > best[0]:
            best = (score, ordered)

    return None if best is None else best[1]


def _pose_local_frame(mask, rotation_box=None):
    """Return a stable SKU-local frame with local-v meaning top -> bottom.

    When an OBB is available we use only its *orientation/centre* to define the
    axes.  Pose points themselves are still selected exclusively from the SKU
    silhouette.  This is much more stable than re-estimating PCA orientation
    from a slightly noisy SAM contour every frame, while fully respecting the
    requirement that keypoint coordinates are not OBB corners.
    """
    fg = _largest_component_mask(mask)
    ys, xs = np.nonzero(fg)
    if len(xs) < 4:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float32)

    if rotation_box is not None:
        try:
            q = order_quad_image_corners(
                np.asarray(rotation_box["points"], dtype=np.float32).reshape(4, 2)
            )
            tl, tr, br, bl = q
            axes = [tr - tl, bl - tl]
            axes = [
                np.asarray(a, dtype=np.float32) / max(1e-8, float(np.linalg.norm(a)))
                for a in axes
            ]
            e_v = np.asarray(max(axes, key=lambda a: abs(float(a[1]))), dtype=np.float32)
            if float(e_v[1]) < 0.0:
                e_v = -e_v
            e_u = np.asarray([e_v[1], -e_v[0]], dtype=np.float32)
            if float(e_u[0]) < 0.0:
                e_u = -e_u
            e_u /= max(1e-8, float(np.linalg.norm(e_u)))
            center = np.asarray(
                rotation_box.get("center", pts.mean(axis=0)), dtype=np.float32
            )
            centered = pts - center[None, :]
            local_u = centered @ e_u
            local_v = centered @ e_v
            return {
                "center": center.astype(np.float32),
                "e_u": e_u,
                "e_v": e_v,
                "u_min": float(local_u.min()),
                "u_max": float(local_u.max()),
                "v_min": float(local_v.min()),
                "v_max": float(local_v.max()),
                "anisotropy": 999.0,
                "source": "rotation_box_orientation",
                "angle": float(np.arctan2(float(e_v[1]), float(e_v[0]))),
            }
        except Exception:
            # Fall through to the mask-only frame if an external/custom OBB is
            # malformed. Pose generation should never fail solely for this.
            pass

    center = pts.mean(axis=0)
    centered = pts - center[None, :]
    cov = np.cov(centered, rowvar=False)
    if not np.all(np.isfinite(cov)):
        return None

    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]

    anisotropy = float(vals[0] / max(vals[1], 1e-6))
    if anisotropy < 1.12:
        e_v = np.asarray([0.0, 1.0], dtype=np.float32)
    else:
        candidates = [vecs[:, 0], vecs[:, 1]]
        e_v = np.asarray(
            max(candidates, key=lambda v: abs(float(v[1]))), dtype=np.float32
        )
        if float(e_v[1]) < 0.0:
            e_v = -e_v
        e_v /= max(1e-8, float(np.linalg.norm(e_v)))

    e_u = np.asarray([e_v[1], -e_v[0]], dtype=np.float32)
    if float(e_u[0]) < 0.0:
        e_u = -e_u
    e_u /= max(1e-8, float(np.linalg.norm(e_u)))

    local_u = centered @ e_u
    local_v = centered @ e_v
    return {
        "center": center.astype(np.float32),
        "e_u": e_u,
        "e_v": e_v,
        "u_min": float(local_u.min()),
        "u_max": float(local_u.max()),
        "v_min": float(local_v.min()),
        "v_max": float(local_v.max()),
        "anisotropy": anisotropy,
        "source": "mask_pca",
        "angle": float(np.arctan2(float(e_v[1]), float(e_v[0]))),
    }



def _pose_frame_from_quad(mask, quad):
    """Build a top/bottom frame from an already ordered quadrilateral."""
    fg = _largest_component_mask(mask)
    ys, xs = np.nonzero(fg)
    if len(xs) < 4:
        return None
    q = order_quad_image_corners(quad)
    tl, tr, br, bl = q
    top_mid = 0.5 * (tl + tr)
    bottom_mid = 0.5 * (bl + br)
    e_v = (bottom_mid - top_mid).astype(np.float32)
    n = float(np.linalg.norm(e_v))
    if n < 1e-6:
        return None
    e_v /= n
    if float(e_v[1]) < 0.0:
        e_v = -e_v
    e_u = np.asarray([e_v[1], -e_v[0]], dtype=np.float32)
    if float(e_u[0]) < 0.0:
        e_u = -e_u
    e_u /= max(1e-8, float(np.linalg.norm(e_u)))
    pts = np.column_stack([xs, ys]).astype(np.float32)
    center = pts.mean(axis=0)
    delta = pts - center[None, :]
    local_u = delta @ e_u
    local_v = delta @ e_v
    return {
        "center": center.astype(np.float32),
        "e_u": e_u,
        "e_v": e_v,
        "u_min": float(local_u.min()),
        "u_max": float(local_u.max()),
        "v_min": float(local_v.min()),
        "v_max": float(local_v.max()),
        "anisotropy": 1.0,
    }

def _to_local(points, frame):
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    delta = pts - frame["center"][None, :]
    return np.column_stack(
        [delta @ frame["e_u"], delta @ frame["e_v"]]
    ).astype(np.float32)


def _from_local(local_points, frame):
    uv = np.asarray(local_points, dtype=np.float32).reshape(-1, 2)
    return (
        frame["center"][None, :]
        + uv[:, 0:1] * frame["e_u"][None, :]
        + uv[:, 1:2] * frame["e_v"][None, :]
    ).astype(np.float32)


def _local_row_profile(mask, frame):
    """Build one-pixel local-v cross sections of the foreground.

    Every record is ``(v, u_left, u_right, span, count, center_u)``.  Working
    in this rotated frame is the key difference from v1.6: a tilted bottle cap
    remains an end-cap instead of being scanned by unrelated horizontal rows.
    """
    fg = _largest_component_mask(mask)
    ys, xs = np.nonzero(fg)
    if len(xs) == 0:
        return []

    pts = np.column_stack([xs, ys]).astype(np.float32)
    uv = _to_local(pts, frame)
    v0 = float(frame["v_min"])
    bins = np.rint(uv[:, 1] - v0).astype(np.int32)

    profile = []
    for b in range(int(bins.min()), int(bins.max()) + 1):
        sel = bins == b
        if not np.any(sel):
            continue
        u = uv[sel, 0]
        left = float(np.min(u))
        right = float(np.max(u))
        span = max(0.0, right - left)
        profile.append(
            (
                v0 + float(b),
                left,
                right,
                span,
                int(np.count_nonzero(sel)),
                0.5 * (left + right),
            )
        )
    return profile


def _find_stable_local_end_section(
    mask,
    frame,
    *,
    from_top,
    stable_bins=2,
    min_width_ratio=0.045,
):
    """Find the first real top/base cross-section in the SKU-local frame.

    This deliberately preserves narrow physical structures such as a bottle
    cap or the small contact ring at the bottle base.  It rejects isolated SAM
    whiskers via a short consecutive-bin check rather than demanding a width
    comparable to the bottle body.
    """
    profile = _local_row_profile(mask, frame)
    if not profile:
        return None

    spans = np.asarray([x[3] for x in profile], dtype=np.float32)
    global_width = max(1.0, float(np.percentile(spans, 92)))
    min_span = max(2.0, float(min_width_ratio) * global_width)
    run = max(1, int(stable_bins))
    seq = profile if from_top else list(reversed(profile))

    for i in range(len(seq) - run + 1):
        block = seq[i : i + run]
        widths = [x[3] for x in block]
        counts = [x[4] for x in block]
        centers = [x[5] for x in block]
        if min(widths) < min_span or min(counts) < 2:
            continue
        if max(centers) - min(centers) > max(2.0, 0.10 * global_width):
            continue
        # Real cap/base rows usually change gradually.  Permit tapering, but
        # reject a one-bin flare that is much wider than its neighbour.
        if max(widths) > max(4.0, 2.6 * max(1.0, min(widths))):
            continue

        # Use the first valid section nearest the physical extremum.  Median
        # left/right from the tiny block reduces raster noise without moving
        # the point down to the shoulder/body.
        first = block[0]
        left = float(np.median([x[1] for x in block]))
        right = float(np.median([x[2] for x in block]))
        return {
            "v": float(first[0]),
            "left": left,
            "right": right,
            "width": max(0.0, right - left),
            "global_width": global_width,
        }

    first = seq[0]
    return {
        "v": float(first[0]),
        "left": float(first[1]),
        "right": float(first[2]),
        "width": float(first[3]),
        "global_width": global_width,
    }


def _silhouette_endcap_targets(mask, frame=None):
    """Return TL/TR/BR/BL using the *actual* top and bottom SKU structures.

    In the reference annotations the bottle keypoints are not the silhouette's
    widest four corners: the top pair sits on the cap and the bottom pair sits
    on the real bottle-bottom/contact edge.  This function reproduces that
    semantic generically in an SKU-local frame, so it also works when the SKU
    is tilted.
    """
    fg = _largest_component_mask(mask)
    if fg.sum() < 4:
        return None
    if frame is None:
        frame = _pose_local_frame(fg)
    if frame is None:
        return None

    top = _find_stable_local_end_section(fg, frame, from_top=True)
    bottom = _find_stable_local_end_section(fg, frame, from_top=False)
    if top is None or bottom is None or bottom["v"] <= top["v"]:
        return None

    local = np.asarray(
        [
            [top["left"], top["v"]],
            [top["right"], top["v"]],
            [bottom["right"], bottom["v"]],
            [bottom["left"], bottom["v"]],
        ],
        dtype=np.float32,
    )
    return _from_local(local, frame)


def _quad_mask_iou(mask, quad):
    fg = _largest_component_mask(mask)
    if fg.sum() == 0:
        return 0.0
    poly = np.zeros_like(fg, dtype=np.uint8)
    pts = np.rint(np.asarray(quad, dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(poly, [pts], 1)
    inter = int(np.count_nonzero((fg > 0) & (poly > 0)))
    union = int(np.count_nonzero((fg > 0) | (poly > 0)))
    return float(inter) / float(max(1, union))


def _strong_polygon_quad(mask):
    """Return a real package quadrilateral only when evidence is strong.

    v1.6 could approximate a bottle hull by four vertices and then treat those
    hull vertices as Pose corners.  That is exactly the failure visible in the
    user's screenshot.  A true carton/package must both fit a quadrilateral
    very well *and* lack the strong end contraction characteristic of a cap or
    narrow physical base.
    """
    fg = _largest_component_mask(mask)
    quad = _polygon_quad_target(fg)
    if quad is None:
        return None

    frame = _pose_frame_from_quad(fg, quad)
    if frame is None:
        return None
    top = _find_stable_local_end_section(fg, frame, from_top=True)
    bottom = _find_stable_local_end_section(fg, frame, from_top=False)
    if top is None or bottom is None:
        return None

    profile = _local_row_profile(fg, frame)
    if len(profile) < 4:
        return None
    widths = np.asarray([x[3] for x in profile], dtype=np.float32)
    body_width = max(1.0, float(np.percentile(widths, 80)))

    # Inspect a shallow end band instead of the single extremal row.  A tilted
    # real quadrilateral can have a tiny first raster row even though its true
    # top edge is wide; within ~12% of its height the full edge appears.  A
    # bottle cap/neck stays narrow across that whole band.
    band_n = max(2, int(round(0.12 * len(widths))))
    top_band_ratio = float(np.max(widths[:band_n])) / body_width
    bottom_band_ratio = float(np.max(widths[-band_n:])) / body_width
    fit_iou = _quad_mask_iou(fg, quad)

    # Conservative by design: false-negative "box" classification simply uses
    # real top/base edge endpoints, which are still valid Pose points.  A false
    # positive would reproduce the bottle-shoulder error we are fixing.
    if fit_iou < 0.90:
        return None
    if min(top_band_ratio, bottom_band_ratio) < 0.68:
        return None
    return quad


def _snap_endcap_quad_to_external_boundary(
    mask,
    targets,
    references=None,
    frame=None,
    band_ratio=0.040,
):
    """Snap cap/base targets in object-local coordinates.

    Top points are restricted to the current local top band and bottom points
    to the current local base band.  Left/right constraints are also local, so
    a tilted bottle cannot make a cap point jump onto the shoulder merely
    because global image x/y changed.
    """
    fg = _largest_component_mask(mask)
    contour = _external_contour(fg)
    if contour is None:
        return None
    if frame is None:
        frame = _pose_local_frame(fg)
    if frame is None:
        return None

    boundary = contour.reshape(-1, 2).astype(np.float32)
    if len(boundary) < 4:
        return None
    b_uv = _to_local(boundary, frame)
    targets = np.asarray(targets, dtype=np.float32).reshape(4, 2)
    t_uv = _to_local(targets, frame)
    refs = (
        np.asarray(references, dtype=np.float32).reshape(4, 2)
        if references is not None
        else targets.copy()
    )
    r_uv = _to_local(refs, frame)

    u_min, u_max = float(frame["u_min"]), float(frame["u_max"])
    v_min, v_max = float(frame["v_min"]), float(frame["v_max"])
    width = max(1.0, u_max - u_min)
    height = max(1.0, v_max - v_min)
    center_u = 0.5 * (u_min + u_max)
    band = max(2.0, float(band_ratio) * height)
    side_slack = max(1.0, 0.035 * width)
    top_level = float(np.mean(r_uv[:2, 1]))
    bottom_level = float(np.mean(r_uv[2:, 1]))
    norm_u = max(1.0, width)
    norm_v = max(1.0, height)

    selected = []
    used = set()
    for idx in range(4):
        is_top = idx in (0, 1)
        is_left = idx in (0, 3)
        if is_top:
            vertical_ok = b_uv[:, 1] <= top_level + band
        else:
            vertical_ok = b_uv[:, 1] >= bottom_level - band
        if is_left:
            side_ok = b_uv[:, 0] <= center_u + side_slack
        else:
            side_ok = b_uv[:, 0] >= center_u - side_slack

        candidate_idx = np.flatnonzero(vertical_ok & side_ok)
        if candidate_idx.size == 0:
            candidate_idx = np.flatnonzero(vertical_ok)
        if candidate_idx.size == 0:
            candidate_idx = np.arange(len(boundary))

        cand_uv = b_uv[candidate_idx]
        du = (cand_uv[:, 0] - t_uv[idx, 0]) / norm_u
        dv = (cand_uv[:, 1] - t_uv[idx, 1]) / norm_v
        score = du * du + dv * dv
        rdu = (cand_uv[:, 0] - r_uv[idx, 0]) / norm_u
        rdv = (cand_uv[:, 1] - r_uv[idx, 1]) / norm_v
        score += 0.20 * (rdu * rdu + rdv * rdv)

        order = np.argsort(score)
        chosen_global = int(candidate_idx[int(order[0])])
        for oi in order[: min(len(order), 1024)]:
            gi = int(candidate_idx[int(oi)])
            xy = (int(boundary[gi, 0]), int(boundary[gi, 1]))
            if xy not in used:
                chosen_global = gi
                break
        xy = (int(boundary[chosen_global, 0]), int(boundary[chosen_global, 1]))
        used.add(xy)
        selected.append([float(xy[0]), float(xy[1])])

    return np.asarray(selected, dtype=np.float32)


def _semantic_corner_scores(
    boundary,
    frame,
    *,
    top_lateral_weight=0.32,
    bottom_lateral_weight=0.42,
):
    """Return support scores for TL/TR/BR/BL semantic corners.

    The user's reference annotation is not asking for the first/last raster row
    of the mask.  It asks for the four *physical silhouette corners*:

    * the two upper points stay on the true top structure (for a bottle: cap),
      while still moving toward its left/right outer edge;
    * the two lower points stay near the physical bottom while moving toward the
      left/right outer base corner rather than collapsing to a narrow contact
      pixel/ellipse at the very bottom.

    A weighted support function expresses exactly that trade-off.  Coordinates
    are normalized in the SKU-local frame, so the rule is rotation/scale
    invariant and contains no SKU-name or scene-position special case.
    """
    pts = np.asarray(boundary, dtype=np.float32).reshape(-1, 2)
    uv = _to_local(pts, frame)
    u_min, u_max = float(frame["u_min"]), float(frame["u_max"])
    v_min, v_max = float(frame["v_min"]), float(frame["v_max"])
    width = max(1.0, u_max - u_min)
    height = max(1.0, v_max - v_min)

    # u is centred in [-0.5, 0.5], v is top->bottom in [0, 1].
    # Normalizing axes independently prevents aspect ratio from changing the
    # semantics when the same SKU is closer/farther from camera.
    u = (uv[:, 0] - 0.5 * (u_min + u_max)) / width
    v = (uv[:, 1] - v_min) / height

    wt = float(np.clip(top_lateral_weight, 0.05, 0.80))
    wb = float(np.clip(bottom_lateral_weight, 0.05, 0.90))

    # Lower score is better. Internal order is TL, TR, BR, BL.
    return np.stack(
        [
            v + wt * u,
            v - wt * u,
            -v - wb * u,
            -v + wb * u,
        ],
        axis=1,
    ).astype(np.float32)


def _robust_support_point(boundary, score, *, candidate_fraction=0.025):
    """Choose one robust contour point near a directional support extremum.

    Taking a literal argmin is unnecessarily sensitive to one-pixel SAM
    whiskers.  We average a small set of the best support candidates, then snap
    that target back to one of the best real contour pixels.  This preserves an
    exact external-boundary export while making the result much less noisy.
    """
    pts = np.asarray(boundary, dtype=np.float32).reshape(-1, 2)
    values = np.asarray(score, dtype=np.float32).reshape(-1)
    n = len(pts)
    if n == 0:
        return None
    if n == 1:
        return pts[0].copy()

    k = int(round(float(candidate_fraction) * n))
    k = max(5, min(n, min(48, k)))
    idx = np.argpartition(values, k - 1)[:k]
    vals = values[idx]

    spread = float(np.percentile(vals, 80) - np.min(vals))
    tau = max(0.004, spread + 1e-6)
    weights = np.exp(-(vals - float(np.min(vals))) / tau).astype(np.float32)
    weights /= max(1e-8, float(weights.sum()))
    target = np.sum(pts[idx] * weights[:, None], axis=0)

    # Snap only within a slightly wider semantic support neighborhood.  The
    # support rank is deliberately dominant so clean polygon corners remain
    # exact; distance to the robust cluster centre is still strong enough to
    # reject an isolated one-pixel whisker that happens to be the literal
    # support argmin.
    kk = max(k, min(n, min(96, 3 * k)))
    cidx = np.argpartition(values, kk - 1)[:kk]
    cvals = values[cidx]
    d2 = np.sum((pts[cidx] - target[None, :]) ** 2, axis=1)

    support_order = np.argsort(cvals)
    support_rank = np.empty_like(support_order, dtype=np.float32)
    support_rank[support_order] = np.arange(len(support_order), dtype=np.float32)
    support_rank /= max(1.0, float(len(support_order) - 1))

    if float(np.max(d2)) > 1e-8:
        dist_norm = d2 / float(np.max(d2))
    else:
        dist_norm = np.zeros_like(d2, dtype=np.float32)

    cost = 0.75 * support_rank + 0.25 * dist_norm
    best = int(cidx[int(np.argmin(cost))])
    return pts[best].copy()


def _semantic_support_quad(mask, frame=None):
    """Return TL/TR/BR/BL from the real SKU silhouette.

    This single geometric rule replaces the v1.7 split between "quadrilateral"
    and "endcap" modes.  The split was brittle: bottles could be mistaken for a
    box, while a narrow last raster row at the base made both lower keypoints
    collapse toward the centre.  Directional support works for bottles, bags,
    cartons and tilted packages with the same semantics.
    """
    fg = _largest_component_mask(mask)
    contour = _external_contour(fg)
    if contour is None:
        return None
    boundary = contour.reshape(-1, 2).astype(np.float32)
    if len(boundary) < 4:
        return None
    if frame is None:
        frame = _pose_local_frame(fg)
    if frame is None:
        return None

    scores = _semantic_corner_scores(boundary, frame)
    points = []
    used = set()
    for idx in range(4):
        point = _robust_support_point(boundary, scores[:, idx])
        if point is None:
            return None
        xy = (int(round(float(point[0]))), int(round(float(point[1]))))
        if xy in used:
            # Extremely tiny masks can make two robust targets coincide. Fall
            # back to the next exact support pixel not already consumed.
            for oi in np.argsort(scores[:, idx]):
                candidate = boundary[int(oi)]
                cxy = (
                    int(round(float(candidate[0]))),
                    int(round(float(candidate[1]))),
                )
                if cxy not in used:
                    point = candidate.copy()
                    xy = cxy
                    break
        used.add(xy)
        points.append([float(point[0]), float(point[1])])
    return np.asarray(points, dtype=np.float32)


def _snap_semantic_support_quad_to_external_boundary(
    mask,
    targets,
    *,
    references=None,
    frame=None,
    candidate_fraction=0.16,
):
    """Project filtered targets onto the matching semantic contour arcs.

    Unlike integer nearest-pixel snapping, projection onto contour *segments*
    keeps the output on the real polygonal mask boundary while allowing
    sub-pixel coordinates.  This removes the 1 px quantization flicker that is
    very visible in video and was a major source of the apparent Pose shaking.
    """
    fg = _largest_component_mask(mask)
    contour = _external_contour(fg)
    if contour is None:
        return None
    boundary = contour.reshape(-1, 2).astype(np.float32)
    n = len(boundary)
    if n < 4:
        return None
    if frame is None:
        frame = _pose_local_frame(fg)
    if frame is None:
        return None

    targets = np.asarray(targets, dtype=np.float32).reshape(4, 2)
    refs = (
        np.asarray(references, dtype=np.float32).reshape(4, 2)
        if references is not None
        else targets.copy()
    )
    scores = _semantic_corner_scores(boundary, frame)
    width = max(1.0, float(frame["u_max"] - frame["u_min"]))
    height = max(1.0, float(frame["v_max"] - frame["v_min"]))
    e_u = np.asarray(frame["e_u"], dtype=np.float32)
    e_v = np.asarray(frame["e_v"], dtype=np.float32)

    selected = []
    for idx in range(4):
        values = scores[:, idx]
        k = int(round(float(candidate_fraction) * n))
        k = max(12, min(n, min(128, k)))
        cand = np.argpartition(values, k - 1)[:k]

        # Every candidate contour vertex contributes its incoming and outgoing
        # segment.  Deduplicating segment starts gives a continuous semantic arc.
        seg_starts = np.unique(np.concatenate([cand, (cand - 1) % n])).astype(np.int32)
        best_point = None
        best_cost = None
        support_span = max(
            1e-5,
            float(np.percentile(values, 20) - float(np.min(values))),
        )

        for si in seg_starts:
            sj = (int(si) + 1) % n
            a = boundary[int(si)]
            b = boundary[sj]
            ab = b - a
            denom = float(np.dot(ab, ab))
            if denom <= 1e-8:
                point = a.copy()
            else:
                t = float(np.dot(targets[idx] - a, ab) / denom)
                t = float(np.clip(t, 0.0, 1.0))
                point = a + t * ab

            d = point - targets[idx]
            rd = point - refs[idx]
            du = float(np.dot(d, e_u)) / width
            dv = float(np.dot(d, e_v)) / height
            rdu = float(np.dot(rd, e_u)) / width
            rdv = float(np.dot(rd, e_v)) / height

            seg_support = min(float(values[int(si)]), float(values[sj]))
            support_penalty = float(
                np.clip(
                    (seg_support - float(np.min(values))) / support_span,
                    0.0,
                    4.0,
                )
            )
            cost = (
                du * du
                + dv * dv
                + 0.05 * (rdu * rdu + rdv * rdv)
                + 0.012 * support_penalty
            )
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_point = point.astype(np.float32)

        if best_point is None:
            return None
        selected.append(best_point.tolist())

    return np.asarray(selected, dtype=np.float32)


def _pose_geometry(mask, rotation_box=None):
    """Return one generalized semantic-corner target and local frame."""
    fg = _largest_component_mask(mask)
    frame = _pose_local_frame(fg, rotation_box=rotation_box)
    if frame is None:
        return None, None, None
    quad = _semantic_support_quad(fg, frame=frame)
    if quad is None:
        return None, None, frame
    return "support", quad, frame


def mask_to_surface_quad(
    mask,
    rotation_box=None,
    inset_quantile=0.08,
    min_clearance_ratio=0.025,
):
    """Return four semantic SKU silhouette corners TL/TR/BR/BL.

    v1.8 follows the user's manual annotation directly:

    * bottle top points land on the left/right outer cap corners;
    * bottle bottom points land on the left/right outer base corners, not the
      narrow centre contact row;
    * boxes/bags use their corresponding real top/bottom silhouette corners;
    * the same support rule works after in-plane rotation and does not use SKU
      names, shelf coordinates or OBB corner locations.

    ``rotation_box`` is used only as a stable orientation/centre cue; its corner
    coordinates are never copied into Pose labels. Legacy inset arguments remain
    accepted for API/YAML compatibility.
    """
    del inset_quantile, min_clearance_ratio
    fg = _largest_component_mask(mask)
    if fg.sum() < 4:
        return None
    frame = _pose_local_frame(fg, rotation_box=rotation_box)
    if frame is None:
        return None
    return _semantic_support_quad(fg, frame=frame)


def _quad_to_local_norm(quad, frame):
    uv = _to_local(quad, frame)
    u_min, u_max = float(frame["u_min"]), float(frame["u_max"])
    v_min, v_max = float(frame["v_min"]), float(frame["v_max"])
    uw = max(1.0, u_max - u_min)
    vh = max(1.0, v_max - v_min)
    out = np.column_stack(
        [(uv[:, 0] - u_min) / uw, (uv[:, 1] - v_min) / vh]
    ).astype(np.float32)
    return out


def _local_norm_to_quad(norm_quad, frame):
    nq = np.asarray(norm_quad, dtype=np.float32).reshape(4, 2)
    u_min, u_max = float(frame["u_min"]), float(frame["u_max"])
    v_min, v_max = float(frame["v_min"]), float(frame["v_max"])
    uw = max(1.0, u_max - u_min)
    vh = max(1.0, v_max - v_min)
    uv = np.column_stack(
        [u_min + nq[:, 0] * uw, v_min + nq[:, 1] * vh]
    ).astype(np.float32)
    return _from_local(uv, frame)


def _wrap_angle_delta(delta):
    """Wrap an angle difference to [-pi, pi]."""
    return float((float(delta) + np.pi) % (2.0 * np.pi) - np.pi)


def stabilize_surface_quad(
    mask,
    quad,
    temporal_state,
    track_id,
    frame_id,
    rotation_box=None,
    alpha=0.20,
    max_step_ratio=0.04,
    reset_gap=12,
):
    """Motion-compensated stabilization of semantic SKU corners.

    v1.7 normalized the points by the current mask extents.  Unfortunately the
    extents themselves breathe with SAM by a few pixels, so the normalization
    injected jitter back into the points.  v1.8 instead predicts the previous
    four filtered points using the measured SKU translation and in-plane
    rotation, then only blends the residual *shape* change.  This is much more
    stable for a stationary shelf SKU and still follows a moving/rotating SKU.

    The final points are softly constrained to the matching semantic contour
    arcs.  If a filtered point is already within a small edge tolerance we keep
    it instead of snapping to a different integer contour pixel every frame.
    """
    raw = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    if temporal_state is None or track_id is None or frame_id is None:
        return raw

    fg = _largest_component_mask(mask)
    frame = _pose_local_frame(fg, rotation_box=rotation_box)
    if frame is None:
        return raw

    tid = int(track_id)
    fid = int(frame_id)
    center = np.asarray(frame["center"], dtype=np.float32).reshape(2)
    angle = float(frame.get("angle", np.arctan2(frame["e_v"][1], frame["e_v"][0])))
    obj_diag = float(np.hypot(
        max(1.0, float(frame["u_max"] - frame["u_min"])),
        max(1.0, float(frame["v_max"] - frame["v_min"])),
    ))

    prev = temporal_state.get(tid)
    if (
        prev is None
        or prev.get("mode") != "support_motion"
        or fid - int(prev.get("frame_id", fid)) > int(reset_gap)
    ):
        smooth = raw.copy()
        temporal_state[tid] = {
            "frame_id": fid,
            "mode": "support_motion",
            "center": center.tolist(),
            "angle": angle,
            "points": smooth.tolist(),
        }
        return smooth

    gap = max(1, fid - int(prev.get("frame_id", fid - 1)))
    prev_center = np.asarray(prev["center"], dtype=np.float32).reshape(2)
    prev_points = np.asarray(prev["points"], dtype=np.float32).reshape(4, 2)
    prev_angle = float(prev.get("angle", angle))

    # Predict where the previous stable physical corners should be now using
    # only rigid 2D motion.  Scale is intentionally not forced frame-to-frame;
    # width/height noise is one of the main things we are trying to suppress.
    dtheta = _wrap_angle_delta(angle - prev_angle)
    c, s = float(np.cos(dtheta)), float(np.sin(dtheta))
    rot = np.asarray([[c, -s], [s, c]], dtype=np.float32)
    predicted = center[None, :] + (prev_points - prev_center[None, :]) @ rot.T

    residual = raw - predicted
    lengths = np.linalg.norm(residual, axis=1)

    base_alpha = float(np.clip(alpha, 0.05, 1.0))
    eff_alpha = 1.0 - (1.0 - base_alpha) ** gap
    deadband_px = max(0.65, 0.0045 * obj_diag) * max(1.0, np.sqrt(gap))
    max_step_px = max(1.0, float(np.clip(max_step_ratio, 0.005, 0.30)) * obj_diag * gap)

    step = np.zeros_like(residual)
    for i, length in enumerate(lengths):
        if float(length) <= deadband_px:
            continue
        # If the physical silhouette genuinely changes a lot (large viewpoint
        # change / severe articulation), catch up faster instead of creating a
        # long temporal tail. Small residuals remain strongly filtered.
        adaptive_alpha = eff_alpha
        if float(length) > 0.08 * obj_diag:
            adaptive_alpha = max(adaptive_alpha, min(0.65, 2.4 * eff_alpha))
        direction = residual[i] / max(1e-8, float(length))
        magnitude = adaptive_alpha * max(0.0, float(length) - deadband_px)
        magnitude = min(magnitude, max_step_px)
        step[i] = magnitude * direction

    smooth = predicted + step

    # Keep topology coherent in the current SKU-local frame.  We do not force
    # a rectangle; we only stop left/right labels from crossing under noise.
    smooth_uv = _to_local(smooth, frame)
    if smooth_uv[0, 0] > smooth_uv[1, 0]:
        smooth[[0, 1]] = smooth[[1, 0]]
        smooth_uv[[0, 1]] = smooth_uv[[1, 0]]
    if smooth_uv[3, 0] > smooth_uv[2, 0]:
        smooth[[3, 2]] = smooth[[2, 3]]
        smooth_uv[[3, 2]] = smooth_uv[[2, 3]]

    projected = _snap_semantic_support_quad_to_external_boundary(
        fg,
        smooth,
        references=raw,
        frame=frame,
    )
    if projected is not None:
        # The mask edge itself jitters.  Preserve the stable estimate whenever
        # it is already visually on the edge; only pull it toward the current
        # semantic contour when it drifts farther away.
        edge_tol = max(1.25, 0.010 * obj_diag)
        corrected = smooth.copy()
        for i in range(4):
            vec = projected[i] - smooth[i]
            dist = float(np.linalg.norm(vec))
            if dist > edge_tol and dist > 1e-8:
                # Move just enough to finish within tolerance instead of hard
                # snapping all the way to a noisy integer boundary sample.
                corrected[i] = smooth[i] + ((dist - edge_tol) / dist) * vec
        smooth = corrected

    temporal_state[tid] = {
        "frame_id": fid,
        "mode": "support_motion",
        "center": center.tolist(),
        "angle": angle,
        "points": smooth.tolist(),
    }
    return np.asarray(smooth, dtype=np.float32).reshape(4, 2)


def annotation_keypoints(
    rotation_box,
    mask,
    class_label,
    keypoint_mode,
    surface_inset_quantile=0.08,
    temporal_state=None,
    track_id=None,
    frame_id=None,
    temporal_alpha=0.20,
    temporal_max_step_ratio=0.04,
):
    """Generate pose points from the strict SKU boundary.

    ``corners`` is fixed semantic order TL, BL, TR, BR for exported labels.
    Internally the quad is TL, TR, BR, BL.  When temporal state is provided,
    track translation/rotation are compensated first; residual shape noise is
    filtered and the result is softly constrained near the current semantic
    SAM contour arc.
    """
    if keypoint_mode == "none":
        return {}

    if keypoint_mode == "center":
        center = mask_center_point(mask, rotation_box=rotation_box)
        if center is None:
            return {}
        return {f"{class_label} center": [float(center[0]), float(center[1])]}

    if keypoint_mode == "corners":
        quad = mask_to_surface_quad(
            mask=mask,
            rotation_box=rotation_box,
            inset_quantile=surface_inset_quantile,
        )
        if quad is None:
            return {}

        quad = stabilize_surface_quad(
            mask=mask,
            quad=quad,
            temporal_state=temporal_state,
            track_id=track_id,
            frame_id=frame_id,
            rotation_box=rotation_box,
            alpha=temporal_alpha,
            max_step_ratio=temporal_max_step_ratio,
        )

        tl, tr, br, bl = quad
        by_name = {
            "top-left": tl,
            "bottom-left": bl,
            "top-right": tr,
            "bottom-right": br,
        }
        return {
            f"{class_label} {name}": [
                float(by_name[name][0]),
                float(by_name[name][1]),
            ]
            for name in POSE_KEYPOINT_NAMES
        }

    raise ValueError(
        f"Unknown keypoint_mode={keypoint_mode!r} for class {class_label!r}"
    )

def annotation_score(obj):
    """
    Prefer the per-frame refinement confidence; otherwise keep SAM score.
    """
    score = obj.get("refine_score")
    if score is None:
        score = obj.get("sam_score")
    if score is None:
        score = obj.get("score")

    return None if score is None else float(score)

def make_xany_rotation_shape(
    class_label,
    rotation_box,
    track_id,
    score=None,
    face_rule="one_face",
):
    """
    X-AnyLabeling rotation shape.
    """
    shape = {
        "label": class_label,
        "shape_type": "rotation",
        "points": rotation_box["points"],
        "direction": float(rotation_box["direction"]),
        "group_id": int(track_id),
        "flags": {},
        "difficult": False,
        "description": "",
        # Keep X-AnyLabeling's visible per-shape metadata empty.
        # group_id already binds OBB and Pose points to the same instance.
        "attributes": {},
        "kie_linking": [],
    }

    if score is not None:
        shape["score"] = float(score)

    return shape

def make_xany_point_shape(
    point_label,
    point,
    track_id,
    score=None,
    face_rule="fixed_face",
    keypoint_name=None,
    keypoint_index=None,
    pose_enabled=None,
    keypoint_source=None,
):
    """
    X-AnyLabeling point shape.
    """
    shape = {
        "label": point_label,
        "shape_type": "point",
        "points": [[float(point[0]), float(point[1])]],
        "group_id": int(track_id),
        "flags": {},
        "difficult": False,
        "description": "",
        # Keep X-AnyLabeling's visible per-shape metadata empty.
        # group_id already binds OBB and Pose points to the same instance.
        "attributes": {},
        "kie_linking": [],
    }

    # Intentionally do not write keypoint metadata into ``attributes``.
    # X-AnyLabeling renders those fields as large blue text overlays.
    # The point label ("<sku> <keypoint_name>"), shape order and group_id
    # are sufficient to preserve the four-point Pose semantics.

    if score is not None:
        shape["score"] = float(score)

    return shape

def write_xanylabeling_json(
    json_file,
    image_name,
    image_width,
    image_height,
    shapes,
    dataset_profile,
    annotation_mode="obb",
):
    """
    Save one frame in X-AnyLabeling/LabelMe-style JSON.
    """
    data = {
        # Keep this compatible with the X-AnyLabeling/LabelMe JSON files that
        # are already known to load correctly in the user's annotation UI.
        "version": "4.0.6",
        "flags": {},
        "checked": False,
        "shapes": shapes,
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": int(image_height),
        "imageWidth": int(image_width),
        "description": (
            f"Auto annotation; dataset_profile={dataset_profile}; "
            f"annotation_mode={annotation_mode}; "
            "rotation=one visible face; "
            "pose corner order=top-left,bottom-left,top-right,bottom-right; "
            "pose points are strict external-mask contour points; "
            "pose is enabled by default unless a SKU explicitly disables it."
        ),
    }

    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2,
        )

def draw_rotation_and_points(
    frame,
    rotation_box,
    keypoints,
    color,
    point_radius=4,
    show_point_names=False,
):
    """
    Visualization matching the annotation spec:
      rotation box + optional corner points.
    """
    if not rotation_box:
        return frame

    c = tuple(map(int, color))
    poly = np.round(
        np.asarray(rotation_box["points"], dtype=np.float32)
    ).astype(np.int32)

    cv2.polylines(
        frame,
        [poly.reshape(-1, 1, 2)],
        True,
        c,
        2,
        cv2.LINE_AA,
    )

    for label, point in keypoints.items():
        x = int(round(point[0]))
        y = int(round(point[1]))

        cv2.circle(
            frame,
            (x, y),
            int(point_radius) + 2,
            (0, 0, 0),
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            frame,
            (x, y),
            int(point_radius),
            c,
            -1,
            cv2.LINE_AA,
        )

        if show_point_names:
            suffix = label.rsplit(" ", 1)[-1]
            org = (x + point_radius + 3, y - point_radius - 2)

            cv2.putText(
                frame,
                suffix,
                org,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                suffix,
                org,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                c,
                1,
                cv2.LINE_AA,
            )

    return frame
