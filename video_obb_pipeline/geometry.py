"""Geometry, bounding-box, and binary-mask primitives shared by all stages."""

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

def bbox_iou(a, b):
    x1 = max(a["x1"], b["x1"])
    y1 = max(a["y1"], b["y1"])
    x2 = min(a["x2"], b["x2"])
    y2 = min(a["y2"], b["y2"])

    iw = max(0, x2 - x1)
    ih = max(0, y2 - y1)
    inter = iw * ih

    area_a = max(0, a["x2"] - a["x1"]) * max(0, a["y2"] - a["y1"])
    area_b = max(0, b["x2"] - b["x1"]) * max(0, b["y2"] - b["y1"])
    union = area_a + area_b - inter

    return inter / union if union > 0 else 0.0

def bbox_center(box):
    return (
        0.5 * (box["x1"] + box["x2"]),
        0.5 * (box["y1"] + box["y2"]),
    )

def bbox_area(box):
    return max(1.0, float(box["x2"] - box["x1"]) * float(box["y2"] - box["y1"]))

def center_distance_ratio(a, b, width, height):
    ax, ay = bbox_center(a)
    bx, by = bbox_center(b)

    dx = ax - bx
    dy = ay - by
    diag = max(1.0, float(np.hypot(width, height)))

    return float(np.hypot(dx, dy) / diag)

def area_ratio(a, b):
    aa = bbox_area(a)
    bb = bbox_area(b)
    return min(aa, bb) / max(aa, bb)

def norm_xywh_to_xyxy(box, width, height):
    if box is None or len(box) != 4:
        return None

    x, y, w, h = map(float, box)

    x1 = max(0, min(width - 1, int(round(x * width))))
    y1 = max(0, min(height - 1, int(round(y * height))))
    x2 = max(0, min(width, int(round((x + w) * width))))
    y2 = max(0, min(height, int(round((y + h) * height))))

    if x2 <= x1 or y2 <= y1:
        return None

    return {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
    }

def mask_bbox(mask):
    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    return {
        "x1": int(xs.min()),
        "y1": int(ys.min()),
        "x2": int(xs.max()) + 1,
        "y2": int(ys.max()) + 1,
    }

def normalize_mask(mask, width, height):
    mask = np.asarray(mask).squeeze().astype(np.uint8)

    if mask.shape != (height, width):
        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

    return mask.astype(bool)

def expand_bbox(box, width, height, padding_ratio):
    x1, y1, x2, y2 = map(
        float, (box["x1"], box["y1"], box["x2"], box["y2"])
    )
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * float(padding_ratio)
    py = bh * float(padding_ratio)

    return {
        "x1": max(0, int(np.floor(x1 - px))),
        "y1": max(0, int(np.floor(y1 - py))),
        "x2": min(width, int(np.ceil(x2 + px))),
        "y2": min(height, int(np.ceil(y2 + py))),
    }

def binary_mask_iou(a, b):
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 0.0

def binary_mask_area_ratio(a, b):
    aa = int(np.asarray(a, dtype=bool).sum())
    bb = int(np.asarray(b, dtype=bool).sum())
    if aa <= 0 or bb <= 0:
        return 0.0
    return float(min(aa, bb) / max(aa, bb))

def keep_component_overlapping(mask, reference_mask):
    mask_u8 = np.asarray(mask, dtype=np.uint8)

    if mask_u8.sum() == 0:
        return mask_u8.astype(bool)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_u8, connectivity=8
    )

    if n <= 2:
        return mask_u8.astype(bool)

    reference_mask = np.asarray(reference_mask, dtype=bool)
    best_label = None
    best_overlap = -1
    best_area = -1

    for label in range(1, n):
        component = labels == label
        overlap = int(np.logical_and(component, reference_mask).sum())
        area = int(stats[label, cv2.CC_STAT_AREA])

        if overlap > best_overlap or (
            overlap == best_overlap and area > best_area
        ):
            best_label = label
            best_overlap = overlap
            best_area = area

    return labels == best_label if best_label is not None else mask_u8.astype(bool)

def coarse_box_to_crop_cxcywh(coarse_mask_crop):
    box = mask_bbox(coarse_mask_crop)
    if box is None:
        return None

    h, w = coarse_mask_crop.shape[:2]
    x1, y1 = float(box["x1"]), float(box["y1"])
    x2, y2 = float(box["x2"]), float(box["y2"])

    cx = ((x1 + x2) * 0.5) / float(w)
    cy = ((y1 + y2) * 0.5) / float(h)
    bw = (x2 - x1) / float(w)
    bh = (y2 - y1) / float(h)

    return [
        float(np.clip(cx, 0.0, 1.0)),
        float(np.clip(cy, 0.0, 1.0)),
        float(np.clip(bw, 1e-6, 1.0)),
        float(np.clip(bh, 1e-6, 1.0)),
    ]
