"""Deterministic semantic colors and human-viewable instance-mask previews."""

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

from .config import V6_LABEL_COLORS_BGR
from .geometry import mask_bbox

def configure_label_colors(class_config):
    """Register optional per-class BGR colors from an external SKU catalog.

    The existing label_color() implementation is intentionally left unchanged;
    we extend the imported palette instead so legacy rendering remains byte-for-
    byte equivalent for built-in profiles.
    """
    for cfg in class_config or []:
        color = cfg.get("color_bgr")
        if color is None:
            continue
        try:
            b, g, r = [int(x) for x in color]
        except Exception:
            continue
        V6_LABEL_COLORS_BGR[str(cfg.get("label"))] = (b, g, r)


def track_color(track_id):
    # Legacy fallback for profiles that do not have an explicit class palette.
    return (
        55 + (track_id * 67) % 190,
        55 + (track_id * 131) % 190,
        55 + (track_id * 197) % 190,
    )

def label_color(label, track_id=0):
    """Return a stable color for a semantic class.

    The corrected v6 classes use a fixed palette.  Other legacy profiles fall
    back to a deterministic label hash so two objects with the same label still
    receive the same color.
    """
    label = str(label or 'unknown_product')
    if label in V6_LABEL_COLORS_BGR:
        return V6_LABEL_COLORS_BGR[label]

    # Deterministic label-based fallback; unlike track_color this does not vary
    # between instances of the same class.
    seed = sum((i + 1) * ord(ch) for i, ch in enumerate(label))
    return (
        55 + (seed * 67) % 190,
        55 + (seed * 131) % 190,
        55 + (seed * 197) % 190,
    )

def colorize_instance_mask(
    mask_ids,
    objects=None,
    track_labels=None,
    stable_id_mode=False,
    draw_labels=True,
):
    """Create a human-viewable BGR preview for a uint16 instance-id mask.

    Raw/stable/refined mask PNGs remain uint16 because their pixel value carries
    an instance identifier.  Those values are commonly only 1..N and therefore
    look black in normal image viewers.  This helper maps every instance to a
    visible semantic color without changing the machine-readable mask.

    ``stable_id_mode=True`` means pixel value == stable_track_id + 1.
    Otherwise ``objects`` is used to map SAM instance_value -> stable track_id.
    """
    if mask_ids is None:
        return None

    ids = np.asarray(mask_ids)
    if ids.ndim != 2:
        raise ValueError(f"instance mask must be HxW, got shape={ids.shape}")

    h, w = ids.shape
    preview = np.zeros((h, w, 3), dtype=np.uint8)
    track_labels = track_labels or {}

    instance_to_track = {}
    if stable_id_mode:
        for value in np.unique(ids):
            value = int(value)
            if value > 0:
                instance_to_track[value] = value - 1
    else:
        for obj in objects or []:
            try:
                instance_to_track[int(obj["instance_value"])] = int(obj["track_id"])
            except Exception:
                continue

    for value in np.unique(ids):
        value = int(value)
        if value <= 0:
            continue

        region = ids == value
        if not region.any():
            continue

        track_id = instance_to_track.get(value)
        if track_id is None:
            color = track_color(value)
            text = f"ID{value}"
        else:
            info = track_labels.get(track_id, {})
            label = info.get("label", "unknown_product")
            color = label_color(label, track_id)
            text = f"T{track_id:03d} {label}"

        preview[region] = color

        # A white contour makes adjacent same-class instances distinguishable.
        region_u8 = region.astype(np.uint8)
        contours, _ = cv2.findContours(
            region_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            cv2.drawContours(preview, contours, -1, (255, 255, 255), 1)

        if draw_labels:
            box = mask_bbox(region)
            if box is not None:
                x = max(0, int(box["x1"]))
                y = max(14, int(box["y1"]) + 14)
                cv2.putText(
                    preview,
                    text,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

    return preview
