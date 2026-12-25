"""Current-video v6 semantic sanity checks and opt-in legacy static visual calibration."""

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
    V6_STATIC_INVENTORY,
    V6_VISUAL_FEATURE_MEAN,
    V6_VISUAL_FEATURE_SCALE,
    V6_VISUAL_PROTOTYPES,
)
from .geometry import bbox_area
from .tracking import _load_instance_mask, _read_selected_video_frames

def _v6_profile_color_features(frame, obj, instance_mask=None):
    """Runtime appearance descriptor measured on SKU pixels when possible.

    v1.4 accepts the SAM instance mask so shelf/background/gripper colors do not
    contaminate bottle/package appearance.  It falls back to the old bbox-inner
    crop when masks are unavailable.
    """
    h_img, w_img = frame.shape[:2]
    x1 = max(0, int(np.floor(float(obj["x1"]))))
    y1 = max(0, int(np.floor(float(obj["y1"]))))
    x2 = min(w_img, int(np.ceil(float(obj["x2"]))))
    y2 = min(h_img, int(np.ceil(float(obj["y2"]))))
    if x2 <= x1 or y2 <= y1:
        return None

    patch = frame[y1:y2, x1:x2]
    if patch.size == 0:
        return None

    valid = None
    if instance_mask is not None and instance_mask.shape[:2] == frame.shape[:2]:
        valid = instance_mask[y1:y2, x1:x2].astype(np.uint8)
        if int(valid.sum()) >= 24:
            # Remove one boundary pixel where antialias/background mixing is
            # strongest, but keep the original mask if erosion becomes tiny.
            eroded = cv2.erode(valid, np.ones((3, 3), np.uint8), iterations=1)
            if int(eroded.sum()) >= 24:
                valid = eroded
        else:
            valid = None

    if valid is None:
        ph, pw = patch.shape[:2]
        bx = int(round(pw * 0.08))
        by = int(round(ph * 0.06))
        if pw > 2 * bx + 4 and ph > 2 * by + 4:
            patch = patch[by:ph - by, bx:pw - bx]

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    if valid is not None:
        pix = valid.astype(bool)
        hh = hsv[:, :, 0][pix]
        ss = hsv[:, :, 1][pix]
        vv = hsv[:, :, 2][pix]
    else:
        hh = hsv[:, :, 0].reshape(-1)
        ss = hsv[:, :, 1].reshape(-1)
        vv = hsv[:, :, 2].reshape(-1)

    if hh.size == 0:
        return None

    def frac(cond):
        return float(np.mean(cond)) if cond.size else 0.0

    return {
        "white": frac((ss < 55) & (vv > 175)),
        "dark": frac(vv < 75),
        "red": frac(((hh < 10) | (hh > 170)) & (ss > 75) & (vv > 55)),
        "orange": frac((hh >= 5) & (hh < 24) & (ss > 70) & (vv > 70)),
        "yellow": frac((hh >= 15) & (hh < 39) & (ss > 65) & (vv > 80)),
        "green": frac((hh >= 35) & (hh < 90) & (ss > 55) & (vv > 55)),
        "blue": frac((hh >= 90) & (hh < 135) & (ss > 55) & (vv > 55)),
        "pink": frac(
            ((((hh < 12) | (hh > 170)) & (ss >= 25) & (ss <= 180) & (vv > 110)))
            | (((hh >= 160) & (hh <= 179)) & (ss >= 25) & (vv > 110))
        ),
        "peach": frac((hh >= 2) & (hh < 20) & (ss >= 25) & (ss <= 190) & (vv > 100)),
        "purple": frac((hh >= 135) & (hh <= 170) & (ss > 45) & (vv > 55)),
        "sat_mean": float(np.mean(ss) / 255.0),
        "val_mean": float(np.mean(vv) / 255.0),
    }

def collect_v6_profile_sanity_evidence(video, sam_frames, max_frames_per_track=15, masks_dir=None):
    by_track = defaultdict(list)
    for fid, objects in enumerate(sam_frames):
        for obj in objects:
            tid = obj.get("track_id")
            if tid is None:
                continue
            by_track[int(tid)].append((int(fid), obj, float(bbox_area(obj))))

    selected = {}
    needed = set()
    for tid, rows in by_track.items():
        areas = np.asarray([x[2] for x in rows], dtype=np.float32)
        if len(areas) == 0:
            continue
        med = float(np.median(areas))
        valid = [x for x in rows if x[2] >= 0.65 * max(1.0, med) and x[2] <= 1.8 * max(1.0, med)]
        if not valid:
            valid = rows
        n = min(max(1, int(max_frames_per_track)), len(valid))
        if len(valid) <= n:
            picks = valid
        else:
            indices = np.linspace(0, len(valid) - 1, n).round().astype(int)
            picks = [valid[int(i)] for i in indices]
        selected[tid] = picks
        needed.update(fid for fid, _, _ in picks)

    frame_cache = _read_selected_video_frames(video, needed)
    mask_cache = {}
    evidence = {}
    keys = ["white", "dark", "red", "orange", "yellow", "green", "blue", "sat_mean", "val_mean"]

    for tid, rows in selected.items():
        feats = []
        used = []
        for fid, obj, _ in rows:
            frame = frame_cache.get(fid)
            if frame is None:
                continue
            instance_mask = _load_instance_mask(
                masks_dir, fid, obj.get("instance_value", -1), cache=mask_cache
            )
            f = _v6_profile_color_features(frame, obj, instance_mask=instance_mask)
            if f is None:
                continue
            feats.append(f)
            used.append(fid)
        if not feats:
            continue
        evidence[tid] = {
            k: float(np.median([f[k] for f in feats])) for k in keys
        }
        evidence[tid]["frames"] = used
        evidence[tid]["count"] = len(feats)

    return evidence

def apply_v6_profile_semantic_sanity(
    video,
    sam_frames,
    track_labels,
    match_records,
    class_config,
    max_frames_per_track=15,
    masks_dir=None,
):
    """Correct obvious v6 SKU confusions without a video-specific inventory.

    The temporal LocateAnything vote remains the primary semantic source.  This
    pass may choose only from that track's candidate_labels (plus its current
    valid label), so it cannot invent an unsupported class.  Generic packaging
    cues are used only for high-confidence confusions observed between bottles
    or between the two Lay's variants.
    """
    cfg = {x["label"]: x for x in class_config}
    valid_labels = set(cfg)
    evidence = collect_v6_profile_sanity_evidence(
        video, sam_frames, max_frames_per_track=max_frames_per_track, masks_dir=masks_dir
    )
    corrections = []

    for tid, feat in evidence.items():
        info = track_labels.get(tid)
        if not info:
            continue
        candidates = {
            str(x.get("label"))
            for x in info.get("candidate_labels", [])
            if x.get("label") in valid_labels
        }
        if info.get("label") in valid_labels:
            candidates.add(info.get("label"))

        target = None
        reason = None

        # Strong green transparent packaging -> Sprite.
        if "sprite_green" in candidates and feat["green"] >= 0.40:
            target, reason = "sprite_green", "green_bottle"
        # White/blue clear bottle -> Wuyi mineral water.
        elif (
            "wuyishan_mineral_water" in candidates
            and feat["white"] >= 0.24
            and feat["blue"] >= 0.06
            and feat["green"] < 0.28
        ):
            target, reason = "wuyishan_mineral_water", "white_blue_bottle"
        # Dark bottle with red Coke label.  Requiring a Coke temporal candidate
        # keeps this from relabeling arbitrary dark objects.
        elif (
            "coca_cola_classic" in candidates
            and feat["dark"] >= 0.36
            and feat["red"] >= 0.015
            and feat["green"] < 0.28
        ):
            target, reason = "coca_cola_classic", "dark_red_coke_bottle"
        # Yellow Lay's original bag. Prefer classic when both chip flavors were
        # temporally proposed but the crop is bright yellow rather than dark.
        elif (
            "lays_classic" in candidates
            and feat["yellow"] >= 0.38
            and feat["dark"] < 0.34
        ):
            target, reason = "lays_classic", "yellow_lays_bag"
        # BBQ package is substantially darker/red-brown.
        elif (
            "lays_BBQ" in candidates
            and feat["dark"] >= 0.34
            and (feat["orange"] >= 0.20 or feat["red"] >= 0.06)
        ):
            target, reason = "lays_BBQ", "dark_bbq_bag"
        # Arctic is used only if the track has no Lay's semantic alternative;
        # this prevents a yellow chip bag from being pulled into orange soda.
        elif (
            "arctic_ocean_orange_soda" in candidates
            and "lays_classic" not in candidates
            and "lays_BBQ" not in candidates
            and feat["orange"] >= 0.22
            and feat["dark"] < 0.32
        ):
            target, reason = "arctic_ocean_orange_soda", "orange_drink"

        if target is None or target not in cfg:
            continue

        old_label = info.get("label", "unknown_product")
        info["profile_sanity_features"] = {
            k: float(v) for k, v in feat.items() if k not in {"frames"}
        }
        info["profile_sanity_frames"] = [int(x) for x in feat.get("frames", [])]
        info["profile_sanity_label"] = target
        info["profile_sanity_reason"] = reason

        if old_label != target:
            c = cfg[target]
            info["label"] = target
            info["display"] = c["display"]
            info["prompt"] = c["prompt"]
            info["label_source"] = "v6_profile_sanity"
            corrections.append((int(tid), old_label, target, reason))
            match_records.append(
                {
                    "track_id": int(tid),
                    "label": target,
                    "source": "v6_profile_sanity",
                    "previous_label": old_label,
                    "reason": reason,
                }
            )
        track_labels[tid] = info

    return track_labels, match_records, evidence, corrections


# ---------------------------------------------------------------------------
# Config-driven appearance sanity for arbitrary SKU catalogs
# ---------------------------------------------------------------------------

def _appearance_condition_ok(feature_value, op, threshold):
    value = float(feature_value)
    threshold = float(threshold)
    if op == ">=":
        return value >= threshold
    if op == ">":
        return value > threshold
    if op == "<=":
        return value <= threshold
    if op == "<":
        return value < threshold
    if op == "==":
        return value == threshold
    if op == "!=":
        return value != threshold
    raise ValueError(f"Unsupported appearance operator: {op}")


def evaluate_catalog_appearance_rule(rule, feat, candidates):
    """Return True when one normalized YAML appearance rule matches.

    The default safety contract is candidate-gated: a rule cannot invent a SKU
    that LocateAnything never proposed for the track.
    """
    target = str(rule["target"])
    candidates = {str(x) for x in candidates}

    if rule.get("require_candidate", True) and target not in candidates:
        return False
    if any(str(x) not in candidates for x in rule.get("require_candidates", [])):
        return False
    if any(str(x) in candidates for x in rule.get("exclude_candidates", [])):
        return False

    all_conds = rule.get("all", []) or []
    any_conds = rule.get("any", []) or []

    for cond in all_conds:
        if not _appearance_condition_ok(
            feat.get(cond["feature"], 0.0), cond["op"], cond["value"]
        ):
            return False

    if any_conds:
        if not any(
            _appearance_condition_ok(
                feat.get(cond["feature"], 0.0), cond["op"], cond["value"]
            )
            for cond in any_conds
        ):
            return False

    return bool(all_conds or any_conds)


def collect_catalog_appearance_evidence(
    video, sam_frames, max_frames_per_track=15, masks_dir=None
):
    """Generic alias of the validated v6 current-video feature extractor.

    The descriptor itself contains no SKU identity and is therefore reusable by
    external catalogs.  Keeping the exact extractor preserves the validated v6
    behavior while making its rules data-driven.
    """
    return collect_v6_profile_sanity_evidence(
        video=video,
        sam_frames=sam_frames,
        max_frames_per_track=max_frames_per_track,
        masks_dir=masks_dir,
    )


def apply_catalog_appearance_sanity(
    video,
    sam_frames,
    track_labels,
    match_records,
    class_config,
    appearance_config,
    max_frames_per_track=None,
    masks_dir=None,
):
    """Apply ordered YAML appearance rules to arbitrary SKU catalogs.

    This stage only re-ranks labels already supported by temporal Locate
    candidates unless a rule explicitly opts out of ``require_candidate``.
    Geometry, SAM3 masks, stable IDs, and OBB generation are untouched.
    """
    appearance_config = appearance_config or {}
    if not appearance_config.get("enabled", False):
        return track_labels, match_records, {}, []

    rules = list(appearance_config.get("rules", []) or [])
    if not rules:
        return track_labels, match_records, {}, []

    if max_frames_per_track is None:
        max_frames_per_track = int(appearance_config.get("max_frames_per_track", 15))
    max_frames_per_track = max(1, int(max_frames_per_track))

    cfg = {x["label"]: x for x in class_config}
    valid_labels = set(cfg)
    evidence = collect_catalog_appearance_evidence(
        video=video,
        sam_frames=sam_frames,
        max_frames_per_track=max_frames_per_track,
        masks_dir=masks_dir,
    )
    corrections = []
    source = str(appearance_config.get("source", "catalog_appearance_sanity"))
    prefix = str(appearance_config.get("metadata_prefix", "appearance_sanity"))

    for tid, feat in evidence.items():
        info = track_labels.get(tid)
        if not info:
            continue

        candidates = {
            str(x.get("label"))
            for x in info.get("candidate_labels", [])
            if x.get("label") in valid_labels
        }
        if info.get("label") in valid_labels:
            candidates.add(str(info.get("label")))

        chosen_rule = None
        for rule in rules:
            if evaluate_catalog_appearance_rule(rule, feat, candidates):
                chosen_rule = rule
                break
        if chosen_rule is None:
            continue

        target = str(chosen_rule["target"])
        if target not in cfg:
            continue
        reason = str(chosen_rule.get("reason", target))
        old_label = info.get("label", "unknown_product")

        info[f"{prefix}_features"] = {
            k: float(v) for k, v in feat.items() if k not in {"frames"}
        }
        info[f"{prefix}_frames"] = [int(x) for x in feat.get("frames", [])]
        info[f"{prefix}_label"] = target
        info[f"{prefix}_reason"] = reason

        if old_label != target:
            c = cfg[target]
            info["label"] = target
            info["display"] = c["display"]
            info["prompt"] = c["prompt"]
            info["label_source"] = source
            corrections.append((int(tid), old_label, target, reason))
            match_records.append(
                {
                    "track_id": int(tid),
                    "label": target,
                    "source": source,
                    "previous_label": old_label,
                    "reason": reason,
                }
            )
        track_labels[tid] = info

    return track_labels, match_records, evidence, corrections


def select_single_target_track(
    video,
    sam_frames,
    track_labels,
    class_config,
    masks_dir=None,
):
    """Select exactly one visually compatible track for a one-SKU video.

    This stage is deliberately independent of LocateAnything votes.  It solves
    both failure directions seen in single-SKU collection:

    * false positives: a one-class Locate query can force unrelated bottles,
      cans, snack bags or electronics into the only available class;
    * false negatives: when the true can is small/far away, Locate may miss it
      even though SAM3 has already tracked it as a generic ``product``.

    The selector reads ``metadata.single_target_selector`` from the sole class
    in the SKU YAML.  It uses mask-isolated temporal color evidence plus simple
    can geometry, promotes the best eligible SAM track to the SKU label, and
    returns every other stable track for suppression.
    """
    if len(class_config) != 1:
        return track_labels, set(), None, {}

    cfg = class_config[0]
    metadata = cfg.get("metadata") or {}
    selector = metadata.get("single_target_selector") or {}
    if not isinstance(selector, dict) or not bool(selector.get("enabled", False)):
        return track_labels, set(), None, {}

    all_track_ids = sorted(
        {
            int(obj["track_id"])
            for frame in sam_frames
            for obj in frame
            if obj.get("track_id") is not None
        }
    )
    if not all_track_ids:
        return track_labels, set(), None, {}

    evidence = collect_catalog_appearance_evidence(
        video=video,
        sam_frames=sam_frames,
        max_frames_per_track=max(
            1, int(selector.get("max_frames_per_track", 15))
        ),
        masks_dir=masks_dir,
    )

    geom = defaultdict(list)
    for frame in sam_frames:
        for obj in frame:
            tid = obj.get("track_id")
            if tid is None:
                continue
            bw = max(1.0, float(obj["x2"]) - float(obj["x1"]))
            bh = max(1.0, float(obj["y2"]) - float(obj["y1"]))
            geom[int(tid)].append((bw / bh, bw * bh))

    min_green = float(selector.get("min_green_fraction", 0.14))
    min_green_over_orange = float(selector.get("min_green_over_orange", 0.04))
    min_green_over_yellow = float(selector.get("min_green_over_yellow", 0.02))
    min_sat = float(selector.get("min_sat_mean", 0.16))
    min_aspect = float(selector.get("min_aspect_ratio", 0.34))
    max_aspect = float(selector.get("max_aspect_ratio", 0.92))
    expected_aspect = float(selector.get("expected_aspect_ratio", 0.58))
    aspect_tol = max(0.05, float(selector.get("aspect_score_tolerance", 0.45)))
    min_track_frames = max(1, int(selector.get("min_track_frames", 3)))

    total_frames = max(1, len(sam_frames))
    rows = []
    for tid in all_track_ids:
        feat = evidence.get(tid)
        if not feat:
            continue
        grows = geom.get(tid, [])
        if not grows:
            continue
        aspects = np.asarray([x[0] for x in grows], dtype=np.float32)
        areas = np.asarray([x[1] for x in grows], dtype=np.float32)
        aspect = float(np.median(aspects))
        area = float(np.median(areas))
        frame_count = int(len(grows))

        green = float(feat.get("green", 0.0))
        orange = float(feat.get("orange", 0.0))
        yellow = float(feat.get("yellow", 0.0))
        sat = float(feat.get("sat_mean", 0.0))

        eligible = (
            frame_count >= min_track_frames
            and green >= min_green
            and green - orange >= min_green_over_orange
            and green - yellow >= min_green_over_yellow
            and sat >= min_sat
            and min_aspect <= aspect <= max_aspect
        )

        shape_score = max(0.0, 1.0 - abs(aspect - expected_aspect) / aspect_tol)
        persistence = min(1.0, frame_count / float(total_frames))
        current = track_labels.get(tid, {})
        vote_count = float(current.get("vote_count", 0) or 0)
        verify_count = float(current.get("verify_count", 0) or 0)
        locate_bonus = min(1.0, vote_count / 3.0) + 0.5 * min(1.0, verify_count / 2.0)

        # Appearance is primary.  Temporal persistence and Locate support are
        # small tie-breakers, so a true small/far can can still be recovered.
        score = (
            3.20 * green
            - 1.40 * orange
            - 0.60 * yellow
            + 0.45 * sat
            + 0.45 * shape_score
            + 0.25 * persistence
            + 0.12 * locate_bonus
        )
        rows.append(
            {
                "track_id": int(tid),
                "eligible": bool(eligible),
                "score": float(score),
                "green": green,
                "orange": orange,
                "yellow": yellow,
                "sat_mean": sat,
                "aspect": aspect,
                "median_area": area,
                "track_frames": frame_count,
                "persistence": persistence,
                "locate_vote_count": int(vote_count),
                "locate_verify_count": int(verify_count),
            }
        )

    eligible = [x for x in rows if x["eligible"]]
    eligible.sort(
        key=lambda x: (
            x["score"],
            x["green"],
            x["track_frames"],
            x["median_area"],
        ),
        reverse=True,
    )

    if not eligible:
        # Conservative policy: if no track looks like the green can, export no
        # SKU rather than relabeling an unrelated object.
        return track_labels, set(all_track_ids), None, {
            "candidates": rows,
            "reason": "no_eligible_track",
        }

    best = eligible[0]
    keep_tid = int(best["track_id"])
    info = dict(track_labels.get(keep_tid, {}))
    info.update(
        {
            "label": cfg["label"],
            "display": cfg["display"],
            "prompt": cfg["prompt"],
            "label_source": "single_target_visual_selector",
            "single_target_score": float(best["score"]),
            "single_target_green": float(best["green"]),
            "single_target_aspect": float(best["aspect"]),
            "single_target_track_frames": int(best["track_frames"]),
        }
    )
    # Downstream diagnostics expect these fields to exist even when Locate never
    # voted for the selected track.
    info.setdefault("vote_count", 0)
    info.setdefault("vote_weight", 0.0)
    info.setdefault("mean_iou", 0.0)
    info.setdefault("verify_count", 0)
    info.setdefault("semantic_margin", 0.0)
    track_labels[keep_tid] = info

    suppress = set(all_track_ids) - {keep_tid}
    return track_labels, suppress, keep_tid, {
        "candidates": rows,
        "selected": best,
        "reason": "selected_best_visual_track",
    }

def _v6_visual_feature42(frame, obj):
    """Compact appearance descriptor: HSV histograms, color ratios, aspect."""
    h_img, w_img = frame.shape[:2]
    x1 = max(0, int(np.floor(float(obj["x1"]))))
    y1 = max(0, int(np.floor(float(obj["y1"]))))
    x2 = min(w_img, int(np.ceil(float(obj["x2"]))))
    y2 = min(h_img, int(np.ceil(float(obj["y2"]))))
    if x2 <= x1 or y2 <= y1:
        return None

    patch = frame[y1:y2, x1:x2]
    if patch.size == 0:
        return None

    ph, pw = patch.shape[:2]
    bx = max(0, int(pw * 0.04))
    by = max(0, int(ph * 0.04))
    if pw > 2 * bx + 2 and ph > 2 * by + 2:
        patch = patch[by:ph - by, bx:pw - bx]

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    feat = []
    for channel, bins, hist_range in (
        (0, 18, [0, 180]),
        (1, 8, [0, 256]),
        (2, 8, [0, 256]),
    ):
        hist = cv2.calcHist(
            [hsv], [channel], None, [bins], hist_range
        ).reshape(-1).astype(np.float32)
        hist /= float(hist.sum() + 1e-6)
        feat.extend(hist.tolist())

    hh = hsv[:, :, 0]
    ss = hsv[:, :, 1]
    vv = hsv[:, :, 2]

    def frac(mask):
        return float(np.mean(mask))

    feat.extend(
        [
            frac((ss < 50) & (vv > 180)),
            frac(vv < 70),
            frac(((hh < 10) | (hh > 170)) & (ss > 80) & (vv > 60)),
            frac((hh >= 10) & (hh < 35) & (ss > 70) & (vv > 80)),
            frac((hh >= 35) & (hh < 90) & (ss > 60) & (vv > 60)),
            frac((hh >= 90) & (hh < 135) & (ss > 60) & (vv > 60)),
            frac((hh >= 135) & (hh < 170) & (ss > 60) & (vv > 60)),
        ]
    )

    short_side = max(1.0, float(min(ph, pw)))
    long_side = max(1.0, float(max(ph, pw)))
    feat.append(float(np.log(long_side / short_side)))
    return np.asarray(feat, dtype=np.float32)

def _v6_class_distances(feature):
    feature = np.asarray(feature, dtype=np.float32)
    z = (feature - V6_VISUAL_FEATURE_MEAN) / np.maximum(
        V6_VISUAL_FEATURE_SCALE, 1e-6
    )
    distances = {}
    for label, proto in V6_VISUAL_PROTOTYPES:
        dist = float(np.linalg.norm(z - proto))
        old = distances.get(label)
        if old is None or dist < old:
            distances[label] = dist
    return distances

def collect_v6_visual_evidence(
    video,
    sam_frames,
    max_frames_per_track=15,
):
    """Aggregate one appearance descriptor per stable track over the video."""
    appearances = defaultdict(list)
    for fid, objects in enumerate(sam_frames):
        for obj in objects:
            tid = obj.get("track_id")
            if tid is None:
                continue
            area = bbox_area(obj)
            score = obj.get("score")
            try:
                score = 0.5 if score is None else float(score)
            except Exception:
                score = 0.5
            quality = float(area) * (0.60 + 0.40 * max(0.0, min(1.0, score)))
            appearances[int(tid)].append((quality, fid, obj))

    selected = {}
    needed = set()
    for tid, items in appearances.items():
        items = sorted(items, key=lambda x: x[0], reverse=True)
        n = min(max(1, int(max_frames_per_track)), len(items))
        picks = items[:n]
        selected[tid] = picks
        needed.update(int(fid) for _, fid, _ in picks)

    frame_cache = _read_selected_video_frames(video, needed)
    total_frames = max(1, len(sam_frames))
    evidence = {}

    for tid, picks in selected.items():
        features = []
        per_frame_labels = []
        used_fids = []

        for _, fid, obj in picks:
            frame = frame_cache.get(int(fid))
            if frame is None:
                continue
            feat = _v6_visual_feature42(frame, obj)
            if feat is None:
                continue
            features.append(feat)
            dists = _v6_class_distances(feat)
            if dists:
                per_frame_labels.append(min(dists, key=dists.get))
            used_fids.append(int(fid))

        if not features:
            continue

        mean_feature = np.mean(np.stack(features, axis=0), axis=0)
        class_distances = _v6_class_distances(mean_feature)
        ranked = sorted(class_distances.items(), key=lambda kv: kv[1])
        best_label, best_distance = ranked[0]
        second_distance = ranked[1][1] if len(ranked) > 1 else best_distance

        counts = defaultdict(int)
        for label in per_frame_labels:
            counts[label] += 1
        majority_label = max(counts, key=counts.get) if counts else best_label
        majority_count = counts.get(majority_label, 0)
        consensus = float(majority_count / max(1, len(per_frame_labels)))

        evidence[int(tid)] = {
            "feature": mean_feature,
            "class_distances": class_distances,
            "visual_label": best_label,
            "visual_distance": float(best_distance),
            "visual_margin": float(second_distance - best_distance),
            "visual_majority_label": majority_label,
            "visual_consensus": consensus,
            "visual_frames": len(features),
            "frame_ids": used_fids,
            "persistence": float(len(appearances[tid]) / total_frames),
        }

    return evidence

def _solve_exact_inventory_dp(track_ids, costs, inventory):
    classes = list(inventory.keys())
    target = tuple(int(inventory[c]) for c in classes)
    zero = tuple(0 for _ in classes)

    dp = {zero: 0.0}
    parents = []

    for tid in track_ids:
        new_dp = {}
        parent = {}

        for state, base_cost in dp.items():
            old = new_dp.get(state)
            if old is None or base_cost < old:
                new_dp[state] = base_cost
                parent[state] = (state, None)

            for ci, label in enumerate(classes):
                if state[ci] >= target[ci]:
                    continue
                nxt = list(state)
                nxt[ci] += 1
                nxt = tuple(nxt)
                value = base_cost + float(costs[tid][label])
                old = new_dp.get(nxt)
                if old is None or value < old:
                    new_dp[nxt] = value
                    parent[nxt] = (state, label)

        dp = new_dp
        parents.append(parent)

    if target not in dp:
        return None, None

    assignment = {}
    state = target
    for index in range(len(track_ids) - 1, -1, -1):
        prev_state, label = parents[index][state]
        assignment[int(track_ids[index])] = label
        state = prev_state

    return assignment, float(dp[target])

def apply_v6_visual_global_assignment(
    video,
    sam_frames,
    track_labels,
    match_records,
    class_config,
    use_inventory=True,
    max_frames_per_track=15,
    unknown_track_penalty=4.0,
    inventory_override=None,
):
    """Freeze one label per physical track using whole-video appearance.

    In inventory mode the trusted development frame is represented only by
    built-in appearance prototypes and class counts.  No annotation file is
    loaded at runtime.  The exact global assignment prevents a single easy class
    such as Sprite from absorbing many different bottle tracks.
    """
    evidence = collect_v6_visual_evidence(
        video=video,
        sam_frames=sam_frames,
        max_frames_per_track=max_frames_per_track,
    )
    if not evidence:
        return track_labels, match_records, {}, []

    cfg = {x["label"]: x for x in class_config}
    valid_labels = set(cfg)
    track_ids = sorted(evidence)
    suppressed = []

    if use_inventory:
        inventory_source = (
            V6_STATIC_INVENTORY
            if inventory_override is None
            else inventory_override
        )
        inventory = {
            label: int(count)
            for label, count in inventory_source.items()
            if label in valid_labels and int(count) > 0
        }
        needed = sum(inventory.values())
        if len(track_ids) < needed:
            print(
                f"[V6-VISUAL] inventory skipped: tracks={len(track_ids)} "
                f"< required={needed}"
            )
            use_inventory = False
        else:
            costs = {}
            for tid in track_ids:
                info = track_labels.get(tid, {})
                temporal_label = info.get("label", "unknown_product")
                has_semantic_signal = (
                    temporal_label in valid_labels
                    and int(info.get("vote_count", 0) or 0) > 0
                )
                target_penalty = 0.0 if has_semantic_signal else float(unknown_track_penalty)
                persistence_penalty = 1.0 * (
                    1.0 - float(evidence[tid].get("persistence", 0.0))
                )
                costs[tid] = {}
                for label in inventory:
                    costs[tid][label] = (
                        float(evidence[tid]["class_distances"][label])
                        + target_penalty
                        + persistence_penalty
                    )

            assignment, total_cost = _solve_exact_inventory_dp(
                track_ids, costs, inventory
            )
            if assignment is None:
                use_inventory = False
            else:
                for tid in track_ids:
                    label = assignment.get(tid)
                    if label is None:
                        suppressed.append(int(tid))
                        continue
                    c = cfg[label]
                    info = track_labels.setdefault(tid, {})
                    info["label"] = label
                    info["display"] = c["display"]
                    info["prompt"] = c["prompt"]
                    info["label_source"] = "v6_visual_inventory"
                    info["visual_distance"] = float(
                        evidence[tid]["class_distances"][label]
                    )
                    info["visual_margin"] = float(evidence[tid]["visual_margin"])
                    info["visual_consensus"] = float(evidence[tid]["visual_consensus"])
                    info["visual_frames"] = int(evidence[tid]["visual_frames"])
                    track_labels[tid] = info
                    match_records.append(
                        {
                            "track_id": int(tid),
                            "label": label,
                            "source": "v6_visual_inventory",
                            "visual_distance": info["visual_distance"],
                            "visual_margin": info["visual_margin"],
                            "visual_consensus": info["visual_consensus"],
                        }
                    )

                print(
                    f"[V6-VISUAL] global inventory assigned={needed} "
                    f"suppressed={len(suppressed)} cost={total_cost:.3f}"
                )

    if not use_inventory:
        for tid, ev in evidence.items():
            best_label = ev["visual_label"]
            if best_label not in cfg:
                continue
            current = track_labels.get(tid, {})
            # Whole-video appearance is stable enough to override when either
            # the class margin or per-frame consensus is strong.
            strong = (
                float(ev["visual_margin"]) >= 0.80
                or float(ev["visual_consensus"]) >= 0.70
            )
            if not strong and current.get("label") != "unknown_product":
                continue
            c = cfg[best_label]
            current["label"] = best_label
            current["display"] = c["display"]
            current["prompt"] = c["prompt"]
            current["label_source"] = "v6_visual_temporal"
            current["visual_distance"] = float(ev["visual_distance"])
            current["visual_margin"] = float(ev["visual_margin"])
            current["visual_consensus"] = float(ev["visual_consensus"])
            current["visual_frames"] = int(ev["visual_frames"])
            track_labels[tid] = current

    return track_labels, match_records, evidence, suppressed
