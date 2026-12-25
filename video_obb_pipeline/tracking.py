"""Stable-track stitching, Locate/SAM association, temporal voting, crop recheck, and fragment merges."""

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
    area_ratio,
    bbox_area,
    bbox_center,
    bbox_iou,
    center_distance_ratio,
    expand_bbox,
)
from .locate import _box1000_to_xyxy, _map_raw_label_to_cfg

def stitch_sam_tracks(
    sam_frames,
    width,
    height,
    stitch_iou,
    stitch_center_ratio,
    stitch_area_ratio,
    stitch_max_gap,
):
    """
    Convert SAM raw_obj_id into our own stable_track_id.

    If SAM creates a new raw ID after a small viewpoint change, try to merge it
    into an existing stable track using:
        bbox IoU OR
        (center distance + area similarity)
    """
    raw_to_stable = {}
    stable_state = {}
    next_stable_id = 0

    for fid, objects in enumerate(sam_frames):
        used_stable_ids = set()

        # First honor already-known raw IDs.
        for obj in objects:
            raw_id = obj.get("raw_uid", obj["raw_obj_id"])

            if raw_id in raw_to_stable:
                sid = raw_to_stable[raw_id]
                obj["track_id"] = sid
                used_stable_ids.add(sid)

        # Then try to stitch unknown raw IDs.
        for obj in objects:
            if "track_id" in obj:
                continue

            raw_id = obj.get("raw_uid", obj["raw_obj_id"])

            best_sid = None
            best_score = None

            for sid, state in stable_state.items():
                if sid in used_stable_ids:
                    continue

                if fid - state["last_frame"] > stitch_max_gap + 1:
                    continue

                prev = state["last_box"]

                iou = bbox_iou(prev, obj)
                cdist = center_distance_ratio(
                    prev,
                    obj,
                    width,
                    height,
                )
                aratio = area_ratio(prev, obj)

                valid = (
                    iou >= stitch_iou
                    or (
                        cdist <= stitch_center_ratio
                        and aratio >= stitch_area_ratio
                    )
                )

                if not valid:
                    continue

                score = (
                    2.0 * iou
                    + max(
                        0.0,
                        1.0 - cdist / max(stitch_center_ratio, 1e-6),
                    )
                    + aratio
                )

                if best_score is None or score > best_score:
                    best_score = score
                    best_sid = sid

            if best_sid is None:
                best_sid = next_stable_id
                next_stable_id += 1

            raw_to_stable[raw_id] = best_sid
            obj["track_id"] = best_sid
            used_stable_ids.add(best_sid)

        # Update states from current frame.
        for obj in objects:
            sid = obj["track_id"]

            stable_state[sid] = {
                "last_frame": fid,
                "last_box": {
                    "x1": obj["x1"],
                    "y1": obj["y1"],
                    "x2": obj["x2"],
                    "y2": obj["y2"],
                },
            }

    return raw_to_stable

def match_one_frame(dets, sam_objs, min_iou):
    """Collect the best detection of each class for every SAM track.

    The old global greedy matcher allowed only one class candidate per SAM
    object per frame.  When the wrong forced-grounding class had slightly higher
    IoU, the correct class evidence was discarded permanently.  Keeping one
    candidate *per label* lets temporal voting compare semantic hypotheses.
    """
    out = []

    for si, sam in enumerate(sam_objs):
        best_by_label = {}

        for di, det in enumerate(dets):
            iou = bbox_iou(det, sam)

            # Fragment-aware association: SAM3 can split one package into a
            # narrow sub-track. In that case IoU against the full Locate box is
            # small even though the SAM fragment lies inside the correct
            # product. Only verified multi-category detections may use this
            # containment fallback, preventing forced single-class queries from
            # spreading a wrong label.
            ix1 = max(float(det["x1"]), float(sam["x1"]))
            iy1 = max(float(det["y1"]), float(sam["y1"]))
            ix2 = min(float(det["x2"]), float(sam["x2"]))
            iy2 = min(float(det["y2"]), float(sam["y2"]))
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            sam_area = max(
                1.0,
                float(sam["x2"] - sam["x1"])
                * float(sam["y2"] - sam["y1"]),
            )
            sam_coverage = float(inter / sam_area)
            scx, scy = bbox_center(sam)
            sam_center_in_det = (
                det["x1"] <= scx <= det["x2"]
                and det["y1"] <= scy <= det["y2"]
            )
            containment_match = (
                bool(det.get("verified", False))
                and sam_center_in_det
                and sam_coverage >= 0.65
            )

            if iou < min_iou and not containment_match:
                continue

            # Reject loose cross-object matches on crowded shelves.
            dcx, dcy = bbox_center(det)
            center_inside = (
                sam["x1"] <= dcx <= sam["x2"]
                and sam["y1"] <= dcy <= sam["y2"]
            )
            aratio = area_ratio(det, sam)
            if (
                not containment_match
                and not center_inside
                and iou < max(0.45, min_iou + 0.10)
            ):
                continue
            if not containment_match and aratio < 0.30 and iou < 0.50:
                continue

            cdist = center_distance_ratio(det, sam, 1, 1)
            # center_distance_ratio with width=height=1 is not useful in pixels;
            # use a normalized distance relative to the SAM box diagonal here.
            sx, sy = bbox_center(sam)
            diag = max(1.0, float(np.hypot(sam["x2"] - sam["x1"], sam["y2"] - sam["y1"])))
            center_norm = float(np.hypot(dcx - sx, dcy - sy) / diag)

            geom = (
                float(iou)
                + 0.20 * float(sam_coverage)
                + 0.10 * float(aratio)
                + 0.10 * max(0.0, 1.0 - center_norm)
            )

            label = det.get("label", "")
            old = best_by_label.get(label)
            if old is None or geom > old[0]:
                best_by_label[label] = (geom, di, iou, sam_coverage)

        for geom, di, iou, sam_coverage in best_by_label.values():
            out.append((di, si, iou, geom, sam_coverage))

    return out

def assign_track_labels(
    locate_frames,
    sam_frames,
    class_config,
    label_iou,
):
    cfg = {x["label"]: x for x in class_config}

    votes = defaultdict(
        lambda: defaultdict(
            lambda: {
                "weight": 0.0,
                "count": 0,
                "ious": [],
                "geom_scores": [],
                "verify_count": 0,
                "verify_ious": [],
                "locate_scores": [],
                "sam_coverages": [],
            }
        )
    )

    matches_json = []

    for fid, dets in sorted(locate_frames.items()):
        if fid >= len(sam_frames):
            continue

        sam_objs = sam_frames[fid]

        for di, si, iou, geom, sam_coverage in match_one_frame(
            dets,
            sam_objs,
            label_iou,
        ):
            det = dets[di]
            sam = sam_objs[si]

            track_id = sam["track_id"]
            label = det["label"]
            stats = votes[track_id][label]

            verified = bool(det.get("verified", False))
            verify_iou = float(det.get("verify_iou", 0.0) or 0.0)
            locate_score = det.get("locate_score")
            try:
                locate_score = None if locate_score is None else float(locate_score)
            except Exception:
                locate_score = None

            # Geometry remains the base signal.  Multi-category confirmation is
            # deliberately a strong bonus because it is not a forced one-class
            # query.  Priority is kept only as a tiny final tie-breaker.
            frame_weight = (
                float(iou)
                + 0.20 * max(0.0, float(geom) - float(iou))
                + 0.20 * float(sam_coverage)
            )
            if verified:
                frame_weight += 0.35 + 0.45 * verify_iou
            if locate_score is not None:
                frame_weight += 0.05 * max(0.0, min(1.0, locate_score))
            frame_weight += det.get("priority", 0) / 20000.0

            stats["weight"] += frame_weight
            stats["count"] += 1
            stats["ious"].append(float(iou))
            stats["geom_scores"].append(float(geom))
            stats["sam_coverages"].append(float(sam_coverage))
            if verified:
                stats["verify_count"] += 1
                stats["verify_ious"].append(verify_iou)
            if locate_score is not None:
                stats["locate_scores"].append(locate_score)

            matches_json.append(
                {
                    "frame_id": fid,
                    "track_id": track_id,
                    "raw_sam_id": sam["raw_obj_id"],
                    "label": label,
                    "iou": float(iou),
                    "geometry_score": float(geom),
                    "sam_coverage": float(sam_coverage),
                    "verified": verified,
                    "verify_iou": verify_iou,
                    "locate_score": locate_score,
                }
            )

    all_ids = sorted(
        {
            x["track_id"]
            for frame in sam_frames
            for x in frame
        }
    )

    track_labels = {}

    for track_id in all_ids:
        if not votes[track_id]:
            track_labels[track_id] = {
                "label": "unknown_product",
                "display": "unknown",
                "prompt": "",
                "vote_count": 0,
                "vote_weight": 0.0,
                "mean_iou": 0.0,
                "verify_count": 0,
                "semantic_margin": 0.0,
            }
            continue

        ranked = []

        for label, stats in votes[track_id].items():
            c = cfg[label]
            mean_iou = sum(stats["ious"]) / len(stats["ious"])
            mean_verify_iou = (
                sum(stats["verify_ious"]) / len(stats["verify_ious"])
                if stats["verify_ious"] else 0.0
            )
            mean_locate_score = (
                sum(stats["locate_scores"]) / len(stats["locate_scores"])
                if stats["locate_scores"] else None
            )
            mean_sam_coverage = (
                sum(stats["sam_coverages"]) / len(stats["sam_coverages"])
                if stats["sam_coverages"] else 0.0
            )

            # Verification count is the first discriminator.  This specifically
            # attacks the failure mode where many single-class prompts all lock
            # onto the same physical item.
            rank_key = (
                stats["verify_count"],
                sum(stats["verify_ious"]),
                mean_sam_coverage,
                stats["weight"],
                stats["count"],
                mean_iou,
                c.get("priority", 0),
            )

            info = {
                "label": label,
                "display": c["display"],
                "prompt": c["prompt"],
                "vote_count": stats["count"],
                "vote_weight": stats["weight"],
                "mean_iou": mean_iou,
                "verify_count": stats["verify_count"],
                "mean_verify_iou": mean_verify_iou,
                "mean_locate_score": mean_locate_score,
                "mean_sam_coverage": mean_sam_coverage,
            }
            ranked.append((rank_key, info))

        ranked.sort(key=lambda x: x[0], reverse=True)
        best_key, best_info = ranked[0]
        second_weight = ranked[1][1]["vote_weight"] if len(ranked) > 1 else 0.0
        best_info["semantic_margin"] = float(best_info["vote_weight"] - second_weight)
        best_info["candidate_labels"] = [
            {
                "label": item[1]["label"],
                "vote_count": item[1]["vote_count"],
                "vote_weight": item[1]["vote_weight"],
                "mean_iou": item[1]["mean_iou"],
                "verify_count": item[1]["verify_count"],
                "mean_verify_iou": item[1]["mean_verify_iou"],
                "mean_sam_coverage": item[1]["mean_sam_coverage"],
            }
            for item in ranked[:3]
        ]

        track_labels[track_id] = best_info

    return track_labels, matches_json

def _target_coverage(det, target):
    ix1 = max(float(det["x1"]), float(target["x1"]))
    iy1 = max(float(det["y1"]), float(target["y1"]))
    ix2 = min(float(det["x2"]), float(target["x2"]))
    iy2 = min(float(det["y2"]), float(target["y2"]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    target_area = max(1.0, bbox_area(target))
    return float(inter / target_area)

def _read_selected_video_frames(video, frame_ids):
    wanted = set(int(x) for x in frame_ids)
    out = {}
    if not wanted:
        return out

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for semantic recheck: {video}")
    try:
        fid = 0
        while wanted:
            ok, frame = cap.read()
            if not ok:
                break
            if fid in wanted:
                out[fid] = frame
                wanted.remove(fid)
            fid += 1
    finally:
        cap.release()
    return out

def _load_instance_mask(mask_dir, fid, instance_value, cache=None):
    """Load one SAM instance mask from the uint16 per-frame ID image."""
    if not mask_dir:
        return None
    cache = cache if cache is not None else {}
    fid = int(fid)
    ids = cache.get(fid)
    if ids is None:
        path = os.path.join(mask_dir, f"{fid:06d}.png")
        ids = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        cache[fid] = ids
    if ids is None:
        return None
    return ids == int(instance_value)


def _select_diverse_track_appearances(items, n):
    """Select clear observations while avoiding several near-identical frames."""
    if not items:
        return []
    n = max(1, min(int(n), len(items)))
    rows = sorted(items, key=lambda x: x[1])  # time order
    if len(rows) <= n:
        return rows

    fids = np.asarray([x[1] for x in rows], dtype=np.float32)
    qualities = np.asarray([x[0] for x in rows], dtype=np.float32)
    qmin = float(qualities.min())
    qspan = max(1e-6, float(qualities.max() - qmin))
    qnorm = (qualities - qmin) / qspan
    tspan = max(1.0, float(fids.max() - fids.min()))

    chosen = []
    used = set()
    for target in np.linspace(float(fids.min()), float(fids.max()), n):
        best = None
        for i, row in enumerate(rows):
            if i in used:
                continue
            time_cost = abs(float(fids[i]) - target) / tspan
            # Quality matters, but temporal diversity is the stronger term.
            score = time_cost - 0.18 * float(qnorm[i])
            if best is None or score < best[0]:
                best = (score, i, row)
        if best is not None:
            used.add(best[1])
            chosen.append(best[2])
    return sorted(chosen, key=lambda x: x[1])


def _isolate_track_crop(crop, mask_crop):
    """Neutralize non-SKU pixels while keeping a soft object boundary."""
    if mask_crop is None or not np.any(mask_crop):
        return crop
    mask_u8 = (mask_crop.astype(np.uint8) * 255)
    # A tiny dilation/blur keeps anti-aliased object edges and printed text near
    # the silhouette while removing hands, grippers, shelf edges and neighbors.
    mask_u8 = cv2.dilate(mask_u8, np.ones((3, 3), np.uint8), iterations=1)
    alpha = cv2.GaussianBlur(mask_u8, (0, 0), 1.2).astype(np.float32) / 255.0
    alpha = alpha[:, :, None]
    neutral = np.full_like(crop, 127)
    return np.clip(crop.astype(np.float32) * alpha + neutral.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)


def _mask_bbox(mask_crop):
    if mask_crop is None or not np.any(mask_crop):
        return None
    ys, xs = np.nonzero(mask_crop)
    return {
        "x1": float(xs.min()),
        "y1": float(ys.min()),
        "x2": float(xs.max() + 1),
        "y2": float(ys.max() + 1),
    }


def _prompt_orders(prompts, ensemble_size):
    prompts = list(prompts)
    if not prompts:
        return []
    ensemble_size = max(1, int(ensemble_size))
    orders = [prompts]
    if ensemble_size >= 2 and len(prompts) > 1:
        orders.append(list(reversed(prompts)))
    shift = 1
    while len(orders) < ensemble_size and len(prompts) > 1:
        shift = shift % len(prompts)
        orders.append(prompts[shift:] + prompts[:shift])
        shift += 1
    return orders[:ensemble_size]


def reclassify_tracks_with_locate_crops(
    video,
    worker,
    sam_frames,
    track_labels,
    class_config,
    max_frames=4,
    crop_padding=0.18,
    min_match=0.45,
    min_consensus=0.60,
    masks_dir=None,
    prompt_ensemble=2,
):
    """General closed-set semantic recheck using mask-isolated multi-frame crops.

    This v1.4 path deliberately avoids scene coordinates, fixed inventory and
    remembered visual prototypes.  It attacks three generic sources of SKU
    mistakes instead:

    * SAM instance masks remove neighboring products, shelves, hands and grippers;
    * temporally diverse frames prevent one bad view from deciding a whole track;
    * two deterministic class-prompt orders reduce multi-class prompt-order bias.

    The full configured SKU catalog remains the candidate set, so a correct
    class can recover even when it was missing from the initial top candidates.
    """
    cfg_by_label = {x["label"]: x for x in class_config}
    prompts = [x["prompt"] for x in class_config]
    orders = _prompt_orders(prompts, prompt_ensemble)

    appearances = defaultdict(list)
    for fid, objects in enumerate(sam_frames):
        for obj in objects:
            tid = obj.get("track_id")
            if tid is None:
                continue
            area = bbox_area(obj)
            score = obj.get("score")
            score = 0.5 if score is None else max(0.0, min(1.0, float(score)))
            quality = area * (0.55 + 0.45 * score)
            appearances[int(tid)].append((quality, fid, obj))

    selected = {}
    needed_fids = set()
    for tid, items in appearances.items():
        current = track_labels.get(tid, {})
        uncertain = (
            current.get("label") == "unknown_product"
            or int(current.get("verify_count", 0) or 0) < 2
            or float(current.get("semantic_margin", 0.0) or 0.0) < 2.0
        )
        n = int(max_frames if uncertain else max(2, min(3, max_frames)))
        picks = _select_diverse_track_appearances(items, max(1, n))
        selected[tid] = picks
        needed_fids.update(fid for _, fid, _ in picks)

    frame_cache = _read_selected_video_frames(video, needed_fids)
    mask_cache = {}
    records = []

    for tid in sorted(selected):
        votes = defaultdict(
            lambda: {
                "weight": 0.0,
                "count": 0,
                "scores": [],
                "frames": set(),
                "agreement_frames": set(),
            }
        )
        frames_with_evidence = set()

        for _, fid, obj in selected[tid]:
            frame = frame_cache.get(fid)
            if frame is None:
                continue
            h, w = frame.shape[:2]
            crop_box = expand_bbox(obj, w, h, crop_padding)
            x1, y1, x2, y2 = crop_box["x1"], crop_box["y1"], crop_box["x2"], crop_box["y2"]
            if x2 <= x1 or y2 <= y1:
                continue

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            ch, cw = crop.shape[:2]

            full_mask = _load_instance_mask(
                masks_dir,
                fid,
                obj.get("instance_value", -1),
                cache=mask_cache,
            )
            mask_crop = None
            if full_mask is not None and full_mask.shape[:2] == frame.shape[:2]:
                mask_crop = full_mask[y1:y2, x1:x2]
                if int(np.count_nonzero(mask_crop)) < 16:
                    mask_crop = None

            semantic_crop = _isolate_track_crop(crop, mask_crop)
            target = _mask_bbox(mask_crop)
            if target is None:
                target = {
                    "x1": float(obj["x1"] - x1),
                    "y1": float(obj["y1"] - y1),
                    "x2": float(obj["x2"] - x1),
                    "y2": float(obj["y2"] - y1),
                }

            image = Image.fromarray(cv2.cvtColor(semantic_crop, cv2.COLOR_BGR2RGB))
            frame_observations = []

            for order_idx, prompt_order in enumerate(orders):
                result = worker.detect_batch(
                    [(image, prompt_order)],
                    verbose=False,
                    generation_mode="hybrid",
                )[0]

                best = None
                for item in result.get("detections", []):
                    cfg = _map_raw_label_to_cfg(item.get("label"), class_config)
                    if cfg is None:
                        continue
                    det = _box1000_to_xyxy(item.get("box_1000"), cw, ch)
                    if det is None:
                        continue

                    iou = bbox_iou(det, target)
                    coverage = _target_coverage(det, target)
                    dcx, dcy = bbox_center(det)
                    center_inside = (
                        float(target["x1"]) <= dcx <= float(target["x2"])
                        and float(target["y1"]) <= dcy <= float(target["y2"])
                    )
                    locate_score = item.get("score")
                    try:
                        locate_score = 0.0 if locate_score is None else float(locate_score)
                    except Exception:
                        locate_score = 0.0

                    match = (
                        0.58 * coverage
                        + 0.32 * iou
                        + 0.05 * max(0.0, min(1.0, locate_score))
                        + (0.05 if center_inside else 0.0)
                    )
                    if best is None or match > best[0]:
                        best = (match, cfg, iou, coverage, locate_score)

                if best is None or best[0] < min_match:
                    continue

                match, cfg, iou, coverage, locate_score = best
                frame_observations.append((cfg["label"], float(match), order_idx))
                records.append(
                    {
                        "frame_id": int(fid),
                        "track_id": int(tid),
                        "label": cfg["label"],
                        "source": "mask_track_crop_recheck",
                        "crop_match": float(match),
                        "iou": float(iou),
                        "target_coverage": float(coverage),
                        "locate_score": float(locate_score),
                        "mask_isolated": bool(mask_crop is not None),
                        "prompt_order": int(order_idx),
                    }
                )

            if not frame_observations:
                continue

            frames_with_evidence.add(int(fid))
            labels_this_frame = [x[0] for x in frame_observations]
            counts = defaultdict(int)
            for label in labels_this_frame:
                counts[label] += 1
            frame_winner = max(counts, key=counts.get)
            frame_agrees = counts[frame_winner] >= 2

            for label, match, _order_idx in frame_observations:
                stats = votes[label]
                bonus = 0.22 if frame_agrees and label == frame_winner else 0.0
                stats["weight"] += float(match + bonus)
                stats["count"] += 1
                stats["scores"].append(float(match))
                stats["frames"].add(int(fid))
                if frame_agrees and label == frame_winner:
                    stats["agreement_frames"].add(int(fid))

        if not votes:
            continue

        ranked = sorted(
            votes.items(),
            key=lambda kv: (
                len(kv[1]["frames"]),
                len(kv[1]["agreement_frames"]),
                kv[1]["weight"],
                kv[1]["count"],
            ),
            reverse=True,
        )
        best_label, best_stats = ranked[0]
        best_frame_count = len(best_stats["frames"])
        agreement_count = len(best_stats["agreement_frames"])
        frame_consensus = best_frame_count / max(1, len(frames_with_evidence))
        mean_score = float(np.mean(best_stats["scores"])) if best_stats["scores"] else 0.0
        second_weight = ranked[1][1]["weight"] if len(ranked) > 1 else 0.0
        crop_margin = float(best_stats["weight"] - second_weight)

        current = track_labels.get(tid, {})
        current_label = current.get("label", "unknown_product")
        current_uncertain = (
            current_label == "unknown_product"
            or int(current.get("verify_count", 0) or 0) < 2
            or float(current.get("semantic_margin", 0.0) or 0.0) < 2.0
        )

        accept = False
        if best_label == current_label:
            accept = True
        elif current_label == "unknown_product":
            accept = (
                (best_frame_count >= 2 and frame_consensus >= min_consensus and mean_score >= 0.48)
                or (best_frame_count >= 1 and agreement_count >= 1 and mean_score >= 0.62)
            )
        elif current_uncertain:
            accept = (
                best_frame_count >= 2
                and frame_consensus >= min_consensus
                and mean_score >= 0.48
            ) or (
                best_frame_count >= 1
                and agreement_count >= 1
                and mean_score >= 0.66
                and crop_margin >= 0.25
            )
        else:
            accept = (
                best_frame_count >= 2
                and frame_consensus >= 0.70
                and mean_score >= 0.55
                and agreement_count >= 1
                and crop_margin >= 0.30
            )

        current["crop_recheck_label"] = best_label
        current["crop_recheck_count"] = int(best_stats["count"])
        current["crop_recheck_frames"] = int(best_frame_count)
        current["crop_recheck_consensus"] = float(frame_consensus)
        current["crop_recheck_score"] = float(mean_score)
        current["crop_recheck_margin"] = float(crop_margin)
        current["crop_recheck_prompt_agreement_frames"] = int(agreement_count)
        current["crop_recheck_mask_isolation"] = bool(masks_dir)

        if accept and best_label in cfg_by_label:
            cfg = cfg_by_label[best_label]
            current["label"] = best_label
            current["display"] = cfg["display"]
            current["prompt"] = cfg["prompt"]
            current["label_source"] = (
                "mask_track_crop_recheck"
                if best_label != current_label
                else current.get("label_source", "temporal_voting")
            )
            track_labels[tid] = current

    return track_labels, records

def _bbox_tuple(obj):
    return (
        float(obj["x1"]),
        float(obj["y1"]),
        float(obj["x2"]),
        float(obj["y2"]),
    )

def _predict_box_with_motion(box, dx, dy, sx, sy):
    x1, y1, x2, y2 = box
    cx = 0.5 * (x1 + x2) + float(dx)
    cy = 0.5 * (y1 + y2) + float(dy)
    w = max(1.0, (x2 - x1) * float(sx))
    h = max(1.0, (y2 - y1) * float(sy))
    return {
        "x1": cx - 0.5 * w,
        "y1": cy - 0.5 * h,
        "x2": cx + 0.5 * w,
        "y2": cy + 0.5 * h,
    }

def merge_static_track_fragments(
    sam_frames,
    raw_to_stable,
    min_motion_tracks=5,
    min_pred_iou=0.25,
    max_center_ratio=0.35,
    min_area_ratio=0.60,
):
    """Merge stable-ID fragments using scene-wide inter-frame motion.

    For a static shelf scene, most products move coherently in image space when
    the camera moves.  If one stable ID ends at frame f and another starts at
    f+1, the median motion of all tracks that survive the boundary predicts
    where the ending box should appear.  This closes ID splits without any
    external annotation and keeps one semantic label fixed across the video.
    """
    if len(sam_frames) < 2:
        return []

    merges = []

    def frame_map(fid):
        out = {}
        for obj in sam_frames[fid]:
            tid = int(obj.get("track_id", -1))
            if tid >= 0:
                out[tid] = obj
        return out

    def spans():
        first = {}
        last = {}
        for fid, objs in enumerate(sam_frames):
            for obj in objs:
                tid = int(obj.get("track_id", -1))
                if tid < 0:
                    continue
                first[tid] = min(first.get(tid, fid), fid)
                last[tid] = max(last.get(tid, fid), fid)
        return first, last

    for fid in range(len(sam_frames) - 1):
        left = frame_map(fid)
        right = frame_map(fid + 1)
        common = sorted(set(left) & set(right))
        if len(common) < int(min_motion_tracks):
            continue

        dxs, dys, sxs, sys_ = [], [], [], []
        for tid in common:
            a = left[tid]
            b = right[tid]
            acx, acy = bbox_center(a)
            bcx, bcy = bbox_center(b)
            aw = max(1.0, float(a["x2"] - a["x1"]))
            ah = max(1.0, float(a["y2"] - a["y1"]))
            bw = max(1.0, float(b["x2"] - b["x1"]))
            bh = max(1.0, float(b["y2"] - b["y1"]))
            dxs.append(float(bcx - acx))
            dys.append(float(bcy - acy))
            sxs.append(float(bw / aw))
            sys_.append(float(bh / ah))

        dx = float(np.median(dxs))
        dy = float(np.median(dys))
        sx = float(np.median(sxs))
        sy = float(np.median(sys_))

        first, last = spans()
        ended = [tid for tid in left if last.get(tid) == fid and tid not in right]
        started = [tid for tid in right if first.get(tid) == fid + 1 and tid not in left]
        if not ended or not started:
            continue

        pairs = []
        for old_tid in ended:
            predicted = _predict_box_with_motion(
                _bbox_tuple(left[old_tid]), dx, dy, sx, sy
            )
            pcx, pcy = bbox_center(predicted)
            pdiag = max(
                1.0,
                float(
                    np.hypot(
                        predicted["x2"] - predicted["x1"],
                        predicted["y2"] - predicted["y1"],
                    )
                ),
            )

            for new_tid in started:
                obj = right[new_tid]
                iou = float(bbox_iou(predicted, obj))
                ncx, ncy = bbox_center(obj)
                center_ratio = float(np.hypot(ncx - pcx, ncy - pcy) / pdiag)
                aratio = float(area_ratio(predicted, obj))

                valid = (
                    iou >= float(min_pred_iou)
                    or (
                        center_ratio <= float(max_center_ratio)
                        and aratio >= float(min_area_ratio)
                    )
                )
                if not valid:
                    continue

                score = (
                    2.0 * iou
                    + max(0.0, 1.0 - center_ratio)
                    + aratio
                )
                pairs.append((score, old_tid, new_tid, iou, center_ratio, aratio))

        pairs.sort(reverse=True)
        used_old = set()
        used_new = set()
        for score, old_tid, new_tid, iou, center_ratio, aratio in pairs:
            if old_tid in used_old or new_tid in used_new:
                continue
            used_old.add(old_tid)
            used_new.add(new_tid)

            for objs in sam_frames:
                for obj in objs:
                    if int(obj.get("track_id", -1)) == int(new_tid):
                        obj["track_id"] = int(old_tid)

            for raw_id, stable_id in list(raw_to_stable.items()):
                if int(stable_id) == int(new_tid):
                    raw_to_stable[raw_id] = int(old_tid)

            merges.append(
                {
                    "frame_boundary": [int(fid), int(fid + 1)],
                    "from_track": int(new_tid),
                    "to_track": int(old_tid),
                    "pred_iou": float(iou),
                    "center_ratio": float(center_ratio),
                    "area_ratio": float(aratio),
                    "score": float(score),
                }
            )

    return merges

def _bbox_intersection_area(a, b):
    x1 = max(float(a["x1"]), float(b["x1"]))
    y1 = max(float(a["y1"]), float(b["y1"]))
    x2 = min(float(a["x2"]), float(b["x2"]))
    y2 = min(float(a["y2"]), float(b["y2"]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)

def merge_duplicate_handoff_tracks(
    sam_frames,
    raw_to_stable,
    min_overlap_frames=8,
    min_containment=0.80,
    min_overlap_fraction=0.55,
    max_area_ratio=0.25,
):
    """Merge a tiny duplicate/fragment track into the full-object track.

    This is intentionally stricter than normal ID stitching.  It only merges
    two tracks when they coexist for multiple frames, one is almost completely
    contained by the other, and their areas are strongly asymmetric.  That
    pattern is typical of a SAM fragment on a bottle body/label during a
    gripper handoff.  Two genuine neighboring bottles have comparable areas
    and therefore are not merged.
    """
    merges = []

    while True:
        by_track = defaultdict(dict)
        for fid, objects in enumerate(sam_frames):
            for obj in objects:
                tid = obj.get("track_id")
                if tid is not None:
                    by_track[int(tid)][int(fid)] = obj

        tids = sorted(by_track)
        candidates = []
        for i, ta in enumerate(tids):
            for tb in tids[i + 1:]:
                common = sorted(set(by_track[ta]) & set(by_track[tb]))
                if len(common) < int(min_overlap_frames):
                    continue

                strong = []
                for fid in common:
                    a = by_track[ta][fid]
                    b = by_track[tb][fid]
                    aa = max(1.0, bbox_area(a))
                    bb = max(1.0, bbox_area(b))
                    inter = _bbox_intersection_area(a, b)
                    containment = float(inter / min(aa, bb))
                    ratio = float(min(aa, bb) / max(aa, bb))
                    if containment >= float(min_containment):
                        strong.append((containment, ratio))

                if len(strong) < int(min_overlap_frames):
                    continue
                overlap_fraction = float(len(strong) / max(1, len(common)))
                if overlap_fraction < float(min_overlap_fraction):
                    continue

                median_containment = float(np.median([x[0] for x in strong]))
                median_ratio = float(np.median([x[1] for x in strong]))
                if median_ratio > float(max_area_ratio):
                    continue

                score = (
                    float(len(strong))
                    * overlap_fraction
                    * median_containment
                    * max(0.0, 1.0 - median_ratio)
                )
                candidates.append(
                    (score, ta, tb, len(common), len(strong),
                     overlap_fraction, median_containment, median_ratio)
                )

        if not candidates:
            break

        candidates.sort(reverse=True)
        (
            score, ta, tb, common_n, strong_n, overlap_fraction,
            median_containment, median_ratio,
        ) = candidates[0]

        def track_median_area(tid):
            vals = [bbox_area(o) for o in by_track[tid].values()]
            return float(np.median(vals)) if vals else 0.0

        area_a = track_median_area(ta)
        area_b = track_median_area(tb)
        canonical = int(ta if area_a >= area_b else tb)
        fragment = int(tb if canonical == ta else ta)

        # Use the full-object median area as a weak physical-size prior.  In
        # gripper scenes the fragment track can occasionally explode onto the
        # robot arm, so blindly keeping the larger overlapping mask would be
        # wrong.  Prefer the candidate whose area is closest (in log scale) to
        # the normal full-object area.
        canonical_reference_area = max(1.0, area_a, area_b)
        for fid, objects in enumerate(sam_frames):
            same = [o for o in objects if int(o.get("track_id", -1)) in {canonical, fragment}]
            if not same:
                continue
            if len(same) >= 2:
                def area_deviation(obj):
                    ratio = max(1e-6, float(bbox_area(obj)) / canonical_reference_area)
                    return abs(float(np.log(ratio)))

                keep = min(same, key=area_deviation)
                new_objects = []
                for obj in objects:
                    tid = int(obj.get("track_id", -1))
                    if tid not in {canonical, fragment}:
                        new_objects.append(obj)
                    elif obj is keep:
                        obj["track_id"] = canonical
                        new_objects.append(obj)
                sam_frames[fid] = new_objects
            else:
                only = same[0]
                ratio = float(bbox_area(only) / canonical_reference_area)
                # Early in the video the future canonical raw ID may not exist
                # yet; a normal-sized predecessor should be preserved.  A tiny
                # label fragment or giant gripper/arm leakage is suppressed.
                if 0.35 <= ratio <= 2.50:
                    only["track_id"] = canonical
                elif int(only.get("track_id", -1)) == fragment:
                    sam_frames[fid] = [
                        o for o in objects if o is not only
                    ]

        for raw_id, stable_id in list(raw_to_stable.items()):
            if int(stable_id) == fragment:
                raw_to_stable[raw_id] = canonical

        merges.append(
            {
                "fragment_track": fragment,
                "canonical_track": canonical,
                "common_frames": int(common_n),
                "contained_frames": int(strong_n),
                "overlap_fraction": float(overlap_fraction),
                "median_containment": float(median_containment),
                "median_area_ratio": float(median_ratio),
                "score": float(score),
            }
        )

    return merges
