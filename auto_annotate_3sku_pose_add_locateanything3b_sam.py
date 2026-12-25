#!/usr/bin/env python3
"""Three snack SKUs: project LocateAnything-3B -> SAM3 -> visible contour pose.

This entry point reuses the project's model adapters, catalog gates, SAM mask
selection, OBB and X-AnyLabeling exporters. Package-specific contour corners
avoid the bottle-cap support rule collapsing both upper points onto a bag tip.
No inventory count or image-specific coordinates are used to create labels.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import os
import random
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, os.environ.get("PIPELINE_THREADS", "32"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import numpy as np
import torch
from PIL import Image

import auto_annotate_3sku_locateanything3b_sam as shared
from video_obb_pipeline.annotation import (
    POSE_KEYPOINT_NAMES, _pose_local_frame, _to_local, annotation_keypoints, make_xany_point_shape,
    make_xany_rotation_shape, mask_to_rotation_box, order_quad_image_corners,
    write_xanylabeling_json,
)
from video_obb_pipeline.config import (
    DEFAULT_LOCATE_CHECKPOINT, DEFAULT_LOCATE_CONFIG, DEFAULT_PROJECT_ROOT,
    DEFAULT_SAM_CHECKPOINT, DEFAULT_XANY_SERVER_ROOT,
)
from video_obb_pipeline.geometry import bbox_iou
from video_obb_pipeline.locate import _passes_detection_gate, load_locate_worker
from video_obb_pipeline.runtime import release_locate_worker, resolve_sam_checkpoint
from video_obb_pipeline.sam3 import _choose_box_prompt_mask, _to_numpy, load_sam_image_tools
from video_obb_pipeline.sku_config import load_sku_config

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs/sku/retail_3sku_pose_add_locateanything3b_sam.yaml"
LABELS = {"lays_classic", "ya_tudou_red_bag", "oreo_box"}


def parse_args(*, default_input_dir="/home/yhn/Downloads/3sku_pose_add/1",
               default_output_dir="/home/yhn/Downloads/3sku_pose_add/1_3sku_pose_auto",
               default_config=DEFAULT_CONFIG, default_batch_size=8, description=__doc__):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--input-dir", default=default_input_dir)
    p.add_argument("--output-dir", default=default_output_dir)
    p.add_argument("--sku-config", default=str(default_config))
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--sample-size", type=int, default=0, help="Random N images only; 0 processes all")
    p.add_argument("--seed", type=int, default=20261023)
    p.add_argument("--batch-size", type=int, default=default_batch_size)
    p.add_argument("--threads", type=int, default=int(os.environ.get("PIPELINE_THREADS", "32")))
    p.add_argument("--force", action="store_true", help="Re-export existing annotations")
    p.add_argument("--reuse-locate-cache", action="store_true", help="Reuse a matching model/config/image cache")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--project-root", default=DEFAULT_PROJECT_ROOT)
    p.add_argument("--xany-server-root", default=DEFAULT_XANY_SERVER_ROOT)
    p.add_argument("--locate-config", default=DEFAULT_LOCATE_CONFIG)
    p.add_argument("--locate-checkpoint", default=DEFAULT_LOCATE_CHECKPOINT)
    p.add_argument("--sam-checkpoint", default=DEFAULT_SAM_CHECKPOINT)
    p.add_argument("--sam-resolution", type=int, default=None)
    p.add_argument("--locate-max-new-tokens", type=int, default=512)
    args = p.parse_args()
    if args.batch_size < 1 or args.threads < 1 or args.sample_size < 0:
        p.error("batch-size/threads must be positive and sample-size must be nonnegative")
    return args


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def merge_proposals(rows):
    """Remove repeated boxes without the old vertical-shelf proximity heuristic.

    Nearby bags are separate instances even when their horizontal boxes overlap.
    SAM mask overlap, below, resolves the remaining repeated face proposals.
    """
    kept = []
    for det in sorted(rows, key=shared._det_rank, reverse=True):
        duplicate = False
        for old in kept:
            if old["label"] != det["label"]:
                continue
            ix = max(0, min(old["x2"], det["x2"]) - max(old["x1"], det["x1"]))
            iy = max(0, min(old["y2"], det["y2"]) - max(old["y1"], det["y1"]))
            areas = [(d["x2"]-d["x1"])*(d["y2"]-d["y1"]) for d in (old, det)]
            if bbox_iou(det, old) >= 0.55 or ix*iy / max(1, min(areas)) >= 0.88:
                duplicate = True
                break
        if not duplicate:
            kept.append(dict(det))
    shared.attach_candidate_labels(kept, 0.45)
    return kept


def package_hull(mask, include_components=False):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours,key=cv2.contourArea)
    if include_components:
        minimum = max(8.,cv2.contourArea(contour)*.003)
        retained = [c for c in contours if cv2.contourArea(c)>=minimum]
        if retained:
            contour = np.concatenate(retained)
    return cv2.convexHull(contour)


def package_keypoints(mask, rotation_box, label, corner_order="image", include_components=False):
    """Select four spread-out corners on the actual package contour.

    Cartons and sealed bags have no bottle cap. Maximal contour quadrilaterals
    preserve their visible tapered/side silhouette instead of applying the
    general bottle-top support weighting. All points come from SAM boundary
    pixels, including for clipped and partially occluded instances.
    """
    hull = package_hull(mask,include_components)
    if hull is None:
        return {}
    perimeter = cv2.arcLength(hull, True)
    # Bound the exhaustive 4-vertex search; approxPolyDP retains actual hull
    # vertices, so there are no synthetic points outside the visible contour.
    for ratio in (0.002, 0.004, 0.007, 0.010, 0.015):
        reduced = cv2.approxPolyDP(hull, max(0.5, perimeter*ratio), True)
        if len(reduced) <= 24:
            break
    candidates = reduced.reshape(-1, 2).astype(np.float32)
    if len(candidates) < 4:
        candidates = hull.reshape(-1, 2).astype(np.float32)
    if 4 <= len(candidates) <= 50:
        indices = np.asarray(list(itertools.combinations(range(len(candidates)), 4)))
        quads = candidates[indices]
        area = np.abs(np.sum(quads[:,:,0]*np.roll(quads[:,:,1], -1, axis=1)
                             - quads[:,:,1]*np.roll(quads[:,:,0], -1, axis=1), axis=1)) / 2
        edges = np.linalg.norm(quads - np.roll(quads, -1, axis=1), axis=2)
        # Exclude a nearly repeated pair even if a narrow contour tip has a
        # one-pixel SAM spur. This is relative to object size, not scene scale.
        valid = edges.min(axis=1) >= max(3.0, 0.08*np.sqrt(max(1.0, cv2.contourArea(hull))))
        if valid.any():
            area[~valid] = -1
        quad = order_quad_image_corners(quads[int(np.argmax(area))])
        if corner_order == "image_cycle":
            # Keep the project's image-coordinate TL/BL/TR/BR convention.
            # Evaluate cyclic assignments together: independent extrema or an
            # OBB axis can swap the left/right names on a very narrow side.
            uv = (quad-quad.min(axis=0))/np.maximum(1.,np.ptp(quad,axis=0))
            around = np.argsort(np.arctan2(uv[:,1]-uv[:,1].mean(),uv[:,0]-uv[:,0].mean()))
            targets = np.asarray([[0,0],[1,0],[1,1],[0,1]])
            choices = [np.roll(around,-i) for i in range(4)]
            valid_choices = [idx for idx in choices
                if quad[idx[[0,3]],0].mean() < quad[idx[[1,2]],0].mean()
                and quad[idx[[0,1]],1].mean() < quad[idx[[2,3]],1].mean()]
            order = min(valid_choices or choices,key=lambda idx:(
                float(quad[idx[0]].sum()),float(np.square(uv[idx]-targets).sum())))
            quad = quad[order]
        if corner_order == "local_frame":
            # Sum/difference image-corner sorting can reverse TL/TR/BR/BL on
            # steeply tilted cartons. Use the project's right/down object axes
            # to choose the best cyclic assignment without moving any point.
            frame = _pose_local_frame(mask,rotation_box)
            if frame is not None:
                uv = _to_local(quad,frame)
                uv = (uv - [frame["u_min"],frame["v_min"]]) / [
                    max(1.,frame["u_max"]-frame["u_min"]),
                    max(1.,frame["v_max"]-frame["v_min"])]
                around = np.argsort(np.arctan2(uv[:,1]-uv[:,1].mean(),uv[:,0]-uv[:,0].mean()))
                targets = np.asarray([[0,0],[1,0],[1,1],[0,1]])
                choices = [np.roll(around,-i) for i in range(4)]
                order = min(choices,key=lambda idx:np.square(uv[idx]-targets).sum())
                quad = quad[order]
        by_name = dict(zip(("top-left", "top-right", "bottom-right", "bottom-left"), quad))
        return {f"{label} {name}": by_name[name].astype(float).tolist() for name in POSE_KEYPOINT_NAMES}
    return annotation_keypoints(rotation_box, mask, label, "corners")


def preview_image(frame, objects):
    im = frame.copy()
    for obj in objects:
        color = tuple(obj["color_bgr"])
        mask = obj["mask"]
        im[mask] = (im[mask]*0.85 + np.asarray(color)*0.15).astype(np.uint8)
        corners = list(obj["keypoints"].values())
        q = np.rint(np.asarray(corners)[[0,2,3,1]]).astype(np.int32)
        cv2.polylines(im, [q], True, color, 2, cv2.LINE_AA)
        for name, pt in zip(("TL", "BL", "TR", "BR"), corners):
            x,y = map(lambda v:int(round(v)), pt)
            cv2.circle(im, (x,y), 4, (255,255,255), -1, cv2.LINE_AA)
            cv2.circle(im, (x,y), 4, color, 1, cv2.LINE_AA)
            cv2.putText(im, name, (x+5,y-4), cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1, cv2.LINE_AA)
        x,y = q[0]
        cv2.putText(im, obj["label"], (max(0,x-12), max(16,y-16)),
                    cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
    return im


def segment_proposal(processor, frame, det, sam_cfg):
    """Grow a truncated SAM crop and retry weak partial package masks."""
    h,w = frame.shape[:2]
    padding = float(sam_cfg.get("crop_padding",0.16))
    best = None
    for attempt in range(3):
        crop = shared.expand_xyxy(det,w,h,padding)
        x1,y1,x2,y2 = [crop[k] for k in ("x1","y1","x2","y2")]
        image = Image.fromarray(cv2.cvtColor(frame[y1:y2,x1:x2],cv2.COLOR_BGR2RGB))
        box = shared.box_to_crop_cxcywh(det,crop)
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
            state = processor.set_image(image)
            if sam_cfg.get("text_prompt"):
                processor.set_text_prompt(str(sam_cfg["text_prompt"]),state=state)
            output = processor.add_geometric_prompt(box=box,label=True,state=state)
        mask_crop,score = _choose_box_prompt_mask(output,y2-y1,x2-x1,box,
                                                 float(sam_cfg.get("min_box_coverage",0.10)))
        if mask_crop is None:
            # One retry at a larger context, never a rectangular substitute.
            if attempt == 0:
                padding = max(.65,padding*2)
                continue
            break
        touches = ((x1>0 and mask_crop[:,:2].any()) or (y1>0 and mask_crop[:2].any())
                   or (x2<w and mask_crop[:,-2:].any()) or (y2<h and mask_crop[-2:].any()))
        mask = np.zeros((h,w),bool)
        mask[y1:y2,x1:x2] = mask_crop
        rank = (not touches,float(score or 0))
        if best is None or rank > best[0]:
            best = (rank,mask,score,attempt+1)
        if not touches and float(score or 0)>=float(sam_cfg.get("refine_below_score",.65)):
            break
        padding = max(.65,padding*2)
    if best is None:
        return None,None,attempt+1
    return best[1],best[2],attempt+1


def semantic_package_masks(processor, frame, sam_cfg):
    """Share one image encoder pass across class-specific whole-package prompts.

    These masks supply geometry only. A mask must overlap a LocateAnything
    detection of the same SKU before it can become an annotation.
    """
    cfg = sam_cfg.get("whole_package", {})
    if not cfg.get("enabled", False):
        return {}
    masks = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = processor.set_image(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        queries = [(label,prompt) for label,value in cfg.get('prompts',{}).items()
                   for prompt in (value if isinstance(value,list) else [value])] + [
            (f"_exclude_{i}",prompt) for i,prompt in enumerate(cfg.get("exclude_prompts",[]))]
        for label, prompt in queries:
            processor.reset_all_prompts(state)
            output = processor.set_text_prompt(prompt, state=state)
            rows = []
            threshold = float(cfg.get("exclude_min_score",.30) if label.startswith("_exclude_") else cfg.get("min_score",.50))
            weak_fragment_threshold = cfg.get('weak_fragment_min_scores',{}).get(label,threshold)
            candidate_threshold = min(threshold,float(weak_fragment_threshold))
            hypotheses = list(zip(_to_numpy(output["masks"])[:, 0], _to_numpy(output["scores"])))
            for mask, score in hypotheses:
                if float(score) >= candidate_threshold and mask.any():
                    mask = mask.astype(bool)
                    if label.startswith('_exclude_') and cfg.get('fill_exclusion_holes',False):
                        # A depicted product can become a hole in a screen
                        # mask. Fill enclosed holes, preserving open occlusion
                        # notches made by physical products in front of it.
                        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                        filled=np.zeros(mask.shape,np.uint8)
                        cv2.drawContours(filled,contours,-1,1,cv2.FILLED)
                        mask=filled.astype(bool)
                    if label.startswith('_exclude_') and prompt in cfg.get('frame_corner_hull_exclusion_prompts',[]):
                        # A displayed product at a cropped screen corner is an
                        # OPEN notch, so enclosed-hole filling cannot remove
                        # it. Screen evidence on both adjacent frame borders
                        # supports extending its exclusion hull to that corner.
                        # This is only a distractor region, never a SKU mask.
                        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                        h,w=mask.shape
                        corners=[(0,0),(w-1,0),(w-1,h-1),(0,h-1)]
                        touches=[mask[:2].any(),mask[:,-2:].any(),mask[-2:].any(),mask[:,:2].any()]
                        supported=[p for i,p in enumerate(corners) if touches[i] and touches[(i-1)%4]]
                        if contours and supported:
                            points=np.concatenate(list(contours)+[np.asarray(supported,np.int32).reshape(-1,1,2)])
                            filled=np.zeros(mask.shape,np.uint8)
                            cv2.fillConvexPoly(filled,cv2.convexHull(points),1)
                            mask=filled.astype(bool)
                    if cfg.get("merge_nested_hypotheses",False) and not label.startswith("_exclude_"):
                        # Occlusion can produce a strong main-body hypothesis
                        # and a lower-scoring version retaining a detached
                        # visible corner. Only fuse near-identical hypotheses,
                        # with a bounded amount of additional real SAM pixels.
                        main_area = int(mask.sum())
                        for support,support_score in hypotheses:
                            if float(support_score)<float(cfg.get("support_min_score",.20)) or not support.any():
                                continue
                            inter = np.count_nonzero(mask & support)
                            extra = np.count_nonzero(support & ~mask)
                            if inter/max(1,min(main_area,support.sum())) >= .85 and extra<=main_area*float(cfg.get('support_max_extra_ratio',.20)):
                                mask = mask | support
                    rows.append((mask, float(score)))
            masks.setdefault(label,[]).extend(rows)
    for label in cfg.get('ensemble_merge_labels',[]):
        rows=masks.get(label,[])
        for i,(mask,score) in enumerate(rows):
            for other,other_score in rows:
                inter=np.count_nonzero(mask & other)
                if inter/max(1,min(mask.sum(),other.sum()))>=.85 and max(mask.sum(),other.sum())<=3*min(mask.sum(),other.sum()):
                    mask=mask|other;score=max(score,other_score)
            rows[i]=(mask,score)
    for label in cfg.get('merge_occluded_fragment_labels',[]):
        rows=masks.get(label,[])
        changed=True
        while changed:
            changed=False
            for i,j in itertools.combinations(range(len(rows)),2):
                a,sa=rows[i];b,sb=rows[j]
                overlap=np.count_nonzero(a & b)/max(1,min(a.sum(),b.sum()))
                if overlap>float(cfg.get('fragment_max_overlap_fraction',0.)) or min(a.sum(),b.sum())>max(a.sum(),b.sum())*.35:
                    continue
                union=a|b; hull=package_hull(union,True)
                if hull is None:
                    continue
                region=np.zeros(a.shape,np.uint8);cv2.fillConvexPoly(region,hull,1);region=region.astype(bool)
                # Two fragments must touch the SAME physical occluder, and
                # the occluder must explain almost all space between them.
                for occluder_label in cfg.get('fragment_occluder_labels',['oreo_box']):
                    for occ,_ in masks.get(occluder_label,[]):
                        radius=int(cfg.get('fragment_touch_radius_pixels',8))
                        near=cv2.dilate(occ.astype(np.uint8),np.ones((2*radius+1,2*radius+1),np.uint8)).astype(bool)
                        if not (np.any(a & near) and np.any(b & near)):
                            continue
                        coverage=np.count_nonzero(region & (union|occ))/max(1,region.sum())
                        occlusion=np.count_nonzero(region & occ)/max(1,region.sum())
                        if (coverage>=float(cfg.get('fragment_min_explained_coverage',.80))
                            and occlusion>=float(cfg.get('fragment_min_occlusion_fraction',.20))):
                            score=max(sa,sb);remaining=[]
                            for k,(other,other_score) in enumerate(rows):
                                if k in (i,j):
                                    continue
                                # Remove duplicate main-body hypotheses after
                                # adding a fragment. Otherwise box matching can
                                # pick an old incomplete mask over the union.
                                contained=np.count_nonzero(other & union)/max(1,other.sum())
                                if (cfg.get('fragment_remove_contained_hypotheses',False)
                                    and contained>=.98 and union.sum()<=3*other.sum()):
                                    union=union|other;score=max(score,other_score)
                                else:
                                    remaining.append((other,other_score))
                            rows=remaining+[(union,score)]
                            changed=True
                            break
                    if changed:
                        break
                if changed:
                    break
        masks[label]=rows
    # Weak fragments can add real SAM pixels to a strong instance only when
    # the shared-occluder checks above pass. Never export a weak fragment as
    # a standalone instance or lower the accepted package confidence.
    for label in cfg.get('weak_fragment_min_scores',{}):
        masks[label]=[(mask,score) for mask,score in masks.get(label,[])
                      if score>=float(cfg.get('min_score',.50))]
    return masks


def match_semantic_mask(rows, det, min_overlap=.45):
    best = None
    for mask, score in rows:
        h, w = mask.shape
        x1, y1 = max(0, int(det["x1"])), max(0, int(det["y1"]))
        x2, y2 = min(w, int(det["x2"])), min(h, int(det["y2"]))
        overlap = np.count_nonzero(mask[y1:y2, x1:x2]) / max(1, min(mask.sum(), (x2-x1)*(y2-y1)))
        quality = overlap + .15*score
        if overlap >= min_overlap and (best is None or quality > best[0]):
            best = (quality, mask, score)
    return (best[1], best[2]) if best else (None, None)


def crop_distractor(processor, frame, mask, prompts, min_score=.30, required_prompts=(), min_positive_iou=0.):
    """Recheck ambiguous crop-only masks with larger local distractor views."""
    if not prompts and not required_prompts:
        return None
    ys,xs = np.where(mask)
    h,w = frame.shape[:2]
    padding=max(24,int(max(np.ptp(xs),np.ptp(ys))*.30))
    x1,y1=max(0,int(xs.min())-padding),max(0,int(ys.min())-padding)
    x2,y2=min(w,int(xs.max())+padding+1),min(h,int(ys.max())+padding+1)
    target=mask[y1:y2,x1:x2]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        state=processor.set_image(Image.fromarray(cv2.cvtColor(frame[y1:y2,x1:x2],cv2.COLOR_BGR2RGB)))
        for prompt in prompts:
            processor.reset_all_prompts(state)
            output=processor.set_text_prompt(prompt,state=state)
            for other,score in zip(_to_numpy(output['masks'])[:,0],_to_numpy(output['scores'])):
                if float(score)>=min_score and np.count_nonzero(target & other)/max(1,target.sum())>=.55:
                    return prompt
        if required_prompts:
            for prompt in required_prompts:
                processor.reset_all_prompts(state)
                output=processor.set_text_prompt(prompt,state=state)
                for other,score in zip(_to_numpy(output['masks'])[:,0],_to_numpy(output['scores'])):
                    inter=np.count_nonzero(target & other)
                    if (float(score)>=min_score and inter/max(1,target.sum())>=.55
                        and inter/max(1,np.count_nonzero(target|other))>=min_positive_iou):
                        return None
            return 'missing category evidence: '+', '.join(required_prompts)
    return None


def edge_color_proposals(frame, cfg):
    """Clipped color components propose class-specific model queries only."""
    if not cfg.get("enabled", False):
        return []
    h,w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue,sat,val = cv2.split(hsv)
    proposals = []
    colors = {
        "oreo_box": (hue>=90)&(hue<135)&(sat>55)&(val>40),
        "ya_tudou_red_bag": ((hue<12)|(hue>=170))&(sat>80)&(val>45),
        "lays_classic": (hue>=15)&(hue<40)&(sat>65)&(val>65),
    }
    for label in cfg.get("labels", ["oreo_box"]):
        binary = cv2.morphologyEx(colors[label].astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        _,_,stats,_ = cv2.connectedComponentsWithStats(binary,8)
        for x,y,bw,bh,area in stats[1:]:
            if area < int(cfg.get("min_area_pixels",180)) or min(bw,bh)<int(cfg.get("min_component_side",12)):
                continue
            if not (x<=3 or y<=3 or x+bw>=w-3 or y+bh>=h-3):
                continue
            if area / (bw*bh) < .18:
                continue
            side = max(160, int(max(bw,bh)*2))
            cx,cy = x+bw/2,y+bh/2
            proposals.append(dict(label=label,x1=max(0,int(cx-side/2)), y1=max(0,int(cy-side/2)),
                                  x2=min(w,int(cx+side/2)), y2=min(h,int(cy+side/2))))
    return sorted(proposals,key=lambda d:(d["x2"]-d["x1"])*(d["y2"]-d["y1"]),reverse=True)[:int(cfg.get("max_candidates",8))]


def run_locate(args, paths, frames, classes, raw, out):
    image_cfg = raw.get("image_pipeline", {})
    optional_labels = set(image_cfg.get("optional_labels", []))
    cache_path = out / "cache/locate_results.json"
    signature = hashlib.sha256(json.dumps({
        "config": {"classes":raw["classes"],"image_pipeline":image_cfg,
                   "locate_tiling":raw.get("pipeline",{}).get("locate_tiling",{})},
        "checkpoint": args.locate_checkpoint,
        "locate_config": Path(args.locate_config).read_text(),
        "tokens": args.locate_max_new_tokens, "version": 6,
    }, sort_keys=True).encode()).hexdigest()
    cache = {}
    if args.reuse_locate_cache and cache_path.exists():
        saved = json.loads(cache_path.read_text())
        if saved.get("signature") == signature:
            cache = saved.get("images", {})
    stamps = {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in paths}
    results = {str(p): cache[str(p)]["detections"] for p in paths
               if str(p) in cache and cache[str(p)].get("stat") == stamps[str(p)]}
    todo = [str(p) for p in paths if str(p) not in results]
    if not todo:
        print("[LOCATE] matching cache reused", flush=True)
        return results

    # Keep primary detections separate from fully recovered final detections.
    # An interrupted later batch must not discard all successful GPU work.
    primary_path = out / "cache/locate_primary_results.json"
    primary_cache = {}
    if args.reuse_locate_cache and primary_path.exists():
        saved = json.loads(primary_path.read_text())
        if saved.get("signature") == signature:
            primary_cache = saved.get("images", {})
    for name in todo:
        if name in primary_cache and primary_cache[name].get("stat") == stamps[name]:
            results[name] = primary_cache[name]["detections"]
    primary_todo = [name for name in todo if name not in results]
    print(f"[LOCATE] final cache={len(paths)-len(todo)}, "
          f"primary cache={len(todo)-len(primary_todo)}, "
          f"pending={len(primary_todo)}, batch ceiling={args.batch_size}", flush=True)

    worker_type = load_locate_worker(args.xany_server_root, args.locate_config)
    worker = worker_type(args.locate_checkpoint, device="cuda", dtype="bfloat16",
                         attn="sdpa", vision_attn="sdpa", scheduler="pipeline",
                         group_size=0, max_new_tokens=args.locate_max_new_tokens, temperature=0)
    class_map = shared.cfg_by_label(classes)
    batch_size = args.batch_size
    try:
        for start in range(0, len(primary_todo), batch_size):
            names = primary_todo[start:start+batch_size]
            detected = shared.locate_multiclass_batch(worker, [frames[p] for p in names], classes)
            for name, dets in zip(names, detected):
                results[name] = merge_proposals([d for d in dets if d["label"] in class_map])
                primary_cache[name] = {"stat":stamps[name], "detections":results[name]}
            atomic_json(primary_path, {"signature":signature, "images":primary_cache})
            print(f"[LOCATE] primary {min(start+batch_size,len(primary_todo))}/"
                  f"{len(primary_todo)} saved", flush=True)

        # Batch missing-class queries across images instead of serial GPU calls.
        jobs = [(name,cfg) for name in todo for cfg in classes
                if cfg["label"] not in optional_labels
                and cfg["label"] not in shared.present_labels(results[name])]
        for start in range(0, len(jobs), batch_size):
            part = jobs[start:start+batch_size]
            items = [(Image.fromarray(cv2.cvtColor(frames[name], cv2.COLOR_BGR2RGB)),
                      [cfg.get("metadata", {}).get("recovery_prompt", cfg["prompt"])]) for name,cfg in part]
            outputs = worker.detect_batch(items, verbose=False, generation_mode="hybrid")
            for (name,cfg), item, output in zip(part, items, outputs):
                # The recovery phrase is an alias only for this one query.
                recovery_cfg = dict(cfg, aliases=list(cfg.get("aliases", []))+[item[1][0]])
                rows = shared.parse_multiclass_result(output, frames[name], [recovery_cfg])
                for row in rows:
                    row["locate_source"] = "single_class_recovery"
                results[name] = merge_proposals(results[name]+rows)

        # Color only proposes WHERE to ask LocateAnything. A colored region
        # cannot directly create a SKU label or a pose annotation.
        crop_jobs = []
        edge_jobs = []
        fallback_cfg = image_cfg.get("color_fallback_recovery", {})
        for name in todo:
            frame = frames[name]
            proposals = shared._color_fallback_detections(frame, classes, results[name], fallback_cfg)
            for proposal in proposals:
                crop = shared.expand_xyxy(proposal, frame.shape[1], frame.shape[0], 0.30)
                crop_jobs.append((name, crop, frame[crop["y1"]:crop["y2"], crop["x1"]:crop["x2"]]))
            for crop in edge_color_proposals(frame, image_cfg.get("edge_color_recovery", {})):
                edge_jobs.append((name,crop,frame[crop["y1"]:crop["y2"],crop["x1"]:crop["x2"]]))
        for start in range(0, len(crop_jobs), batch_size):
            part = crop_jobs[start:start+batch_size]
            outputs = shared.locate_multiclass_batch(worker, [row[2] for row in part], classes)
            for (name,crop,_), rows in zip(part,outputs):
                valid_rows = []
                for row in rows:
                    for axis in ("x", "y"):
                        for end in ("1", "2"):
                            row[axis+end] += crop[axis+"1"]
                    row["locate_source"] = "color_roi_locate_verified"
                    keep,features = _passes_detection_gate(frames[name],row,class_map[row["label"]])
                    if keep:
                        row["detection_gate"] = features
                        valid_rows.append(row)
                results[name] = merge_proposals(results[name]+valid_rows)

        # A cropped carton side can lose its logo. Ask a short, single-class
        # query as well; SAM's whole-image distractor masks reject blue bottles.
        for edge_label in dict.fromkeys(crop["label"] for _,crop,_ in edge_jobs):
            if edge_label not in class_map:
                continue
            edge_prompt = image_cfg.get("edge_color_recovery",{}).get("prompts",{}).get(edge_label,
                class_map[edge_label].get("metadata",{}).get("recovery_prompt",class_map[edge_label]["prompt"]))
            cfg = dict(class_map[edge_label], prompt=edge_prompt,
                aliases=list(class_map[edge_label].get("aliases",[]))+[edge_prompt])
            label_jobs = [job for job in edge_jobs if job[1]["label"]==edge_label]
            saved_tokens = worker.max_new_tokens
            worker.max_new_tokens = min(saved_tokens,128)
            try:
                for start in range(0,len(label_jobs),batch_size):
                    part = label_jobs[start:start+batch_size]
                    query_frames = []
                    for _,_,im in part:
                        scale = max(1.,float(image_cfg.get("edge_color_recovery",{}).get("min_short_side",512))/min(im.shape[:2]))
                        query_frames.append(cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC))
                    outputs = shared.locate_multiclass_batch(worker,query_frames,[cfg])
                    for (name,crop,im),query_frame,rows in zip(part,query_frames,outputs):
                        valid_rows = []
                        for row in rows:
                            for axis,dim in (("x",1),("y",0)):
                                for end in ("1","2"):
                                    row[axis+end] = int(round(row[axis+end]*im.shape[dim]/query_frame.shape[dim]))+crop[axis+"1"]
                            keep,features = _passes_detection_gate(frames[name],row,cfg)
                            if keep:
                                row.update(locate_source="edge_roi_locate_verified",detection_gate=features)
                                valid_rows.append(row)
                        results[name] = merge_proposals(results[name]+valid_rows)
            finally:
                worker.max_new_tokens = saved_tokens

        # Expensive tiles are restricted to genuinely absent categories.
        for name in todo:
            for label in set(class_map) - optional_labels - shared.present_labels(results[name]):
                rows = shared.recover_tiles(worker, frames[name], class_map[label],
                                            raw.get("pipeline", {}).get("locate_tiling", {}), 0.55)
                results[name] = merge_proposals(results[name]+rows)
            print(f"[LOCATE] {Path(name).name}: {dict(shared.label_counts(results[name]))}", flush=True)
            cache[name] = {"stat":stamps[name], "detections":results[name]}
        atomic_json(cache_path, {"signature":signature, "images":cache})
    finally:
        runner = getattr(worker, "cuda_batch", None)
        args.locate_oom_retries = getattr(runner, "oom_retries", 0)
        args.locate_effective_batch_limit = getattr(runner, "limit", None) or batch_size
        release_locate_worker(worker)
        del worker
        gc.collect()
    for name in todo:
        cv2.imwrite(str(out/"locate_debug"/Path(name).name),
                    shared.draw_locate_debug(frames[name], results[name], class_map))
    return results


def main(*, required_labels=None, **entry_defaults):
    args = parse_args(**entry_defaults)
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the requested RTX 5090 performance profile")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(min(8,args.threads))
    cv2.setNumThreads(min(8,args.threads))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    sku = load_sku_config(args.sku_config)
    raw = shared.load_raw_yaml(args.sku_config)
    classes = sku["classes"]
    class_map = shared.cfg_by_label(classes)
    optional_labels = set(raw.get("image_pipeline", {}).get("optional_labels", []))
    if not optional_labels <= set(class_map):
        raise ValueError("optional_labels must belong to the configured SKU catalog")
    required_labels = LABELS if required_labels is None else set(required_labels)
    if set(class_map) != required_labels or any(not c["pose_enabled"] for c in classes):
        raise ValueError(f"This entry point requires exactly these pose-enabled SKUs: {sorted(required_labels)}")
    paths = shared.list_images(args.input_dir, args.recursive)
    if args.sample_size:
        if args.sample_size > len(paths):
            raise ValueError("sample-size exceeds the number of input images")
        paths = sorted(random.Random(args.seed).sample(paths, args.sample_size))
    out = Path(args.output_dir).resolve()
    if out == Path(args.input_dir).resolve() or Path(args.input_dir).resolve() in out.parents:
        raise ValueError("Use a separate output directory outside the source image directory")
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("Duplicate image stems; process each sequence in its own output directory")
    for sub in ("dataset", "preview", "masks", "cache", "locate_debug", "audit"):
        (out/sub).mkdir(parents=True,exist_ok=True)
    atomic_json(out/"sample_manifest.json", {"seed":args.seed if args.sample_size else None,
                "image_count":len(paths), "images":[str(p.resolve()) for p in paths]})
    shutil.copy2(args.sku_config, out/"sku_config.yaml")
    pending = [p for p in paths if args.force or not (out/"dataset"/(p.stem+".json")).exists()]
    if not pending:
        print(f"[DONE] All {len(paths)} images already annotated: {out/'dataset'}")
        return
    with ThreadPoolExecutor(max_workers=min(args.threads,16)) as pool:
        decoded = list(pool.map(lambda p:cv2.imread(str(p),cv2.IMREAD_COLOR), pending))
    frames = dict(zip(map(str,pending), decoded))
    for name,frame in frames.items():
        if frame is None:
            raise RuntimeError(f"Cannot decode {name}")
    print(f"[START] {len(pending)} images | {torch.cuda.get_device_name(0)} | threads={args.threads} | batch={args.batch_size}",flush=True)
    with torch.inference_mode():
        detections = run_locate(args,pending,frames,classes,raw,out)
    locate_seconds = time.perf_counter()-start
    sam_start = time.perf_counter()
    build, Processor = load_sam_image_tools(args.project_root)
    sam_cfg = raw.get("pipeline", {}).get("locate_driven_sam", {})
    model = build(checkpoint_path=resolve_sam_checkpoint(args.sam_checkpoint), load_from_HF=False,
                  device="cuda", enable_segmentation=True, enable_inst_interactivity=False, compile=False)
    processor = Processor(model,resolution=args.sam_resolution or int(sam_cfg.get("resolution",1008)),
                          device="cuda",confidence_threshold=float(sam_cfg.get("confidence_threshold",0.14)))
    audit = []
    for index,p in enumerate(pending,1):
        frame = frames[str(p)]
        h,w = frame.shape[:2]
        objects,shapes,accepted = [],[],[]
        id_mask = np.zeros((h,w),np.uint16)
        record = {"image":p.name,"objects":[],"rejected":[],"review_reasons":[]}
        semantic_masks = semantic_package_masks(processor, frame, sam_cfg)
        for det in detections[str(p)]:
            label = det["label"]
            effective_sam_cfg = dict(sam_cfg, **sam_cfg.get("class_overrides", {}).get(label, {}))
            mask,score = match_semantic_mask(semantic_masks.get(label, []),det)
            attempts = 1
            mask_source = "whole_package_text_sam3"
            if mask is None:
                if (label in sam_cfg.get("whole_package",{}).get("require_match_labels",[])
                    and det.get('locate_source') not in effective_sam_cfg.get('allow_crop_fallback_sources',[])):
                    record["rejected"].append({"label":label,"reason":"no_whole_package_match"})
                    continue
                mask,score,attempts = segment_proposal(processor,frame,det,effective_sam_cfg)
                mask_source = "locate_box_sam3"
            if mask is None:
                record["rejected"].append({"label":label,"reason":"sam_no_valid_mask",
                    "box":[det[k] for k in ("x1","y1","x2","y2")]})
                continue
            if float(score or 0) < float(effective_sam_cfg.get("min_accept_score",.45)):
                record["rejected"].append({"label":label,"reason":"weak_sam_confidence","sam_score":score})
                continue
            exclusions = [m for key,rows in semantic_masks.items() if key.startswith("_exclude_") for m,_ in rows]
            # A small printed detail inside a bag must not veto the whole bag.
            if any(np.count_nonzero(mask & other)/max(1,mask.sum()) >= .55 for other in exclusions):
                record["rejected"].append({"label":label,"reason":"sam_distractor_overlap"})
                continue
            if mask_source == 'locate_box_sam3':
                if effective_sam_cfg.get('crop_require_frame_edge',False) and not (
                    mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any()):
                    record['rejected'].append({'label':label,'reason':'crop_mask_not_clipped_at_frame_edge'})
                    continue
                distractor=crop_distractor(processor,frame,mask,effective_sam_cfg.get('crop_exclude_prompts',[]),
                    float(effective_sam_cfg.get('crop_exclude_min_score',.30)),effective_sam_cfg.get('crop_require_prompts',[]),
                    float(effective_sam_cfg.get('crop_require_min_iou',0.)))
                if distractor:
                    record['rejected'].append({'label':label,'reason':'crop_sam_distractor_overlap','prompt':distractor})
                    continue
            appearance_det = det
            if sam_cfg.get("appearance_over_whole_mask",False):
                ys,xs = np.where(mask)
                appearance_det = dict(det,x1=int(xs.min()),y1=int(ys.min()),x2=int(xs.max())+1,y2=int(ys.max())+1)
            final_label,features,status = shared.apply_mask_appearance_sanity(
                frame,appearance_det,mask,classes,sku.get("appearance_sanity",{}),strict=True)
            if final_label is None:
                record["rejected"].append({"label":label,"reason":"appearance_rejected","features":features})
                continue
            label = final_label
            if any(np.count_nonzero(mask&old)/max(1,min(mask.sum(),old.sum())) >= .78 for old in accepted):
                record["rejected"].append({"label":label,"reason":"duplicate_sam_mask"})
                continue
            geometry_mask = mask
            include_components = bool(sam_cfg.get("pose_include_visible_components",False))
            if include_components:
                hull = package_hull(mask,True)
                geometry_mask = np.zeros_like(mask,dtype=np.uint8)
                if hull is not None:
                    cv2.fillConvexPoly(geometry_mask,hull,1)
            rotation = mask_to_rotation_box(geometry_mask)
            if rotation is None:
                continue
            keypoints = package_keypoints(mask,rotation,label,
                corner_order=sam_cfg.get("pose_corner_order","image"),include_components=include_components)
            if len(keypoints)!=4:
                record["review_reasons"].append(f"{label}: no valid four-corner pose")
                continue
            gid = len(objects)+1
            shapes.append(make_xany_rotation_shape(label,rotation,gid,score=score))
            for ki,name in enumerate(POSE_KEYPOINT_NAMES):
                shapes.append(make_xany_point_shape(f"{label} {name}",keypoints[f"{label} {name}"],gid,
                    score=score,keypoint_name=name,keypoint_index=ki,pose_enabled=True,
                    keypoint_source="single_image_sam3_visible_package_contour"))
            accepted.append(mask)
            id_mask[mask] = gid
            objects.append({"label":label,"keypoints":keypoints,"color_bgr":class_map[label]["color_bgr"],"mask":mask})
            record["objects"].append({"group_id":gid,"label":label,"sam_score":score,
                "locate_source":det.get("locate_source"),"appearance_status":status,
                "keypoints":keypoints,"mask_area":int(mask.sum()),"sam_attempts":attempts,
                "mask_source":mask_source})
        for label in required_labels - optional_labels - {obj["label"] for obj in objects}:
            record["review_reasons"].append(f"{label}: not found; check visibility")
        shutil.copy2(p,out/"dataset"/p.name)
        write_xanylabeling_json(str(out/"dataset"/(p.stem+".json")),p.name,w,h,shapes,
                                sku["name"],annotation_mode="mixed_pose_obb")
        cv2.imwrite(str(out/"masks"/(p.stem+".png")),id_mask)
        if not args.no_preview:
            cv2.imwrite(str(out/"preview"/p.name),preview_image(frame,objects))
        atomic_json(out/"audit"/(p.stem+".json"),record)
        audit.append(record)
        print(f"[IMAGE] {index}/{len(pending)} {p.name}: {dict(Counter(o['label'] for o in objects))} review={len(record['review_reasons'])}",flush=True)
    elapsed = time.perf_counter()-start
    summary = {"input_dir":str(Path(args.input_dir).resolve()),"output_dir":str(out),
        "images_selected":len(paths),"images_processed":len(pending),"images_skipped":len(paths)-len(pending),
        "objects":sum(len(r["objects"]) for r in audit),"pose_points":4*sum(len(r["objects"]) for r in audit),
        "review_images":[r["image"] for r in audit if r["review_reasons"]],
        "seconds":round(elapsed,2),"seconds_per_image":round(elapsed/len(pending),2),
        "locate_seconds":round(locate_seconds,2),"sam_export_seconds":round(time.perf_counter()-sam_start,2),
        "threads":args.threads,"batch_size":args.batch_size,"sam_rectangle_fallback":False}
    summary["optional_labels"] = sorted(optional_labels)
    atomic_json(out/"summary.json",summary)
    print("[DONE] "+json.dumps(summary,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
