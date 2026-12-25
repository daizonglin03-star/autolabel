#!/usr/bin/env python3
"""Run the original successful temporal multi-SKU pipeline on an ordered image sequence.

Design principle:
  1. Preserve the original video experiment stages and defaults as much as possible.
  2. Keep distractor SKU classes during Locate / temporal voting / crop recheck.
  3. Export only Coca Cola / Arctic Ocean / Wuyi Shan in the final dataset.

This avoids the main failure mode of the three-class-only experiments: closed-set
reclassification was forced to call Sprite/snacks/Oreo one of the three targets.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_TARGETS = [
    "coca_cola_classic",
    "arctic_ocean_orange_soda",
    "wuyishan_mineral_water",
]


def natural_key(path: Path):
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def list_images(root: Path):
    if not root.is_dir():
        raise FileNotFoundError(root)
    rows = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    rows.sort(key=natural_key)
    if not rows:
        raise RuntimeError(f"No images found in: {root}")
    return rows


def parse_args():
    p = argparse.ArgumentParser(
        description="Image sequence -> original temporal video pipeline -> 3-target OBB export"
    )
    p.add_argument("--input-dir", required=True)
    p.add_argument("--sku-config", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--fps", type=float, default=10.0)

    # Original successful video settings: keep these explicit for reproducibility.
    p.add_argument("--det-every", type=int, default=3)
    p.add_argument("--det-batch-size", type=int, default=4)
    p.add_argument("--nms-iou", type=float, default=0.60)
    p.add_argument("--label-iou", type=float, default=0.25)
    p.add_argument("--semantic-verify-iou", type=float, default=0.35)
    p.add_argument("--track-recheck-frames", type=int, default=6)
    p.add_argument("--track-recheck-padding", type=float, default=0.18)
    p.add_argument("--track-recheck-min-match", type=float, default=0.45)
    p.add_argument("--track-recheck-prompt-ensemble", type=int, default=2)
    p.add_argument("--appearance-sanity-frames", type=int, default=15)
    p.add_argument("--sam-threshold", type=float, default=0.50)

    # Boundary refinement / temporal OBB repair are kept enabled by default.
    p.add_argument("--refine-resolution", type=int, default=1008)
    p.add_argument("--refine-confidence", type=float, default=0.20)
    p.add_argument("--refine-min-iou", type=float, default=0.45)
    p.add_argument("--refine-min-area-ratio", type=float, default=0.55)
    p.add_argument("--refine-min-long-extent-ratio", type=float, default=0.72)

    p.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    p.add_argument("--experiment-name", default="v6style_full_semantics")
    p.add_argument("--force", action="store_true")
    p.add_argument("--keep-carrier", action="store_true")
    return p.parse_args()


def make_lossless_carrier(images, work_dir: Path, fps: float):
    png_dir = work_dir / "sequence_png"
    video = work_dir / "sequence_ffv1.mkv"
    png_dir.mkdir(parents=True, exist_ok=True)

    mapping = []
    size = None
    for i, src in enumerate(images):
        frame = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Cannot read: {src}")
        h, w = frame.shape[:2]
        if size is None:
            size = (w, h)
        elif size != (w, h):
            raise RuntimeError(f"Mixed image sizes: {src.name}={w}x{h} expected={size[0]}x{size[1]}")
        dst = png_dir / f"frame_{i:06d}.png"
        if not cv2.imwrite(str(dst), frame):
            raise RuntimeError(f"Cannot write temp PNG: {dst}")
        mapping.append({"frame_id": i, "source": str(src.resolve()), "name": src.name})

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found. Install with: sudo apt install ffmpeg")
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-framerate", str(float(fps)), "-start_number", "0",
        "-i", str(png_dir / "frame_%06d.png"),
        "-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0", str(video),
    ]
    print("[CARRIER]", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return video, png_dir, mapping, size


def run_original_pipeline(args, carrier: Path, work_root: Path):
    exp_dir = work_root / args.experiment_name
    if args.force and exp_dir.exists():
        shutil.rmtree(exp_dir)

    cmd = [
        sys.executable, "-m", "video_obb_pipeline", str(carrier),
        "--sku-config", str(Path(args.sku_config).resolve()),
        "--output-root", str(work_root),
        "--experiment-name", args.experiment_name,
        "--det-every", str(max(1, args.det_every)),
        "--det-batch-size", str(max(1, args.det_batch_size)),
        "--nms-iou", str(args.nms_iou),
        "--label-iou", str(args.label_iou),
        "--semantic-verify-iou", str(args.semantic_verify_iou),
        "--track-recheck-frames", str(max(1, args.track_recheck_frames)),
        "--track-recheck-padding", str(args.track_recheck_padding),
        "--track-recheck-min-match", str(args.track_recheck_min_match),
        "--track-recheck-prompt-ensemble", str(max(1, args.track_recheck_prompt_ensemble)),
        "--appearance-sanity-frames", str(max(1, args.appearance_sanity_frames)),
        "--sam-threshold", str(args.sam_threshold),
        "--refine-resolution", str(args.refine_resolution),
        "--refine-confidence", str(args.refine_confidence),
        "--refine-min-iou", str(args.refine_min_iou),
        "--refine-min-area-ratio", str(args.refine_min_area_ratio),
        "--refine-min-long-extent-ratio", str(args.refine_min_long_extent_ratio),
    ]
    # Deliberately do NOT disable viewpoint trigger, track recheck, fragment merge,
    # duplicate merge, mask refine, or temporal OBB repair.
    print("[PIPELINE]", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return exp_dir


def color_map_from_yaml(path: Path):
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out = {}
    for c in raw.get("classes", []) or []:
        label = str(c.get("label", ""))
        bgr = c.get("color_bgr", [0, 200, 255])
        if label:
            out[label] = tuple(int(x) for x in bgr)
    return out


def draw_filtered_preview(image, shapes, colors):
    out = image.copy()
    for s in shapes:
        pts = np.asarray(s.get("points", []), dtype=np.float32)
        if pts.shape != (4, 2):
            continue
        pts_i = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
        label = str(s.get("label", ""))
        color = colors.get(label, (0, 200, 255))
        cv2.polylines(out, [pts_i], True, color, 2, cv2.LINE_AA)
        p = tuple(pts_i[0, 0].tolist())
        cv2.putText(out, label, (p[0], max(18, p[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
    return out


def filter_and_remap(images, exp_dir: Path, out_dir: Path, targets, sku_config: Path):
    src_dataset = exp_dir / "obb_dataset"
    if not src_dataset.is_dir():
        raise RuntimeError(f"Missing original OBB dataset: {src_dataset}")

    dataset = out_dir / "dataset"
    preview = out_dir / "preview"
    dataset.mkdir(parents=True, exist_ok=True)
    preview.mkdir(parents=True, exist_ok=True)

    target_set = set(targets)
    colors = color_map_from_yaml(sku_config)
    counts = {x: 0 for x in targets}
    empty = 0
    missing_json = 0

    for idx, src in enumerate(images):
        src_json = src_dataset / f"frame_{idx:06d}.json"
        dst_img = dataset / src.name
        dst_json = dataset / f"{src.stem}.json"
        dst_preview = preview / f"{src.stem}_obb.jpg"
        shutil.copy2(src, dst_img)

        if not src_json.is_file():
            missing_json += 1
            continue
        data = json.loads(src_json.read_text(encoding="utf-8"))
        kept = []
        for s in data.get("shapes", []) or []:
            if str(s.get("label", "")) in target_set:
                kept.append(s)
                counts[str(s.get("label"))] += 1
        data["shapes"] = kept
        data["imagePath"] = src.name
        data["imageData"] = None
        dst_json.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

        frame = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if frame is not None:
            cv2.imwrite(str(dst_preview), draw_filtered_preview(frame, kept, colors))
        if not kept:
            empty += 1

    summary = {
        "images": len(images),
        "targets": list(targets),
        "target_shape_counts": counts,
        "empty_images": empty,
        "missing_json": missing_json,
        "semantic_catalog": "full distractor-aware temporal catalog",
        "internal_experiment": str(exp_dir.resolve()),
        "dataset": str(dataset.resolve()),
        "preview": str(preview.resolve()),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[DONE]", json.dumps(summary, ensure_ascii=False))


def main():
    args = parse_args()
    input_dir = Path(args.input_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    sku = Path(args.sku_config).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    images = list_images(input_dir)
    print(f"[INPUT] frames={len(images)} first={images[0].name} last={images[-1].name}")

    work = out_dir / "_temporal_work"
    work.mkdir(parents=True, exist_ok=True)
    if args.force:
        shutil.rmtree(work / "sequence_png", ignore_errors=True)
        p = work / "sequence_ffv1.mkv"
        if p.exists():
            p.unlink()

    carrier, png_dir, mapping, size = make_lossless_carrier(images, work, args.fps)
    (work / "frame_mapping.json").write_text(
        json.dumps({"fps": args.fps, "size": size, "frames": mapping}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    exp = run_original_pipeline(args, carrier, work)
    filter_and_remap(images, exp, out_dir, args.targets, sku)

    if not args.keep_carrier:
        shutil.rmtree(png_dir, ignore_errors=True)
        if carrier.exists():
            carrier.unlink()


if __name__ == "__main__":
    main()
