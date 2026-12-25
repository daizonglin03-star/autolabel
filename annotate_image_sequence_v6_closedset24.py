#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Accurate/fast image-sequence wrapper around the original v6 temporal pipeline.

Default mode keeps the original SAM3 tracking / temporal voting / track recheck /
appearance sanity / mask refine / OBB repair stages, but changes only the PRIMARY
LocateAnything keyframe detector from forced per-class queries to one closed-set
multi-class query. This removes the main source of false positives and cuts the
Locate keyframe workload from roughly N_classes+1 VLM generations to one.

Use --exact-old-locate to fall back to the untouched original per-class Locate
behavior while still exporting only the requested three OBB classes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Set CPU thread environment before importing cv2/numpy.
DEFAULT_CPU_THREADS = 24
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, str(DEFAULT_CPU_THREADS))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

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
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", path.name.lower())]


def list_images(root: Path):
    if not root.is_dir():
        raise FileNotFoundError(root)
    rows = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    rows.sort(key=natural_key)
    if not rows:
        raise RuntimeError(f"No images found in {root}")
    return rows


def parse_args():
    p = argparse.ArgumentParser(description="V6 temporal OBB pipeline with closed-set primary Locate and exact-old fallback")
    p.add_argument("--input-dir", required=True)
    p.add_argument("--sku-config", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--run-pipeline", default="run_pipeline.py")
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--cpu-threads", type=int, default=24)

    # Accuracy/speed preset tuned for a static retail shelf sequence.
    p.add_argument("--det-every", type=int, default=3,
                   help="Keep the original high-accuracy keyframe interval.")
    p.add_argument("--det-batch-size", type=int, default=4,
                   help="Original stable Locate batch. Closed-set mode is already much faster.")
    p.add_argument("--nms-iou", type=float, default=0.65)
    p.add_argument("--label-iou", type=float, default=0.30)
    p.add_argument("--semantic-verify-iou", type=float, default=0.35)
    p.add_argument("--track-recheck-frames", type=int, default=6)
    p.add_argument("--track-recheck-padding", type=float, default=0.18)
    p.add_argument("--track-recheck-min-match", type=float, default=0.45)
    p.add_argument("--track-recheck-prompt-ensemble", type=int, default=2,
                   help="Keep two prompt orders for higher track semantic stability.")
    p.add_argument("--appearance-sanity-frames", type=int, default=15)
    p.add_argument("--sam-threshold", type=float, default=0.50)
    p.add_argument("--sam-max-objects", type=int, default=64)

    # Stable 5090 memory/perf profile.
    p.add_argument("--min-free-vram-gb", type=float, default=2.0)
    p.add_argument("--sam-vram-check-every", type=int, default=32)
    p.add_argument("--sam-chunk-frames", type=int, default=0)

    # High-res boundary refine is important for OBB accuracy.
    p.add_argument("--refine-resolution", type=int, default=1008)
    p.add_argument("--refine-confidence", type=float, default=0.20)
    p.add_argument("--refine-min-iou", type=float, default=0.45)
    p.add_argument("--refine-min-area-ratio", type=float, default=0.55)
    p.add_argument("--refine-min-long-extent-ratio", type=float, default=0.72)

    p.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    p.add_argument("--experiment-name", default="v6_closedset24_full_semantics")
    p.add_argument("--exact-old-locate", action="store_true",
                   help="Use the original per-class primary Locate queries instead of closed-set mode.")
    p.add_argument("--enable-viewpoint-trigger", action="store_true",
                   help="Off by default for this static shelf sequence; periodic Locate still runs.")
    p.add_argument("--force", action="store_true")
    p.add_argument("--keep-carrier", action="store_true")
    return p.parse_args()


def _probe_image(path: Path):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(f"Cannot read image: {path}")
    h, w = im.shape[:2]
    return w, h


def validate_images(images, workers):
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        sizes = list(ex.map(_probe_image, images))
    first = sizes[0]
    for p, sz in zip(images, sizes):
        if sz != first:
            raise RuntimeError(f"Mixed image size: {p.name}={sz[0]}x{sz[1]} expected={first[0]}x{first[1]}")
    return first


def make_fast_carrier(images, work: Path, fps: float, workers: int):
    """Create a lossless FFV1 carrier without a PNG conversion pass when possible."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found")

    links = work / "sequence_links"
    video = work / "sequence_ffv1.mkv"
    shutil.rmtree(links, ignore_errors=True)
    links.mkdir(parents=True, exist_ok=True)

    suffixes = {p.suffix.lower() for p in images}
    same_suffix = len(suffixes) == 1
    mapping = []

    if same_suffix:
        suffix = images[0].suffix.lower()
        # Numbered hardlinks are effectively free and guarantee deterministic ordering.
        for i, src in enumerate(images):
            dst = links / f"frame_{i:06d}{suffix}"
            try:
                os.link(src, dst)
            except OSError:
                os.symlink(src.resolve(), dst)
            mapping.append({"frame_id": i, "source": str(src.resolve()), "name": src.name})
        pattern = links / f"frame_%06d{suffix}"
    else:
        # Rare mixed-format fallback: parallel lossless PNG normalization.
        png_dir = work / "sequence_png"
        shutil.rmtree(png_dir, ignore_errors=True)
        png_dir.mkdir(parents=True, exist_ok=True)

        def convert(row):
            i, src = row
            im = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if im is None:
                raise RuntimeError(f"Cannot read image: {src}")
            dst = png_dir / f"frame_{i:06d}.png"
            if not cv2.imwrite(str(dst), im, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise RuntimeError(f"Cannot write {dst}")
            return {"frame_id": i, "source": str(src.resolve()), "name": src.name}

        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            mapping = list(ex.map(convert, enumerate(images)))
        pattern = png_dir / "frame_%06d.png"

    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-threads", str(max(1, workers)),
        "-framerate", str(float(fps)), "-start_number", "0",
        "-i", str(pattern),
        "-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0",
        "-threads", str(max(1, workers)),
        str(video),
    ]
    print("[CARRIER]", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return video, mapping


def run_pipeline(args, carrier: Path, work: Path):
    exp = work / args.experiment_name
    if args.force and exp.exists():
        shutil.rmtree(exp)

    entry = Path(args.run_pipeline)
    if not entry.is_file():
        raise FileNotFoundError(f"run_pipeline.py not found: {entry}")

    cmd = [
        sys.executable, str(entry.resolve()), str(carrier),
        "--sku-config", str(Path(args.sku_config).resolve()),
        "--output-root", str(work),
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
        "--sam-max-objects", str(args.sam_max_objects),
        "--sam-chunk-frames", str(args.sam_chunk_frames),
        "--min-free-vram-gb", str(args.min_free_vram_gb),
        "--sam-vram-check-every", str(max(0, args.sam_vram_check_every)),
        "--refine-resolution", str(args.refine_resolution),
        "--refine-confidence", str(args.refine_confidence),
        "--refine-min-iou", str(args.refine_min_iou),
        "--refine-min-area-ratio", str(args.refine_min_area_ratio),
        "--refine-min-long-extent-ratio", str(args.refine_min_long_extent_ratio),
        "--disable-pose-dataset-export",
        "--disable-mask-previews",
        "--locate-attn", "sdpa",
        "--locate-vision-attn", "sdpa",
        "--locate-scheduler", "pipeline",
    ]
    if not args.enable_viewpoint_trigger:
        cmd.append("--disable-viewpoint-trigger")

    env = os.environ.copy()
    t = str(max(1, args.cpu_threads))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[k] = t
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    if args.exact_old_locate:
        env.pop("VIDEO_OBB_LOCATE_MODE", None)
        print("[LOCATE-MODE] exact original per-class + semantic verify")
    else:
        env["VIDEO_OBB_LOCATE_MODE"] = "closed_set"
        print("[LOCATE-MODE] closed-set multi-class primary (recommended)")
    print("[PIPELINE]", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)
    return exp


def colors_from_yaml(path: Path):
    d = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(c["label"]): tuple(int(x) for x in c.get("color_bgr", [0, 200, 255])) for c in d.get("classes", [])}


def draw_preview(image, shapes, colors):
    out = image.copy()
    for s in shapes:
        pts = np.asarray(s.get("points", []), dtype=np.float32)
        if pts.shape != (4, 2):
            continue
        label = str(s.get("label", ""))
        color = colors.get(label, (0, 200, 255))
        p = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [p], True, color, 2, cv2.LINE_AA)
        x, y = p[0, 0]
        cv2.putText(out, label, (int(x), max(18, int(y) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2, cv2.LINE_AA)
    return out


def filter_export(images, exp: Path, out: Path, targets, sku: Path, workers: int):
    src = exp / "obb_dataset"
    if not src.is_dir():
        raise RuntimeError(f"Missing OBB dataset: {src}")
    dataset = out / "dataset"
    preview = out / "preview"
    dataset.mkdir(parents=True, exist_ok=True)
    preview.mkdir(parents=True, exist_ok=True)
    target_set = set(targets)
    colors = colors_from_yaml(sku)
    counts = {x: 0 for x in targets}

    def one(row):
        idx, img_path = row
        js = src / f"frame_{idx:06d}.json"
        if not js.is_file():
            return {"missing": 1, "empty": 1, "counts": {}}
        data = json.loads(js.read_text(encoding="utf-8"))
        kept = [s for s in (data.get("shapes", []) or []) if str(s.get("label", "")) in target_set]
        data["shapes"] = kept
        data["imagePath"] = img_path.name
        data["imageData"] = None
        shutil.copy2(img_path, dataset / img_path.name)
        (dataset / f"{img_path.stem}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if frame is not None:
            cv2.imwrite(str(preview / f"{img_path.stem}_obb.jpg"), draw_preview(frame, kept, colors), [cv2.IMWRITE_JPEG_QUALITY, 92])
        cc = {}
        for s in kept:
            lab = str(s.get("label", "")); cc[lab] = cc.get(lab, 0) + 1
        return {"missing": 0, "empty": int(not kept), "counts": cc}

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        stats = list(ex.map(one, enumerate(images)))
    for st in stats:
        for k, v in st["counts"].items():
            counts[k] = counts.get(k, 0) + v
    summary = {
        "images": len(images),
        "targets": list(targets),
        "target_shape_counts": counts,
        "empty_images": sum(x["empty"] for x in stats),
        "missing_json": sum(x["missing"] for x in stats),
        "cpu_threads": workers,
        "internal_experiment": str(exp.resolve()),
        "dataset": str(dataset.resolve()),
        "preview": str(preview.resolve()),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[DONE]", json.dumps(summary, ensure_ascii=False))


def main():
    args = parse_args()
    args.cpu_threads = max(1, int(args.cpu_threads))
    cv2.setNumThreads(args.cpu_threads)
    inp = Path(args.input_dir).resolve()
    out = Path(args.output_dir).resolve()
    sku = Path(args.sku_config).resolve()
    out.mkdir(parents=True, exist_ok=True)

    images = list_images(inp)
    size = validate_images(images, args.cpu_threads)
    print(f"[INPUT] {len(images)} images {size[0]}x{size[1]} CPU_THREADS={args.cpu_threads}")
    print(f"[INPUT] first={images[0].name} last={images[-1].name}")

    work = out / "_temporal_work"
    work.mkdir(parents=True, exist_ok=True)
    if args.force:
        for name in ("sequence_links", "sequence_png"):
            shutil.rmtree(work / name, ignore_errors=True)
        carrier = work / "sequence_ffv1.mkv"
        if carrier.exists(): carrier.unlink()

    carrier, mapping = make_fast_carrier(images, work, args.fps, args.cpu_threads)
    (work / "frame_mapping.json").write_text(json.dumps({"fps": args.fps, "size": size, "frames": mapping}, ensure_ascii=False, indent=2), encoding="utf-8")
    exp = run_pipeline(args, carrier, work)
    filter_export(images, exp, out, args.targets, sku, args.cpu_threads)

    if not args.keep_carrier:
        shutil.rmtree(work / "sequence_links", ignore_errors=True)
        shutil.rmtree(work / "sequence_png", ignore_errors=True)
        if carrier.exists(): carrier.unlink()


if __name__ == "__main__":
    main()
