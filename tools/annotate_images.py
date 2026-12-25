#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Auto-annotate an image directory with LocateAnything + SAM3.

This is the image counterpart of ``run_pipeline.py``.  LocateAnything owns
semantic discovery (including the SKU YAML gates and optional tiled pass),
while SAM3 is used only as a geometry engine for each Locate box.  The output
uses the same LabelMe/X-AnyLabeling OBB JSON format as the video pipeline.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from video_obb_pipeline.annotation import (  # noqa: E402
    annotation_score,
    make_xany_rotation_shape,
    mask_to_rotation_box,
    write_xanylabeling_json,
)
from video_obb_pipeline.config import (  # noqa: E402
    DEFAULT_LOCATE_CHECKPOINT,
    DEFAULT_LOCATE_CONFIG,
    DEFAULT_PROJECT_ROOT,
    DEFAULT_SAM_CHECKPOINT,
    DEFAULT_XANY_SERVER_ROOT,
)
from video_obb_pipeline.geometry import expand_bbox, mask_bbox  # noqa: E402
from video_obb_pipeline.locate import (  # noqa: E402
    load_locate_worker,
    locate_batch_with_tiling,
)
from video_obb_pipeline.reference import draw_mask_and_box  # noqa: E402
from video_obb_pipeline.runtime import (  # noqa: E402
    _cuda_cleanup,
    _cuda_mem_line,
    resolve_locate_config,
    resolve_sam_checkpoint,
    setup_project_imports,
)
from video_obb_pipeline.sam3 import (  # noqa: E402
    _box_to_crop_cxcywh,
    _choose_box_prompt_mask,
    load_sam_image_tools,
)
from video_obb_pipeline.sku_config import (  # noqa: E402
    build_catalog_from_sku_config,
    class_pose_enabled,
    load_sku_config,
)
from video_obb_pipeline.visualization import configure_label_colors  # noqa: E402


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _discover_images(input_dir: Path) -> list[Path]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"图片目录不存在: {input_dir}")
    images = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(f"目录中没有图片文件: {input_dir}")
    return images


def _save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _load_images(paths: list[Path]):
    frames = []
    for path in paths:
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"无法读取图片: {path}")
        frames.append(frame)
    return frames


def _segment_detections(
    frames,
    locate_frames,
    project_root,
    checkpoint,
    output_dir: Path,
    resolution: int,
    crop_padding: float,
    confidence_threshold: float,
    min_box_coverage: float,
    fallback_to_box: bool,
):
    """Segment each Locate box independently and save uint16 instance masks."""
    build_model, Sam3Processor = load_sam_image_tools(project_root)
    checkpoint = resolve_sam_checkpoint(checkpoint)

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SAM3-IMAGE] loading image model on {device} ...")
    image_model = build_model(
        checkpoint_path=checkpoint,
        load_from_HF=False,
        device=device,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=False,
    )
    processor = Sam3Processor(
        image_model,
        resolution=int(resolution),
        device=device,
        confidence_threshold=float(confidence_threshold),
    )

    raw_dir = output_dir / "raw_masks"
    raw_dir.mkdir(parents=True, exist_ok=True)
    objects_by_frame = []

    try:
        amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device == "cuda" else torch.no_grad
        for fid, frame in enumerate(frames):
            height, width = frame.shape[:2]
            id_mask = np.zeros((height, width), dtype=np.uint16)
            objects = []
            for det_index, det in enumerate(locate_frames.get(fid, [])):
                crop_box = expand_bbox(det, width, height, crop_padding)
                x1, y1, x2, y2 = crop_box["x1"], crop_box["y1"], crop_box["x2"], crop_box["y2"]
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                geometric_box = _box_to_crop_cxcywh(det, crop_box)
                chosen = None
                sam_score = None
                source = "none"
                try:
                    from PIL import Image
                    with amp():
                        state = processor.set_image(Image.fromarray(crop_rgb))
                        result = processor.add_geometric_prompt(
                            box=geometric_box,
                            label=True,
                            state=state,
                        )
                    chosen, sam_score = _choose_box_prompt_mask(
                        result,
                        crop.shape[0],
                        crop.shape[1],
                        geometric_box,
                        min_box_coverage=min_box_coverage,
                    )
                except Exception as exc:
                    print(f"\n[SAM3-IMAGE] frame={fid} detection={det_index} failed: {exc}")

                full_mask = np.zeros((height, width), dtype=bool)
                if chosen is not None:
                    full_mask[y1:y2, x1:x2] = chosen
                    source = "sam3_box"
                elif fallback_to_box:
                    full_mask[int(det["y1"]):int(det["y2"]), int(det["x1"]):int(det["x2"])] = True
                    source = "locate_box_fallback"
                if not full_mask.any():
                    continue

                instance_value = det_index + 1
                id_mask[full_mask] = instance_value
                box = mask_bbox(full_mask)
                if box is None:
                    continue
                obj = dict(det)
                obj.update(
                    {
                        "track_id": det_index,
                        "raw_obj_id": det_index,
                        "raw_uid": f"image_{fid}_{det_index}",
                        "instance_value": instance_value,
                        "score": sam_score,
                        "mask_source": source,
                        **box,
                    }
                )
                objects.append(obj)
            cv2.imwrite(str(raw_dir / f"{fid:06d}.png"), id_mask)
            objects_by_frame.append(objects)
            print(
                f"\r[SAM3-IMAGE] {fid + 1:04d}/{len(frames):04d} "
                f"objects={len(objects):02d}", end="", flush=True
            )
            if device == "cuda" and (fid + 1) % 10 == 0:
                torch.cuda.empty_cache()
        print()
    finally:
        try:
            del processor
            del image_model
            _cuda_cleanup()
        except Exception:
            pass
    return objects_by_frame, raw_dir


def _export(
    paths,
    frames,
    objects_by_frame,
    output_dir: Path,
    class_config,
    profile_name: str,
):
    dataset_dir = output_dir / "obb_dataset"
    preview_dir = output_dir / "obb_preview"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    class_by_label = {cfg["label"]: cfg for cfg in class_config}
    all_frames = []
    counts = {cfg["label"]: 0 for cfg in class_config}
    total_shapes = 0

    for fid, (src, frame, objects) in enumerate(zip(paths, frames, objects_by_frame)):
        height, width = frame.shape[:2]
        preview = frame.copy()
        shapes = []
        detections = []
        for obj in objects:
            label = str(obj.get("label", ""))
            cfg = class_by_label.get(label)
            if cfg is None:
                continue
            mask_path = output_dir / "raw_masks" / f"{fid:06d}.png"
            ids = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            mask = ids == int(obj["instance_value"])
            rotation_box = mask_to_rotation_box(mask)
            if rotation_box is None:
                continue
            score_obj = dict(obj)
            score_obj["sam_score"] = obj.get("score")
            shape = make_xany_rotation_shape(
                class_label=label,
                rotation_box=rotation_box,
                track_id=int(obj["track_id"]),
                score=annotation_score(score_obj),
                face_rule="one_face",
            )
            shapes.append(shape)
            counts[label] = counts.get(label, 0) + 1
            preview = draw_mask_and_box(
                preview,
                mask,
                obj,
                {"label": label, "display": cfg["display"]},
                rotation_box=rotation_box,
                keypoints={},
                show_mask_overlay=False,
            )
            detections.append(
                {
                    "detection_id": int(obj["track_id"]),
                    "label": label,
                    "display": cfg["display"],
                    "bbox_xyxy": [obj["x1"], obj["y1"], obj["x2"], obj["y2"]],
                    "rotation": rotation_box,
                    "locate_source": obj.get("locate_source", "full"),
                    "mask_source": obj.get("mask_source"),
                    "locate_score": obj.get("locate_score"),
                    "sam_score": obj.get("score"),
                    "detection_gate": obj.get("detection_gate"),
                    "pose_enabled": bool(class_pose_enabled(cfg)),
                }
            )

        image_name = f"frame_{fid:06d}.jpg"
        json_name = f"frame_{fid:06d}.json"
        cv2.imwrite(str(dataset_dir / image_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(preview_dir / f"frame_{fid:06d}_obb.jpg"), preview, [cv2.IMWRITE_JPEG_QUALITY, 95])
        write_xanylabeling_json(
            json_file=str(dataset_dir / json_name),
            image_name=image_name,
            image_width=width,
            image_height=height,
            shapes=shapes,
            dataset_profile=profile_name,
            annotation_mode="obb",
        )
        total_shapes += len(shapes)
        all_frames.append(
            {
                "frame_id": fid,
                "source_image": str(src),
                "image": image_name,
                "json": json_name,
                "detections": detections,
            }
        )
        print(f"\r[EXPORT] {fid + 1:04d}/{len(paths):04d} shapes={len(shapes):02d}", end="", flush=True)
    print()
    return all_frames, counts, total_shapes


def main() -> None:
    parser = argparse.ArgumentParser(description="LocateAnything + SAM3 automatic image annotation")
    parser.add_argument("input_dir")
    parser.add_argument("--sku-config", required=True)
    parser.add_argument("-o", "--output", required=True, help="Output experiment directory")
    parser.add_argument("--project-root", default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--xany-server-root", default=DEFAULT_XANY_SERVER_ROOT)
    parser.add_argument("--locate-config", default=DEFAULT_LOCATE_CONFIG)
    parser.add_argument("--locate-checkpoint", default=DEFAULT_LOCATE_CHECKPOINT)
    parser.add_argument("--sam-checkpoint", default=DEFAULT_SAM_CHECKPOINT)
    parser.add_argument(
        "--det-batch-size",
        type=int,
        default=1,
        help="Number of full images per LocateAnything call. Use 1 for low VRAM.",
    )
    parser.add_argument(
        "--locate-tile-batch-size",
        type=int,
        default=None,
        help="Override YAML locate_tiling.batch_size; use 1 if tiled inference OOMs.",
    )
    parser.add_argument("--nms-iou", type=float, default=0.60)
    parser.add_argument("--semantic-verify-iou", type=float, default=0.35)
    parser.add_argument("--sam-resolution", type=int, default=1008)
    parser.add_argument("--sam-crop-padding", type=float, default=0.18)
    parser.add_argument("--sam-confidence", type=float, default=0.20)
    parser.add_argument("--sam-min-box-coverage", type=float, default=0.20)
    parser.add_argument("--no-box-fallback", action="store_true")
    parser.add_argument("--disable-semantic-verify", action="store_true")
    parser.add_argument(
        "--disable-locate-native-batch",
        action="store_true",
        help="Use the serial X-AnyLabeling LocateAnything backend if native batch OOMs.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    paths = _discover_images(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    profile = load_sku_config(args.sku_config)
    class_config = build_catalog_from_sku_config(profile)
    configure_label_colors(class_config)
    tile_config = profile.get("pipeline", {}).get("locate_tiling")
    if not isinstance(tile_config, dict):
        tile_config = None
    elif args.locate_tile_batch_size is not None:
        tile_config = copy.deepcopy(tile_config)
        tile_config["batch_size"] = max(1, int(args.locate_tile_batch_size))

    xany_root = Path(args.xany_server_root).expanduser().resolve()
    args.locate_config = resolve_locate_config(str(xany_root), args.locate_config)
    if not (xany_root / "app" / "models" / "locateanything.py").is_file():
        raise FileNotFoundError(f"LocateAnything backend not found under {xany_root}")
    setup_project_imports(args.project_root)

    frames = _load_images(paths)
    height, width = frames[0].shape[:2]
    if any(frame.shape[:2] != (height, width) for frame in frames):
        raise ValueError("图片尺寸不一致；请先统一全局视角图片尺寸")
    print(f"[INFO] images={len(paths)} size={width}x{height}")
    print(f"[INFO] profile={profile['name']} classes={len(class_config)}")
    print(f"[INFO] locate_tiling={tile_config}")

    manifest = {
        "mode": "image_auto_annotation",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_dir": str(input_dir),
        "images": [{"path": str(p), "sha256": _sha256_file(p)} for p in paths],
        "image_width": width,
        "image_height": height,
        "sku_config": profile["source_path"],
        "sku_config_sha256": profile["source_sha256"],
        "classes": class_config,
        "pipeline": {
            "semantic_detector": "LocateAnything-3B",
            "geometry_engine": "SAM3 image geometric box prompt",
            "locate_tiling": tile_config,
            "pose_enabled_classes": [cfg["label"] for cfg in class_config if class_pose_enabled(cfg)],
        },
    }
    _save_json(output_dir / "experiment_manifest.json", manifest)

    worker_cls = load_locate_worker(
        xany_server_root=str(xany_root),
        locate_config=args.locate_config,
    )
    print("[LOCATE] loading model ...")
    worker = worker_cls(
        args.locate_checkpoint,
        use_batch_runtime=not args.disable_locate_native_batch,
        attn="sdpa",
        vision_attn="sdpa",
        scheduler="pipeline",
        max_new_tokens=512,
        temperature=0.0,
    )
    try:
        # Keep the native LocateAnything request bounded.  Passing the whole
        # directory in one call makes the hybrid runtime retain all image
        # embeddings/logits at once and can exceed a 32-GiB card even though
        # each individual image is small.
        locate_results = [[] for _ in frames]
        det_batch_size = max(1, int(args.det_batch_size))
        for start in range(0, len(frames), det_batch_size):
            stop = min(len(frames), start + det_batch_size)
            batch_results = locate_batch_with_tiling(
                worker,
                frames[start:stop],
                class_config,
                float(args.nms_iou),
                semantic_verify=not args.disable_semantic_verify,
                semantic_verify_iou=float(args.semantic_verify_iou),
                tile_config=tile_config,
            )
            locate_results[start:stop] = batch_results
            print(
                f"[LOCATE] completed images {start + 1}-{stop}/{len(frames)}",
                flush=True,
            )
    finally:
        try:
            worker.shutdown()
        except Exception:
            pass
        _cuda_cleanup()
    _save_json(
        output_dir / "locate_results.json",
        {
            "profile": profile["name"],
            "frames": [
                {"frame_id": i, "source_image": str(paths[i]), "detections": dets}
                for i, dets in enumerate(locate_results)
            ],
        },
    )
    print(f"[LOCATE] detections={sum(len(x) for x in locate_results)}")

    objects_by_frame, _raw_dir = _segment_detections(
        frames,
        {i: dets for i, dets in enumerate(locate_results)},
        args.project_root,
        args.sam_checkpoint,
        output_dir,
        args.sam_resolution,
        args.sam_crop_padding,
        args.sam_confidence,
        args.sam_min_box_coverage,
        not args.no_box_fallback,
    )
    frames_json, counts, total_shapes = _export(
        paths, frames, objects_by_frame, output_dir, class_config, profile["name"]
    )
    result = {
        "mode": "image_auto_annotation",
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "width": width,
        "height": height,
        "dataset_profile": profile["name"],
        "classes": class_config,
        "frames": frames_json,
        "summary": {
            "image_count": len(paths),
            "locate_detection_count": sum(len(x) for x in locate_results),
            "exported_shape_count": total_shapes,
            "shape_count_by_class": counts,
            "empty_annotation_images": sum(1 for x in frames_json if not x["detections"]),
        },
    }
    _save_json(output_dir / "annotations.json", result)
    print(f"[DONE] output={output_dir}")
    print(f"[DONE] dataset={output_dir / 'obb_dataset'}")
    print(f"[DONE] shapes={total_shapes} by_class={counts}")


if __name__ == "__main__":
    main()
