#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sequentially annotate every video in a directory and build one dataset root.

Workflow per input clip:
  raw video -> 10 FPS normalized MP4 -> run_pipeline.py -> merge OBB frames

The important property for the SKU collection workflow is that the user runs
this script once; videos are processed one after another and all exported frame
pairs are renamed with a video prefix so they can coexist in a single dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from video_obb_pipeline.sku_config import load_sku_config  # noqa: E402

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def _safe_name(text: str) -> str:
    text = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(text).strip())
    return text.strip("._-") or "video"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_videos(input_dir: Path) -> List[Path]:
    input_dir = input_dir.expanduser().resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"视频目录不存在: {input_dir}")
    videos = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise FileNotFoundError(f"目录中没有视频文件: {input_dir}")
    return videos


def select_videos(videos: Sequence[Path], only_video: Optional[str]) -> List[Path]:
    """Select exactly one raw clip by path, filename, or stem for trial runs."""
    if not only_video:
        return list(videos)

    selector = str(only_video).strip()
    if not selector:
        return list(videos)

    candidate = Path(selector).expanduser()
    resolved = candidate.resolve() if candidate.exists() else None
    matches: List[Path] = []
    for video in videos:
        if resolved is not None and video.resolve() == resolved:
            matches.append(video)
            continue
        if selector == video.name or selector == video.stem:
            matches.append(video)

    # Also allow a relative path such as raw_videos/soda_green_001.mp4.
    if not matches:
        selector_name = candidate.name
        matches = [v for v in videos if v.name == selector_name]

    if not matches:
        available = ", ".join(v.name for v in videos)
        raise FileNotFoundError(
            f"--only-video 未匹配到视频: {selector!r}. 可选: {available}"
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"--only-video 匹配到多个视频: {selector!r}: "
            + ", ".join(v.name for v in matches)
        )
    return [matches[0]]


def inspect_video(path: Path) -> Dict[str, float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    duration = (frames / fps) if fps > 0 else 0.0
    return {
        "fps": fps,
        "frames": frames,
        "width": width,
        "height": height,
        "duration": duration,
    }


def convert_video_to_fps(
    src: Path,
    dst: Path,
    target_fps: float = 10.0,
    force: bool = False,
) -> Dict[str, float]:
    """Decode sequentially and select frames by timestamps; no ffmpeg required."""

    src = src.expanduser().resolve()
    dst = dst.expanduser().resolve()
    meta_path = dst.with_suffix(dst.suffix + ".meta.json")
    src_stat = src.stat()

    if not force and dst.is_file() and meta_path.is_file():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                old.get("source_path") == str(src)
                and int(old.get("source_size", -1)) == int(src_stat.st_size)
                and int(old.get("source_mtime_ns", -1)) == int(src_stat.st_mtime_ns)
                and abs(float(old.get("target_fps", 0.0)) - float(target_fps)) < 1e-6
            ):
                info = inspect_video(dst)
                if info["frames"] > 0 and abs(info["fps"] - target_fps) < 0.25:
                    print(f"[10FPS] 已存在，跳过转换: {dst.name}")
                    return info
        except Exception:
            pass

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开源视频: {src}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if src_fps <= 0:
        cap.release()
        raise RuntimeError(f"无法读取源 FPS: {src}")
    if src_fps + 1e-6 < target_fps:
        cap.release()
        raise ValueError(
            f"源视频 FPS={src_fps:.3f} 低于目标 {target_fps:.3f}，"
            "当前工作流不通过复制帧伪造 10 FPS。"
        )
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"无法读取视频分辨率: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(dst.stem + ".tmp" + dst.suffix)
    tmp_dst.unlink(missing_ok=True)
    writer = cv2.VideoWriter(
        str(tmp_dst),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(target_fps),
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"无法创建 10FPS 视频: {tmp_dst}")

    frame_index = 0
    written = 0
    next_t = 0.0
    step = 1.0 / float(target_fps)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frame_index / src_fps
            if t + 1e-9 >= next_t:
                writer.write(frame)
                written += 1
                next_t += step
            frame_index += 1
    finally:
        cap.release()
        writer.release()

    if written <= 0:
        tmp_dst.unlink(missing_ok=True)
        raise RuntimeError(f"10FPS 转换没有输出任何帧: {src}")

    os.replace(tmp_dst, dst)
    info = inspect_video(dst)
    meta = {
        "source_path": str(src),
        "source_size": int(src_stat.st_size),
        "source_mtime_ns": int(src_stat.st_mtime_ns),
        "source_fps": float(src_fps),
        "source_frames": int(frame_index),
        "target_fps": float(target_fps),
        "output_frames": int(written),
        "width": int(width),
        "height": int(height),
        "output_path": str(dst),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[10FPS] {src.name}: {src_fps:.2f} FPS / {frame_index} 帧 -> "
        f"{target_fps:.2f} FPS / {written} 帧"
    )
    return info


def _experiment_complete(experiment_dir: Path, video_stem: str) -> bool:
    marker = experiment_dir / ".batch_complete.json"
    ann = experiment_dir / "annotations" / f"{video_stem}_annotation_spec_shape_kp.json"
    obb = experiment_dir / "obb_dataset"
    return marker.is_file() and ann.is_file() and obb.is_dir() and any(obb.glob("frame_*.json"))


def build_pipeline_command(
    video: Path,
    sku_config: Path,
    output_root: Path,
    experiment_name: str,
    det_every: int,
    det_batch_size: int,
    extra: Sequence[str],
    project_root: Optional[str] = None,
    xany_server_root: Optional[str] = None,
    locate_checkpoint: Optional[str] = None,
    sam_checkpoint: Optional[str] = None,
) -> List[str]:
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "run_pipeline.py"),
        str(video),
        "--output-root",
        str(output_root),
        "--experiment-name",
        experiment_name,
        "--sku-config",
        str(sku_config),
        "--det-every",
        str(int(det_every)),
        "--det-batch-size",
        str(int(det_batch_size)),
        "--disable-viewpoint-trigger",
        "--nms-iou",
        "0.65",
        "--label-iou",
        "0.30",
        "--semantic-verify-iou",
        "0.35",
    ]
    if project_root:
        cmd += ["--project-root", str(project_root)]
    if xany_server_root:
        cmd += ["--xany-server-root", str(xany_server_root)]
    if locate_checkpoint:
        cmd += ["--locate-checkpoint", str(locate_checkpoint)]
    if sam_checkpoint:
        cmd += ["--sam-checkpoint", str(sam_checkpoint)]
    cmd += list(extra)
    return cmd


def _rewrite_labelme_image_path(src_json: Path, dst_json: Path, new_image_name: str) -> Dict:
    data = json.loads(src_json.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data["imagePath"] = new_image_name
        # Keep X-AnyLabeling/LabelMe JSON light and portable. Existing exporter
        # normally writes imageData=None; if another version embeds bytes, drop it.
        if "imageData" in data:
            data["imageData"] = None
    dst_json.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def _copy_dataset_pairs(
    src_dir: Path,
    dst_dir: Path,
    prefix: str,
) -> Tuple[int, int, List[Dict]]:
    """Copy image/json pairs with a prefix. Returns frames, shape count, index."""

    dst_dir.mkdir(parents=True, exist_ok=True)
    frames = 0
    shapes = 0
    index: List[Dict] = []

    for src_json in sorted(src_dir.glob("frame_*.json")):
        src_image = src_json.with_suffix(".jpg")
        if not src_image.is_file():
            raise FileNotFoundError(f"缺少标注对应图片: {src_image}")
        new_stem = f"{prefix}_{src_json.stem}"
        dst_image = dst_dir / f"{new_stem}.jpg"
        dst_json = dst_dir / f"{new_stem}.json"
        shutil.copy2(src_image, dst_image)
        data = _rewrite_labelme_image_path(src_json, dst_json, dst_image.name)
        shape_count = len(data.get("shapes", [])) if isinstance(data, dict) else 0
        frames += 1
        shapes += shape_count
        index.append(
            {
                "sample_id": new_stem,
                "image": dst_image.name,
                "annotation": dst_json.name,
                "shape_count": int(shape_count),
            }
        )

    return frames, shapes, index


def build_combined_dataset(
    videos: Sequence[Path],
    processed_dir: Path,
    runs_root: Path,
    dataset_root: Path,
    sku_config: Path,
    profile_name: str,
    target_fps: float,
) -> Dict:
    parent = dataset_root.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix=f".{dataset_root.name}.tmp-", dir=str(parent)))
    profile = load_sku_config(str(sku_config))
    pose_enabled = any(bool(x.get("pose_enabled")) for x in profile.get("classes", []))

    obb_out = tmp_root / "obb_dataset"
    pose_out = tmp_root / "pose_dataset" if pose_enabled else None
    metadata_dir = tmp_root / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)

    video_records: List[Dict] = []
    merged_frames: List[Dict] = []
    total_obb_shapes = 0
    total_pose_shapes = 0
    total_obb_frames = 0
    total_pose_frames = 0

    try:
        shutil.copy2(sku_config, tmp_root / "sku_config.yaml")

        for raw_video in videos:
            stem = _safe_name(raw_video.stem)
            processed_video = processed_dir / f"{stem}_10fps.mp4"
            exp_name = f"{profile_name}__{stem}"
            exp_dir = runs_root / exp_name
            if not _experiment_complete(exp_dir, processed_video.stem):
                raise RuntimeError(
                    f"实验未完成，不能合并: {exp_dir}. 请先完成/恢复 batch 标注。"
                )

            obb_src = exp_dir / "obb_dataset"
            pose_src = exp_dir / "pose_dataset"
            ann_path = (
                exp_dir
                / "annotations"
                / f"{processed_video.stem}_annotation_spec_shape_kp.json"
            )
            ann_data = json.loads(ann_path.read_text(encoding="utf-8"))

            obb_frames, obb_shapes, obb_index = _copy_dataset_pairs(
                obb_src, obb_out, prefix=stem
            )
            pose_frames = 0
            pose_shapes = 0
            pose_index: List[Dict] = []
            if pose_enabled and pose_out is not None and pose_src.is_dir():
                pose_frames, pose_shapes, pose_index = _copy_dataset_pairs(
                    pose_src, pose_out, prefix=stem
                )

            frame_map = {
                int(item.get("frame_id", -1)): item
                for item in ann_data.get("frames", [])
                if isinstance(item, dict)
            }
            for i, item in enumerate(obb_index):
                # Exporter uses frame_000000 naming in increasing frame order.
                m = re.search(r"frame_(\d+)$", item["sample_id"])
                fid = int(m.group(1)) if m else i
                frame_record = {
                    "sample_id": item["sample_id"],
                    "source_video": raw_video.name,
                    "processed_video": processed_video.name,
                    "frame_id": fid,
                    "time_seconds": fid / float(target_fps),
                    "obb_image": f"obb_dataset/{item['image']}",
                    "obb_annotation": f"obb_dataset/{item['annotation']}",
                    "detections": frame_map.get(fid, {}).get("detections", []),
                }
                if pose_enabled:
                    frame_record["pose_image"] = (
                        f"pose_dataset/{pose_index[i]['image']}"
                        if i < len(pose_index) else None
                    )
                    frame_record["pose_annotation"] = (
                        f"pose_dataset/{pose_index[i]['annotation']}"
                        if i < len(pose_index) else None
                    )
                merged_frames.append(frame_record)

            total_obb_frames += obb_frames
            total_pose_frames += pose_frames
            total_obb_shapes += obb_shapes
            total_pose_shapes += pose_shapes
            video_record = {
                "source_video": raw_video.name,
                "source_sha256": _sha256_file(raw_video),
                "processed_video": processed_video.name,
                "processed_sha256": _sha256_file(processed_video),
                "experiment": exp_name,
                "obb_frames": obb_frames,
                "obb_shapes": obb_shapes,
            }
            if pose_enabled:
                video_record["pose_frames"] = pose_frames
                video_record["pose_shapes"] = pose_shapes
            video_records.append(video_record)

        all_annotations = {
            "schema_version": 1,
            "profile": profile_name,
            "target_fps": float(target_fps),
            "frame_count": len(merged_frames),
            "frames": merged_frames,
        }
        (tmp_root / "all_annotations.json").write_text(
            json.dumps(all_annotations, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        manifest = {
            "schema_version": 1,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "profile": profile_name,
            "sku_config": "sku_config.yaml",
            "target_fps": float(target_fps),
            "source_video_count": len(video_records),
            "obb_frame_count": int(total_obb_frames),
            "obb_shape_count": int(total_obb_shapes),
            "videos": video_records,
            "layout": {
                "obb_dataset": "OBB JPG/JSON pairs; X-AnyLabeling compatible",
                "all_annotations.json": "cross-video consolidated annotation index",
            },
        }
        if pose_enabled:
            manifest["pose_frame_count"] = int(total_pose_frames)
            manifest["pose_shape_count"] = int(total_pose_shapes)
            manifest["layout"]["pose_dataset"] = "OBB + 4-point Pose JPG/JSON pairs"
        (tmp_root / "dataset_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if dataset_root.exists():
            shutil.rmtree(dataset_root)
        os.replace(tmp_root, dataset_root)
        print(f"[MERGE] 最终数据集: {dataset_root}")
        if pose_enabled:
            print(
                f"[MERGE] OBB={total_obb_frames} 帧/{total_obb_shapes} shapes  "
                f"Pose={total_pose_frames} 帧/{total_pose_shapes} shapes"
            )
        else:
            print(f"[MERGE] OBB={total_obb_frames} 帧/{total_obb_shapes} shapes; Pose disabled")
        return manifest
    except Exception:
        shutil.rmtree(tmp_root, ignore_errors=True)
        raise


def run_batch(args: argparse.Namespace) -> Dict:
    input_dir = Path(args.input_dir).expanduser().resolve()
    videos = discover_videos(input_dir)
    videos = select_videos(videos, getattr(args, "only_video", None))
    sku_config = Path(args.sku_config).expanduser().resolve()
    profile = load_sku_config(str(sku_config))
    profile_name = _safe_name(profile["name"])

    data_root = (
        Path(args.data_root).expanduser().resolve()
        if args.data_root
        else input_dir.parent.resolve()
    )
    processed_dir = (
        Path(args.processed_dir).expanduser().resolve()
        if args.processed_dir
        else data_root / "videos_10fps"
    )
    runs_root = (
        Path(args.runs_root).expanduser().resolve()
        if args.runs_root
        else data_root / "runs"
    )
    dataset_root = (
        Path(args.dataset_root).expanduser().resolve()
        if args.dataset_root
        else data_root / "dataset"
    )
    processed_dir.mkdir(parents=True, exist_ok=True)
    runs_root.mkdir(parents=True, exist_ok=True)

    print(f"[BATCH] SKU profile : {profile['name']}")
    print(f"[BATCH] SKU classes : {[x['label'] for x in profile['classes']]}")
    print(f"[BATCH] raw videos  : {input_dir}")
    print(f"[BATCH] 10FPS videos: {processed_dir}")
    print(f"[BATCH] runs        : {runs_root}")
    print(f"[BATCH] dataset     : {dataset_root}")
    print(f"[BATCH] videos      : {len(videos)}")

    batch_state = {
        "schema_version": 1,
        "profile": profile["name"],
        "target_fps": float(args.target_fps),
        "items": [],
    }
    state_path = data_root / "batch_state.json"

    for idx, raw_video in enumerate(videos, start=1):
        stem = _safe_name(raw_video.stem)
        processed_video = processed_dir / f"{stem}_10fps.mp4"
        exp_name = f"{profile_name}__{stem}"
        exp_dir = runs_root / exp_name

        print("\n" + "=" * 78)
        print(f"[BATCH] {idx}/{len(videos)}  {raw_video.name}")
        print("=" * 78)

        convert_video_to_fps(
            raw_video,
            processed_video,
            target_fps=float(args.target_fps),
            force=bool(args.force_preprocess),
        )

        status = {
            "source_video": str(raw_video),
            "processed_video": str(processed_video),
            "experiment": exp_name,
            "status": "pending",
        }
        batch_state["items"].append(status)
        state_path.write_text(json.dumps(batch_state, ensure_ascii=False, indent=2), encoding="utf-8")

        if _experiment_complete(exp_dir, processed_video.stem) and not args.force_pipeline:
            print(f"[BATCH] 已完成，跳过 Pipeline: {exp_name}")
            status["status"] = "complete_cached"
            state_path.write_text(json.dumps(batch_state, ensure_ascii=False, indent=2), encoding="utf-8")
            continue

        cmd = build_pipeline_command(
            video=processed_video,
            sku_config=sku_config,
            output_root=runs_root,
            experiment_name=exp_name,
            det_every=int(args.det_every),
            det_batch_size=int(args.det_batch_size),
            extra=args.pipeline_extra,
            project_root=args.project_root,
            xany_server_root=args.xany_server_root,
            locate_checkpoint=args.locate_checkpoint,
            sam_checkpoint=args.sam_checkpoint,
        )
        print("[BATCH] Pipeline command:")
        print("  " + " ".join(shlex_quote(x) for x in cmd))

        if args.dry_run:
            status["status"] = "dry_run"
            state_path.write_text(json.dumps(batch_state, ensure_ascii=False, indent=2), encoding="utf-8")
            continue

        try:
            subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
        except subprocess.CalledProcessError as exc:
            status["status"] = "failed"
            status["returncode"] = int(exc.returncode)
            state_path.write_text(json.dumps(batch_state, ensure_ascii=False, indent=2), encoding="utf-8")
            if args.continue_on_error:
                print(f"[ERROR] {raw_video.name} 标注失败，继续下一个视频")
                continue
            raise

        ann_path = (
            exp_dir
            / "annotations"
            / f"{processed_video.stem}_annotation_spec_shape_kp.json"
        )
        marker = {
            "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "source_video": str(raw_video),
            "processed_video": str(processed_video),
            "annotation_json": str(ann_path),
        }
        (exp_dir / ".batch_complete.json").write_text(
            json.dumps(marker, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        status["status"] = "complete"
        state_path.write_text(json.dumps(batch_state, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.dry_run:
        print("[DONE] dry-run 完成；未执行模型，也未构建最终数据集。")
        return batch_state

    failed = [x for x in batch_state["items"] if x.get("status") == "failed"]
    if failed:
        raise RuntimeError(
            f"有 {len(failed)} 个视频失败。为避免生成不完整训练集，未执行最终合并。"
        )

    manifest = build_combined_dataset(
        videos=videos,
        processed_dir=processed_dir,
        runs_root=runs_root,
        dataset_root=dataset_root,
        sku_config=sku_config,
        profile_name=profile_name,
        target_fps=float(args.target_fps),
    )
    batch_state["final_dataset"] = str(dataset_root)
    batch_state["dataset_manifest"] = manifest
    state_path.write_text(json.dumps(batch_state, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[DONE] 全部视频已顺序处理并合并。")
    return batch_state


def shlex_quote(text: str) -> str:
    # POSIX shell display only; subprocess receives argv directly.
    import shlex

    return shlex.quote(str(text))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="批量把目录内视频统一为 10FPS 并逐个运行 LocateAnything+SAM3 自动标注"
    )
    parser.add_argument("--input-dir", required=True, help="原始视频目录")
    parser.add_argument("--sku-config", required=True, help="SKU YAML")
    parser.add_argument(
        "--only-video",
        default=None,
        help=(
            "仅处理一个视频，可填写文件名、stem 或完整路径；"
            "不填写时处理 input-dir 内全部视频"
        ),
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="整个采集任务的数据根目录；默认取 input-dir 的上一级",
    )
    parser.add_argument("--processed-dir", default=None)
    parser.add_argument("--runs-root", default=None)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--target-fps", type=float, default=10.0)
    parser.add_argument(
        "--det-every",
        type=int,
        default=10,
        help="在 10FPS 视频上默认每 10 帧做一次 LocateAnything，即约每秒一次",
    )
    parser.add_argument("--det-batch-size", type=int, default=4)
    parser.add_argument("--force-preprocess", action="store_true")
    parser.add_argument("--force-pipeline", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")

    # Optional overrides for machines whose local model layout differs from the
    # defaults already defined by run_pipeline.py.
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--xany-server-root", default=None)
    parser.add_argument("--locate-checkpoint", default=None)
    parser.add_argument("--sam-checkpoint", default=None)
    parser.add_argument(
        "--pipeline-extra",
        nargs=argparse.REMAINDER,
        default=[],
        help=(
            "追加传给 run_pipeline.py 的参数。必须放在命令最后，例如 "
            "--pipeline-extra --min-free-vram-gb 4"
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.target_fps <= 0:
        raise ValueError("--target-fps must be > 0")
    if args.det_every < 1:
        raise ValueError("--det-every must be >= 1")
    run_batch(args)


if __name__ == "__main__":
    main()
