#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Capture fixed-duration RGB clips from an Intel RealSense D435.

The annotation pipeline only needs RGB video. This tool records the D435 color
stream directly to MP4 and intentionally does not save depth frames.

A live OpenCV preview window is enabled by default:
  * READY: SPACE / ENTER starts the next 10-second clip.
  * READY: Q / ESC ends the capture session.
  * REC: Q / ESC lets the current clip finish, then ends the session.

The preview overlay is never written into the saved MP4. A single camera
session is kept open across clips so auto exposure / white balance do not
restart before every recording.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


WINDOW_NAME = "D435 soda_green Capture"
START_KEYS = {10, 13, 32}  # LF, Enter, Space
QUIT_KEYS = {27, ord("q"), ord("Q")}  # ESC, q, Q


def _safe_name(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"[^0-9A-Za-z_.-]+", "_", text)
    return text.strip("._-") or "sku"


def _next_clip_index(output_dir: Path, sku_name: str) -> int:
    pattern = re.compile(rf"^{re.escape(sku_name)}_(\d+)\.mp4$", re.IGNORECASE)
    best = 0
    for path in output_dir.glob(f"{sku_name}_*.mp4"):
        m = pattern.match(path.name)
        if m:
            best = max(best, int(m.group(1)))
    return best + 1


def _load_manifest(path: Path) -> Dict:
    if not path.is_file():
        return {"schema_version": 1, "clips": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"schema_version": 1, "clips": []}
    if not isinstance(data, dict):
        data = {"schema_version": 1, "clips": []}
    if not isinstance(data.get("clips"), list):
        data["clips"] = []
    return data


def _write_manifest(path: Path, data: Dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _device_info(profile, rs) -> Dict[str, Optional[str]]:
    device = profile.get_device()
    keys = {
        "name": rs.camera_info.name,
        "serial_number": rs.camera_info.serial_number,
        "firmware_version": rs.camera_info.firmware_version,
        "product_line": rs.camera_info.product_line,
    }
    out: Dict[str, Optional[str]] = {}
    for name, key in keys.items():
        try:
            out[name] = device.get_info(key) if device.supports(key) else None
        except Exception:
            out[name] = None
    return out


def _get_color_image(pipeline) -> np.ndarray:
    """Wait for the next valid D435 RGB frame and return BGR uint8 image."""
    while True:
        frames = pipeline.wait_for_frames()
        color = frames.get_color_frame()
        if color:
            return np.asanyarray(color.get_data())


def _fit_preview_size(width: int, height: int, preview_width: int) -> Tuple[int, int]:
    if preview_width <= 0 or width <= 0 or height <= 0:
        return max(1, width), max(1, height)
    preview_height = max(1, int(round(preview_width * height / float(width))))
    return int(preview_width), preview_height


def _open_preview(width: int, height: int, preview_width: int) -> bool:
    """Create a resizable OpenCV preview window.

    Returns False if the local OpenCV build cannot create GUI windows. The
    caller can then fall back to terminal-only capture instead of failing.
    """
    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        w, h = _fit_preview_size(width, height, preview_width)
        cv2.resizeWindow(WINDOW_NAME, w, h)
        return True
    except cv2.error as exc:
        print(f"[WARN] 无法创建实时预览窗口，将回退到终端模式: {exc}", file=sys.stderr)
        return False


def _draw_preview(
    image: np.ndarray,
    *,
    sku_name: str,
    clip_pos: int,
    clip_count: int,
    state: str,
    elapsed: float = 0.0,
    duration: float = 10.0,
    countdown: Optional[float] = None,
    stop_after_clip: bool = False,
) -> np.ndarray:
    """Draw UI on a copy. Saved video frames remain untouched."""
    canvas = image.copy()
    h, w = canvas.shape[:2]

    # Dark translucent header makes text readable without changing saved data.
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, min(h, 128)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0, canvas)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        canvas,
        f"SKU: {sku_name}    Clip: {clip_pos}/{clip_count}",
        (22, 34),
        font,
        0.78,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if state == "WARMUP":
        status = "LIVE | Camera warmup..."
        help_text = "Please wait"
    elif state == "READY":
        status = "LIVE | READY"
        help_text = "SPACE / ENTER: record 10s    Q / ESC: finish"
    elif state == "COUNTDOWN":
        remain = max(0.0, float(countdown or 0.0))
        status = f"LIVE | Next clip in {remain:0.1f}s"
        help_text = "Q / ESC: finish"
    else:
        remaining = max(0.0, float(duration) - float(elapsed))
        status = f"REC  {elapsed:0.1f}/{duration:0.1f}s    remaining {remaining:0.1f}s"
        help_text = "Q / ESC: finish current clip, then exit"
        if stop_after_clip:
            help_text = "Exit requested - current 10s clip will finish first"

    status_color = (0, 0, 255) if state == "REC" else (255, 255, 255)
    cv2.putText(canvas, status, (22, 70), font, 0.78, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, help_text, (22, 105), font, 0.58, (230, 230, 230), 1, cv2.LINE_AA)

    if state == "REC":
        progress = 0.0 if duration <= 0 else min(1.0, max(0.0, elapsed / duration))
        x0, y0 = 22, max(145, h - 38)
        x1 = max(x0 + 1, w - 22)
        cv2.rectangle(canvas, (x0, y0), (x1, y0 + 14), (220, 220, 220), 1)
        fill_x = x0 + int((x1 - x0) * progress)
        if fill_x > x0:
            cv2.rectangle(canvas, (x0, y0), (fill_x, y0 + 14), (0, 0, 255), -1)

    return canvas


def _show_preview(frame: np.ndarray) -> int:
    """Display one preview frame and return normalized key code or -1."""
    try:
        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(1)
        if key >= 0:
            key &= 0xFF
        try:
            visible = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE)
            if visible < 1:
                return 27
        except cv2.error:
            pass
        return key
    except cv2.error:
        return -1


def _wait_for_interactive_start(
    pipeline,
    *,
    sku_name: str,
    clip_pos: int,
    clip_count: int,
    duration: float,
    preview_enabled: bool,
) -> bool:
    """Return True to start next clip, False to end the session."""
    if not preview_enabled:
        answer = input(
            f"\n[D435] 第 {clip_pos}/{clip_count} 段，按 Enter 开始录制 {duration:g} 秒，输入 q 结束采集: "
        ).strip().lower()
        return answer not in {"q", "quit", "exit"}

    print(
        f"\n[D435] 第 {clip_pos}/{clip_count} 段已进入实时预览："
        f"按 Space/Enter 开始录制 {duration:g}s；Q/Esc 结束。"
    )
    while True:
        image = _get_color_image(pipeline)
        shown = _draw_preview(
            image,
            sku_name=sku_name,
            clip_pos=clip_pos,
            clip_count=clip_count,
            state="READY",
            duration=duration,
        )
        key = _show_preview(shown)
        if key in START_KEYS:
            return True
        if key in QUIT_KEYS:
            return False


def _live_interval(
    pipeline,
    *,
    seconds: float,
    sku_name: str,
    clip_pos: int,
    clip_count: int,
    duration: float,
    preview_enabled: bool,
) -> bool:
    """Keep preview alive during auto-start interval. Return False on quit."""
    if seconds <= 0:
        return True
    if not preview_enabled:
        time.sleep(seconds)
        return True

    deadline = time.monotonic() + float(seconds)
    while True:
        remain = deadline - time.monotonic()
        if remain <= 0:
            return True
        image = _get_color_image(pipeline)
        shown = _draw_preview(
            image,
            sku_name=sku_name,
            clip_pos=clip_pos,
            clip_count=clip_count,
            state="COUNTDOWN",
            duration=duration,
            countdown=remain,
        )
        key = _show_preview(shown)
        if key in QUIT_KEYS:
            return False


def capture_clips(
    output_dir: Path,
    sku_name: str = "soda_green",
    count: int = 7,
    duration: float = 10.0,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    warmup_frames: int = 45,
    serial: Optional[str] = None,
    auto_start: bool = False,
    interval: float = 2.0,
    jpeg_preview: bool = False,
    preview: bool = True,
    preview_width: int = 960,
) -> List[Path]:
    """Capture ``count`` MP4 clips and return paths recorded this session."""

    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise RuntimeError(
            "未安装 pyrealsense2。请先执行: python -m pip install pyrealsense2"
        ) from exc

    if count < 1:
        raise ValueError("count must be >= 1")
    if duration <= 0:
        raise ValueError("duration must be > 0")
    if width < 1 or height < 1 or fps < 1:
        raise ValueError("width/height/fps must be positive")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    sku_name = _safe_name(sku_name)

    manifest_path = output_dir / "capture_manifest.json"
    manifest = _load_manifest(manifest_path)
    manifest.update(
        {
            "sku": sku_name,
            "capture_stream": "Intel RealSense color RGB only",
            "nominal_duration_seconds": float(duration),
            "width": int(width),
            "height": int(height),
            "fps": int(fps),
            "live_preview": bool(preview),
        }
    )

    pipeline = rs.pipeline()
    config = rs.config()
    if serial:
        config.enable_device(str(serial))
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

    print("[D435] 正在启动相机...")
    profile = pipeline.start(config)
    info = _device_info(profile, rs)
    manifest["device"] = info
    print(
        "[D435] 设备: "
        f"{info.get('name') or 'unknown'}  serial={info.get('serial_number') or 'unknown'}"
    )
    print(f"[D435] RGB: {width}x{height} @ {fps} FPS")

    preview_enabled = bool(preview)
    if preview_enabled:
        preview_enabled = _open_preview(width, height, preview_width)
        if preview_enabled:
            print("[D435] 实时窗口已开启。预览画面上的文字不会写入视频。")

    recorded: List[Path] = []
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    target_frames = max(1, int(round(float(duration) * int(fps))))
    stop_session = False

    try:
        # Keep the camera running before the first saved frame so exposure and
        # white balance have time to settle. Preview the warmup as well.
        print(f"[D435] 预热 {warmup_frames} 帧...")
        for warm_i in range(max(0, int(warmup_frames))):
            image = _get_color_image(pipeline)
            if preview_enabled:
                shown = _draw_preview(
                    image,
                    sku_name=sku_name,
                    clip_pos=1,
                    clip_count=count,
                    state="WARMUP",
                    duration=duration,
                )
                key = _show_preview(shown)
                if key in QUIT_KEYS:
                    stop_session = True
                    break

        next_index = _next_clip_index(output_dir, sku_name)

        for local_i in range(count):
            if stop_session:
                break

            clip_pos = local_i + 1
            clip_index = next_index + local_i

            if auto_start:
                if local_i > 0:
                    print(f"[D435] 等待 {interval:.1f}s 后开始下一段...")
                    if not _live_interval(
                        pipeline,
                        seconds=interval,
                        sku_name=sku_name,
                        clip_pos=clip_pos,
                        clip_count=count,
                        duration=duration,
                        preview_enabled=preview_enabled,
                    ):
                        break
            else:
                if not _wait_for_interactive_start(
                    pipeline,
                    sku_name=sku_name,
                    clip_pos=clip_pos,
                    clip_count=count,
                    duration=duration,
                    preview_enabled=preview_enabled,
                ):
                    break

            out_path = output_dir / f"{sku_name}_{clip_index:03d}.mp4"
            writer = cv2.VideoWriter(
                str(out_path),
                fourcc,
                float(fps),
                (int(width), int(height)),
            )
            if not writer.isOpened():
                raise RuntimeError(f"无法创建视频文件: {out_path}")

            print(f"[D435] REC -> {out_path.name}")
            started = time.time()
            actual_frames = 0
            last_reported_second = -1
            stop_after_clip = False
            first_frame_for_jpeg: Optional[np.ndarray] = None

            try:
                for _ in range(target_frames):
                    image = _get_color_image(pipeline)
                    if first_frame_for_jpeg is None:
                        first_frame_for_jpeg = image.copy()

                    writer.write(image)
                    actual_frames += 1
                    elapsed = actual_frames / float(fps)

                    if preview_enabled:
                        shown = _draw_preview(
                            image,
                            sku_name=sku_name,
                            clip_pos=clip_pos,
                            clip_count=count,
                            state="REC",
                            elapsed=elapsed,
                            duration=duration,
                            stop_after_clip=stop_after_clip,
                        )
                        key = _show_preview(shown)
                        if key in QUIT_KEYS and not stop_after_clip:
                            stop_after_clip = True
                            print("\n[D435] 已请求结束：当前 10 秒视频录完后退出。")

                    sec = int(math.floor(elapsed))
                    if sec != last_reported_second and sec <= int(math.ceil(duration)):
                        last_reported_second = sec
                        print(
                            f"\r[D435] {min(duration, elapsed):5.1f}/{duration:.1f}s",
                            end="",
                            flush=True,
                        )
            finally:
                writer.release()
            print()

            if actual_frames == 0:
                out_path.unlink(missing_ok=True)
                raise RuntimeError("D435 未返回有效 RGB 帧")

            ended = time.time()
            clip_record = {
                "file": out_path.name,
                "absolute_path": str(out_path),
                "clip_index": int(clip_index),
                "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "nominal_duration_seconds": float(duration),
                "nominal_fps": int(fps),
                "frames_written": int(actual_frames),
                "wall_time_seconds": float(ended - started),
            }
            manifest["clips"].append(clip_record)
            _write_manifest(manifest_path, manifest)
            recorded.append(out_path)
            print(
                f"[D435] 完成 {out_path.name}: frames={actual_frames} "
                f"nominal={actual_frames / float(fps):.2f}s"
            )

            if jpeg_preview and first_frame_for_jpeg is not None:
                cv2.imwrite(str(out_path.with_suffix(".preview.jpg")), first_frame_for_jpeg)

            if stop_after_clip:
                stop_session = True

    finally:
        pipeline.stop()
        if preview_enabled:
            try:
                cv2.destroyWindow(WINDOW_NAME)
                cv2.waitKey(1)
            except cv2.error:
                pass
        print("[D435] 相机已关闭")

    return recorded


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="使用 Intel RealSense D435 连续采集固定 10 秒 RGB MP4 视频（默认实时预览）"
    )
    parser.add_argument(
        "--output-dir",
        default="data/soda_green/raw_videos",
        help="原始视频输出目录",
    )
    parser.add_argument("--sku-name", default="soda_green")
    parser.add_argument("--count", type=int, default=7, help="计划采集段数，默认 7")
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="每段录制秒数，当前 soda_green 工作流固定使用默认 10 秒",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30, help="D435 原始采集 FPS")
    parser.add_argument("--warmup-frames", type=int, default=45)
    parser.add_argument("--serial", default=None, help="多相机时指定 D435 serial")
    parser.add_argument(
        "--auto-start",
        action="store_true",
        help="不等待按键，自动依次录满 --count 段；实时窗口仍保持显示",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="--auto-start 模式下两段视频间等待秒数",
    )
    parser.add_argument(
        "--jpeg-preview",
        action="store_true",
        help="每段额外保存第一帧预览图",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="关闭 OpenCV 实时窗口，回退为终端 Enter/q 交互",
    )
    parser.add_argument(
        "--preview-width",
        type=int,
        default=960,
        help="实时窗口初始宽度，默认 960；窗口可手动缩放",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if abs(float(args.duration) - 10.0) > 1e-6:
        print(
            f"[WARN] 你指定了 {args.duration}s；本 SKU 规范建议每段 10s。",
            file=sys.stderr,
        )
    recorded = capture_clips(
        output_dir=Path(args.output_dir),
        sku_name=args.sku_name,
        count=args.count,
        duration=args.duration,
        width=args.width,
        height=args.height,
        fps=args.fps,
        warmup_frames=args.warmup_frames,
        serial=args.serial,
        auto_start=args.auto_start,
        interval=args.interval,
        jpeg_preview=args.jpeg_preview,
        preview=not args.no_preview,
        preview_width=args.preview_width,
    )
    print(f"[DONE] 本次共采集 {len(recorded)} 段视频")
    for path in recorded:
        print(f"  {path}")


if __name__ == "__main__":
    main()
