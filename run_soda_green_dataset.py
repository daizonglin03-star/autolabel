#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-command convenience entrypoint for the soda_green collection workflow.

Examples:
  python run_soda_green_dataset.py capture --count 7
  python run_soda_green_dataset.py annotate-one
  python run_soda_green_dataset.py annotate-one --video soda_green_003.mp4
  python run_soda_green_dataset.py annotate
  python run_soda_green_dataset.py all --count 7

``all`` opens a live D435 preview window. Press Space/Enter in the preview to
record each 10-second view, then every raw clip is processed sequentially through
the 10-FPS automatic annotation batch.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent
CAPTURE_SCRIPT = ROOT / "tools" / "capture_d435_video.py"
BATCH_SCRIPT = ROOT / "tools" / "batch_annotate_videos.py"
SKU_CONFIG = ROOT / "configs" / "sku" / "soda_green.yaml"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def _safe_name(text: str) -> str:
    text = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(text).strip())
    return text.strip("._-") or "video"


def _resolve_trial_video(raw_dir: Path, selector: Optional[str]) -> Path:
    videos = sorted(
        p for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise FileNotFoundError(f"没有可试跑的视频: {raw_dir}")
    if not selector:
        return videos[0]

    wanted = str(selector).strip()
    candidate = Path(wanted).expanduser()
    resolved = candidate.resolve() if candidate.exists() else None
    matches = []
    for video in videos:
        if resolved is not None and video.resolve() == resolved:
            matches.append(video)
        elif wanted in {video.name, video.stem} or candidate.name == video.name:
            matches.append(video)
    if not matches:
        raise FileNotFoundError(
            f"未找到试跑视频 {wanted!r}；raw_videos 中有: "
            + ", ".join(v.name for v in videos)
        )
    if len(matches) > 1:
        raise RuntimeError(f"试跑视频选择不唯一: {wanted!r}")
    return matches[0]


def _run(cmd: List[str]) -> None:
    print("\n[WORKFLOW] " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def _capture_cmd(args: argparse.Namespace, raw_dir: Path) -> List[str]:
    cmd = [
        sys.executable,
        str(CAPTURE_SCRIPT),
        "--output-dir",
        str(raw_dir),
        "--sku-name",
        "soda_green",
        "--count",
        str(args.count),
        "--duration",
        "10",
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--fps",
        str(args.capture_fps),
        "--warmup-frames",
        str(args.warmup_frames),
    ]
    if args.serial:
        cmd += ["--serial", args.serial]
    if args.auto_start:
        cmd += ["--auto-start", "--interval", str(args.interval)]
    if args.no_preview:
        cmd.append("--no-preview")
    else:
        cmd += ["--preview-width", str(args.preview_width)]
    return cmd


def _batch_cmd(args: argparse.Namespace, data_root: Path, raw_dir: Path) -> List[str]:
    cmd = [
        sys.executable,
        str(BATCH_SCRIPT),
        "--input-dir",
        str(raw_dir),
        "--sku-config",
        str(SKU_CONFIG),
        "--data-root",
        str(data_root),
        "--target-fps",
        "10",
        "--det-every",
        str(args.det_every),
        "--det-batch-size",
        str(args.det_batch_size),
    ]
    if getattr(args, "only_video", None):
        cmd += ["--only-video", str(args.only_video)]
    if args.force_preprocess:
        cmd.append("--force-preprocess")
    if args.force_pipeline:
        cmd.append("--force-pipeline")
    if args.continue_on_error:
        cmd.append("--continue-on-error")
    if args.dry_run:
        cmd.append("--dry-run")
    if args.project_root:
        cmd += ["--project-root", args.project_root]
    if args.xany_server_root:
        cmd += ["--xany-server-root", args.xany_server_root]
    if args.locate_checkpoint:
        cmd += ["--locate-checkpoint", args.locate_checkpoint]
    if args.sam_checkpoint:
        cmd += ["--sam-checkpoint", args.sam_checkpoint]
    if args.pipeline_extra:
        cmd += ["--pipeline-extra", *args.pipeline_extra]
    return cmd


def _add_capture_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--count", type=int, default=7, help="采集段数，建议 5-7，默认 7")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--capture-fps", type=int, default=30, help="D435 原始录制 FPS")
    parser.add_argument("--warmup-frames", type=int, default=45)
    parser.add_argument("--serial", default=None)
    parser.add_argument("--auto-start", action="store_true")
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="关闭 D435 实时预览窗口，回退到终端交互",
    )
    parser.add_argument(
        "--preview-width",
        type=int,
        default=960,
        help="D435 实时预览窗口初始宽度，默认 960",
    )


def _add_batch_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--det-every", type=int, default=10)
    parser.add_argument("--det-batch-size", type=int, default=4)
    parser.add_argument("--force-preprocess", action="store_true")
    parser.add_argument("--force-pipeline", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--xany-server-root", default=None)
    parser.add_argument("--locate-checkpoint", default=None)
    parser.add_argument("--sam-checkpoint", default=None)
    parser.add_argument(
        "--pipeline-extra",
        nargs=argparse.REMAINDER,
        default=[],
        help="放在命令最后；后续内容原样传给 run_pipeline.py",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="soda_green: D435 10 秒采集 + 10FPS 批量自动标注 + 单数据集汇总"
    )
    parser.add_argument(
        "--data-root",
        default=str(ROOT / "data" / "soda_green"),
        help="统一数据根目录",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    p_capture = sub.add_parser("capture", help="只采集 D435 视频")
    _add_capture_args(p_capture)

    p_one = sub.add_parser(
        "annotate-one",
        help="先只处理一个视频验证 OBB 效果；默认选择 raw_videos 中第一个",
    )
    p_one.add_argument(
        "--video",
        default=None,
        help="指定 raw_videos 中的视频文件名或 stem；不填则选择第一个",
    )
    _add_batch_args(p_one)

    p_annotate = sub.add_parser("annotate", help="批量处理 raw_videos 中全部视频")
    _add_batch_args(p_annotate)

    p_all = sub.add_parser("all", help="先采集，再自动批量标注")
    _add_capture_args(p_all)
    _add_batch_args(p_all)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    raw_dir = data_root / "raw_videos"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if args.action in {"capture", "all"}:
        _run(_capture_cmd(args, raw_dir))

    trial_root = None
    if args.action == "annotate-one":
        selected = _resolve_trial_video(raw_dir, args.video)
        args.only_video = selected.name
        trial_root = data_root / "trial" / _safe_name(selected.stem)
        print(f"[TRIAL] 仅处理: {selected.name}")
        print(f"[TRIAL] 输出隔离到: {trial_root}")
        _run(_batch_cmd(args, trial_root, raw_dir))
    elif args.action in {"annotate", "all"}:
        args.only_video = None
        _run(_batch_cmd(args, data_root, raw_dir))

    print("\n[DONE] soda_green 工作流完成")
    print(f"  数据根目录: {data_root}")
    if args.action == "annotate-one" and trial_root is not None and not getattr(args, "dry_run", False):
        print(f"  单视频试跑数据集: {trial_root / 'dataset'}")
        print(f"  OBB 标注: {trial_root / 'dataset' / 'obb_dataset'}")
        print(f"  预览/中间结果: {trial_root / 'runs'}")
    elif args.action in {"annotate", "all"} and not getattr(args, "dry_run", False):
        print(f"  最终数据集: {data_root / 'dataset'}")


if __name__ == "__main__":
    main()
