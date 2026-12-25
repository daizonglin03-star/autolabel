#!/usr/bin/env python3
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from video_obb_pipeline.sku_config import load_sku_config

spec = importlib.util.spec_from_file_location(
    "batch_annotate_videos", ROOT / "tools" / "batch_annotate_videos.py"
)
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)

profile = load_sku_config(str(ROOT / "configs" / "sku" / "soda_green.yaml"))
assert [x["label"] for x in profile["classes"]] == ["soda_green"]
assert profile["classes"][0]["pose_enabled"] is True

work = Path(tempfile.mkdtemp(prefix="test_soda_green_batch_"))
try:
    raw = work / "raw_videos"
    processed = work / "videos_10fps"
    runs = work / "runs"
    dataset = work / "dataset"
    raw.mkdir()
    processed.mkdir()
    runs.mkdir()

    src = raw / "soda_green_001.mp4"
    writer = cv2.VideoWriter(
        str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120)
    )
    assert writer.isOpened()
    for i in range(60):
        frame = np.full((120, 160, 3), (i % 255, 100, 50), dtype=np.uint8)
        writer.write(frame)
    writer.release()

    dst = processed / "soda_green_001_10fps.mp4"
    info = batch.convert_video_to_fps(src, dst, target_fps=10.0)
    assert int(info["frames"]) == 20, info
    assert abs(float(info["fps"]) - 10.0) < 0.25, info

    exp = runs / "soda_green__soda_green_001"
    (exp / "obb_dataset").mkdir(parents=True)
    (exp / "pose_dataset").mkdir()
    (exp / "annotations").mkdir()
    image = np.zeros((120, 160, 3), dtype=np.uint8)

    obb_shapes = [{"label": "soda_green", "shape_type": "rotation"}]
    pose_shapes = obb_shapes + [
        {"label": f"kp{i}", "shape_type": "point"} for i in range(4)
    ]
    for name, shapes in [("obb_dataset", obb_shapes), ("pose_dataset", pose_shapes)]:
        cv2.imwrite(str(exp / name / "frame_000000.jpg"), image)
        (exp / name / "frame_000000.json").write_text(
            json.dumps(
                {"imagePath": "frame_000000.jpg", "imageData": None, "shapes": shapes}
            ),
            encoding="utf-8",
        )

    ann_name = f"{dst.stem}_annotation_spec_shape_kp.json"
    (exp / "annotations" / ann_name).write_text(
        json.dumps(
            {"frames": [{"frame_id": 0, "detections": [{"label": "soda_green"}]}]}
        ),
        encoding="utf-8",
    )
    (exp / ".batch_complete.json").write_text("{}", encoding="utf-8")

    manifest = batch.build_combined_dataset(
        videos=[src],
        processed_dir=processed,
        runs_root=runs,
        dataset_root=dataset,
        sku_config=ROOT / "configs" / "sku" / "soda_green.yaml",
        profile_name="soda_green",
        target_fps=10.0,
    )
    assert manifest["obb_frame_count"] == 1
    assert manifest["pose_frame_count"] == 1
    assert (dataset / "obb_dataset" / "soda_green_001_frame_000000.jpg").is_file()
    merged_json = json.loads(
        (dataset / "obb_dataset" / "soda_green_001_frame_000000.json").read_text(
            encoding="utf-8"
        )
    )
    assert merged_json["imagePath"] == "soda_green_001_frame_000000.jpg"
finally:
    shutil.rmtree(work, ignore_errors=True)

print("soda_green batch workflow test OK")
