#!/usr/bin/env python3
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from video_obb_pipeline.tracking import reclassify_tracks_with_locate_crops


class FakeClosedSetWorker:
    """Small deterministic classifier exposed through LocateAnything's API."""

    def detect_batch(self, items, verbose=False, generation_mode="hybrid"):
        out = []
        for image, prompts in items:
            rgb = np.asarray(image.convert("RGB"))
            # Ignore neutralized 127 background and infer from foreground color.
            delta = np.max(np.abs(rgb.astype(np.int16) - 127), axis=2)
            pix = rgb[delta > 18]
            if len(pix) == 0:
                pix = rgb.reshape(-1, 3)
            r = float(np.mean(pix[:, 0]))
            g = float(np.mean(pix[:, 1]))
            b = float(np.mean(pix[:, 2]))
            dark = float(np.mean(np.mean(pix, axis=1) < 80))
            if dark > 0.45 and r > g + 10:
                key = "Coca Cola"
            elif b > r + 25 and float(np.mean(pix, axis=1).mean()) > 120:
                key = "Wuyi Shan"
            else:
                key = "Oreo"
            prompt = next(p for p in prompts if key.lower() in p.lower())
            out.append(
                {
                    "answer": "",
                    "detections": [
                        {
                            "label": prompt,
                            "score": 0.95,
                            "box_1000": [100, 80, 900, 920],
                        }
                    ],
                }
            )
        return out


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    video = td / "input.mp4"
    masks = td / "masks"
    masks.mkdir()
    w, h, fps = 180, 100, 5.0
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()

    sam_frames = []
    for fid in range(4):
        frame = np.full((h, w, 3), (30, 230, 230), np.uint8)  # yellow shelf/context
        ids = np.zeros((h, w), np.uint16)

        # Water: white bottle with a strong blue label.
        cv2.rectangle(frame, (20, 15), (65, 88), (235, 235, 235), -1)
        cv2.rectangle(frame, (20, 42), (65, 70), (220, 80, 30), -1)  # BGR blue
        ids[15:89, 20:66] = 1

        # Coke: dark bottle + red label.  Add a large cyan "gripper" beside it;
        # bbox recheck without mask isolation would be heavily contaminated.
        cv2.rectangle(frame, (108, 10), (145, 90), (25, 25, 25), -1)
        cv2.rectangle(frame, (108, 42), (145, 60), (30, 30, 210), -1)
        ids[10:91, 108:146] = 2
        cv2.rectangle(frame, (145, 20), (179, 95), (220, 220, 20), -1)

        writer.write(frame)
        cv2.imwrite(str(masks / f"{fid:06d}.png"), ids)
        sam_frames.append(
            [
                {
                    "track_id": 0,
                    "instance_value": 1,
                    "raw_obj_id": 1,
                    "x1": 20,
                    "y1": 15,
                    "x2": 66,
                    "y2": 89,
                    "score": 0.95,
                },
                {
                    "track_id": 1,
                    "instance_value": 2,
                    "raw_obj_id": 2,
                    "x1": 108,
                    "y1": 10,
                    "x2": 146,
                    "y2": 91,
                    "score": 0.95,
                },
            ]
        )
    writer.release()

    classes = [
        {
            "label": "wuyishan_mineral_water",
            "display": "wuyishan_mineral_water",
            "prompt": "Wuyi Shan mineral water bottle with white blue green mountain label",
        },
        {
            "label": "coca_cola_classic",
            "display": "coca_cola_classic",
            "prompt": "Coca Cola classic drink bottle with Coca Cola logo and dark red black label",
        },
        {
            "label": "oreo_strawberry",
            "display": "oreo_strawberry",
            "prompt": "Oreo strawberry flavor cookie package with Oreo branding and strawberry design",
        },
    ]
    wrong = {
        0: {
            "label": "oreo_strawberry",
            "display": "oreo_strawberry",
            "prompt": classes[2]["prompt"],
            "verify_count": 0,
            "semantic_margin": 0.1,
        },
        1: {
            "label": "oreo_strawberry",
            "display": "oreo_strawberry",
            "prompt": classes[2]["prompt"],
            "verify_count": 0,
            "semantic_margin": 0.1,
        },
    }

    fixed, records = reclassify_tracks_with_locate_crops(
        video=str(video),
        worker=FakeClosedSetWorker(),
        sam_frames=sam_frames,
        track_labels=wrong,
        class_config=classes,
        max_frames=4,
        crop_padding=0.25,
        min_match=0.35,
        masks_dir=str(masks),
        prompt_ensemble=2,
    )
    assert fixed[0]["label"] == "wuyishan_mineral_water", fixed[0]
    assert fixed[1]["label"] == "coca_cola_classic", fixed[1]
    assert fixed[0]["label_source"] == "mask_track_crop_recheck"
    assert fixed[1]["label_source"] == "mask_track_crop_recheck"
    assert records and all(r["mask_isolated"] for r in records)

print("semantic recheck test OK; wrong water/coke labels recover without scene-specific priors")
