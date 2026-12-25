#!/usr/bin/env python3
"""Lays / Ya Tudou / optional Oreo: LocateAnything-3B + SAM3 contour pose.

Dedicated entry for pose-add directory 3. Every visible instance is eligible;
Oreo is optional and does not trigger forced inventory recovery when absent.
"""
from pathlib import Path

from auto_annotate_3sku_pose_add_locateanything3b_sam import main

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    main(
        required_labels={"lays_classic", "ya_tudou_red_bag", "oreo_box"},
        default_input_dir="/home/yhn/Downloads/3sku_pose_add/3",
        default_output_dir="/home/yhn/Downloads/3sku_pose_add/3_3sku_pose_auto",
        default_config=ROOT / "configs/sku/retail_3sku_pose_add3_locateanything3b_sam.yaml",
        default_batch_size=16,
        description=__doc__,
    )
