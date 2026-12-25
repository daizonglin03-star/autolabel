#!/usr/bin/env python3
"""Oreo only: LocateAnything-3B -> SAM3 -> four visible contour pose corners.

Reuses the project's tested pose-add image pipeline, including native CUDA
batching, side-view recovery, adaptive SAM crops and X-AnyLabeling export.
"""
from pathlib import Path

from auto_annotate_3sku_pose_add_locateanything3b_sam import main

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    main(
        required_labels={"oreo_box"},
        default_input_dir="/home/yhn/Downloads/3sku_pose_add/2",
        default_output_dir="/home/yhn/Downloads/3sku_pose_add/2_oreo_pose_auto",
        default_config=ROOT / "configs/sku/retail_oreo_pose_add_locateanything3b_sam.yaml",
        description=__doc__,
    )
