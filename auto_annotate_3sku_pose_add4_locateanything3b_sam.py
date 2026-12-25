#!/usr/bin/env python3
"""Directory 4: physical Lays / Ya Tudou / Oreo four-corner visible pose."""
from pathlib import Path
from auto_annotate_3sku_pose_add_locateanything3b_sam import main
ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    main(required_labels={"lays_classic", "ya_tudou_red_bag", "oreo_box"},
         default_input_dir="/home/yhn/Downloads/3sku_pose_add/4",
         default_output_dir="/home/yhn/Downloads/3sku_pose_add/4_3sku_pose_auto",
         default_config=ROOT / "configs/sku/retail_3sku_pose_add4_locateanything3b_sam.yaml",
         default_batch_size=16, description=__doc__)
