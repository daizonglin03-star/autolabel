#!/usr/bin/env python3
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))
import argparse
import json

from video_obb_pipeline.sku_config import class_pose_enabled, load_sku_config


def main():
    parser = argparse.ArgumentParser(description="Validate an external SKU YAML catalog.")
    parser.add_argument("config")
    args = parser.parse_args()

    profile = load_sku_config(args.config)
    summary = {
        "profile": profile["name"],
        "schema_version": profile["schema_version"],
        "source": profile["source_path"],
        "sha256": profile["source_sha256"],
        "class_count": len(profile["classes"]),
        "labels": [x["label"] for x in profile["classes"]],
        "keypoint_classes": [x["label"] for x in profile["classes"] if x.get("has_keypoints")],
        "pose_classes": [x["label"] for x in profile["classes"] if class_pose_enabled(x)],
        "pose_keypoint_order": ["top-left", "bottom-left", "top-right", "bottom-right"],
        "appearance_sanity_enabled": bool(profile["appearance_sanity"].get("enabled")),
        "appearance_rule_count": len(profile["appearance_sanity"].get("rules", [])),
        "pipeline": profile["pipeline"],
        "scene_calibration": profile.get("scene_calibration"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
