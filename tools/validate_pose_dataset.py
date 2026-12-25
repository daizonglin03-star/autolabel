#!/usr/bin/env python3
"""Validate mixed OBB + optional four-corner Pose X-AnyLabeling JSON files."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

POSE_KEYPOINT_NAMES = [
    "top-left",
    "bottom-left",
    "top-right",
    "bottom-right",
]


def validate_file(path: Path):
    errors = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"{path.name}: cannot parse JSON: {exc}"], 0, 0

    shapes = data.get("shapes") or []
    rotations = {}
    points = defaultdict(list)
    for idx, shape in enumerate(shapes):
        group_id = shape.get("group_id")
        st = shape.get("shape_type")
        if st == "rotation":
            if group_id in rotations:
                errors.append(
                    f"{path.name}: duplicate rotation group_id={group_id}"
                )
            rotations[group_id] = shape
        elif st == "point":
            points[group_id].append((idx, shape))
        else:
            errors.append(
                f"{path.name}: unsupported shape_type={st!r} at shape[{idx}]"
            )

    pose_instances = 0
    point_count = 0
    for group_id, rotation in rotations.items():
        group_points = points.pop(group_id, [])
        point_count += len(group_points)

        # Pose is encoded structurally: a pose-enabled instance has four
        # point shapes sharing the OBB group_id. Per-shape attributes are
        # intentionally empty so X-AnyLabeling does not render blue metadata.
        if not group_points:
            continue

        pose_instances += 1
        if len(group_points) != 4:
            errors.append(
                f"{path.name}: group_id={group_id} pose instance "
                f"requires 4 points, found {len(group_points)}"
            )
            continue

        names = []
        for shape_idx, point_shape in group_points:
            label = str(point_shape.get("label") or "")
            matched_name = None
            for name in POSE_KEYPOINT_NAMES:
                if label.endswith(" " + name):
                    matched_name = name
                    break
            if matched_name is None:
                errors.append(
                    f"{path.name}: group_id={group_id} shape[{shape_idx}] "
                    f"cannot infer keypoint name from label={label!r}"
                )
            names.append(matched_name)

            pts = point_shape.get("points") or []
            if len(pts) != 1 or len(pts[0]) != 2:
                errors.append(
                    f"{path.name}: group_id={group_id} shape[{shape_idx}] "
                    "point must contain exactly one [x, y]"
                )

        if names != POSE_KEYPOINT_NAMES:
            errors.append(
                f"{path.name}: group_id={group_id} keypoint order/names "
                f"{names} != {POSE_KEYPOINT_NAMES}"
            )

    for group_id, orphan_points in points.items():
        errors.append(
            f"{path.name}: group_id={group_id} has {len(orphan_points)} "
            "orphan points without rotation"
        )
        point_count += len(orphan_points)

    image_path = path.with_name(data.get("imagePath") or "")
    if not image_path.is_file():
        errors.append(
            f"{path.name}: paired image missing: {data.get('imagePath')!r}"
        )

    return errors, pose_instances, point_count


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Validate pose_dataset JSON: pose_enabled groups must have exactly "
            "four points in TL/BL/TR/BR semantic order."
        )
    )
    parser.add_argument("dataset_dir")
    args = parser.parse_args()

    root = Path(args.dataset_dir)
    if not root.is_dir():
        raise SystemExit(f"not a directory: {root}")

    json_files = sorted(root.glob("*.json"))
    if not json_files:
        raise SystemExit(f"no JSON files found in {root}")

    all_errors = []
    pose_instances = 0
    point_count = 0
    for path in json_files:
        errors, poses, points = validate_file(path)
        all_errors.extend(errors)
        pose_instances += poses
        point_count += points

    summary = {
        "dataset_dir": str(root.resolve()),
        "json_files": len(json_files),
        "pose_instances": pose_instances,
        "pose_points": point_count,
        "expected_points_per_pose": 4,
        "keypoint_order": POSE_KEYPOINT_NAMES,
        "errors": len(all_errors),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if all_errors:
        print("\nValidation errors:", file=sys.stderr)
        for error in all_errors[:100]:
            print(f"- {error}", file=sys.stderr)
        if len(all_errors) > 100:
            print(f"- ... {len(all_errors) - 100} more", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
