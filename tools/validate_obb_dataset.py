#!/usr/bin/env python3
"""Read-only validation for the canonical obb_dataset directory."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("experiment", help="Experiment directory or its obb_dataset directory")
    p.add_argument("--strict-nonempty", action="store_true", help="Fail if any JSON has shapes=[]")
    args = p.parse_args()

    root = Path(args.experiment).expanduser().resolve()
    ds = root if root.name == "obb_dataset" else root / "obb_dataset"
    if not ds.is_dir():
        raise SystemExit(f"obb_dataset not found: {ds}")

    jpgs = sorted(ds.glob("*.jpg"))
    jsons = sorted(ds.glob("*.json"))
    total_shapes = 0
    rotation_shapes = 0
    non_rotation = 0
    empty = []
    missing_images = []
    bad_json = []

    for jp in jsons:
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception as exc:
            bad_json.append((jp.name, repr(exc)))
            continue
        shapes = data.get("shapes") or []
        if not shapes:
            empty.append(jp.name)
        total_shapes += len(shapes)
        rotation_shapes += sum(1 for s in shapes if s.get("shape_type") == "rotation")
        non_rotation += sum(1 for s in shapes if s.get("shape_type") != "rotation")
        image_path = data.get("imagePath")
        if image_path and not (ds / image_path).is_file():
            missing_images.append((jp.name, image_path))

    print(f"dataset        : {ds}")
    print(f"jpg files      : {len(jpgs)}")
    print(f"json files     : {len(jsons)}")
    print(f"all shapes     : {total_shapes}")
    print(f"rotation shapes: {rotation_shapes}")
    print(f"non-rotation   : {non_rotation}")
    print(f"empty JSON     : {len(empty)}")
    print(f"missing images : {len(missing_images)}")
    print(f"bad JSON       : {len(bad_json)}")

    if empty[:10]:
        print("empty examples  :", ", ".join(empty[:10]))
    if missing_images[:10]:
        print("missing examples:", missing_images[:10])
    if bad_json[:10]:
        print("bad examples    :", bad_json[:10])

    failed = bool(bad_json or missing_images or non_rotation)
    if args.strict_nonempty:
        failed = failed or bool(empty)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
