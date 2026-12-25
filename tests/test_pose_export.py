#!/usr/bin/env python3
import json
import sys
import tempfile
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from video_obb_pipeline.annotation import (  # noqa: E402
    POSE_KEYPOINT_NAMES,
    annotation_keypoints,
    mask_to_rotation_box,
    mask_to_surface_quad,
    stabilize_surface_quad,
    _pose_local_frame,
    _to_local,
    _strong_polygon_quad,
)
from video_obb_pipeline.render import render_and_save  # noqa: E402
from video_obb_pipeline.sku_config import class_pose_enabled, load_sku_config  # noqa: E402


# 1) Four pose points must be strict pixels on the SKU *external contour*,
# not inset foreground anchors and not raw OBB vertices.
mask = np.zeros((90, 90), dtype=np.uint8)
# Bottle-like silhouette: narrow neck + wider body.
cv2.rectangle(mask, (31, 13), (58, 29), 1, -1)
cv2.rectangle(mask, (23, 29), (66, 78), 1, -1)
rotation_box = mask_to_rotation_box(mask)
kp = annotation_keypoints(
    rotation_box=rotation_box,
    mask=mask,
    class_label="sku_pose",
    keypoint_mode="corners",
)
assert list(kp) == [f"sku_pose {name}" for name in POSE_KEYPOINT_NAMES]
assert len(kp) == 4
contours, _ = cv2.findContours(
    mask * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
)
boundary = {
    tuple(map(int, xy))
    for xy in max(contours, key=cv2.contourArea).reshape(-1, 2)
}
for point in kp.values():
    xy = tuple(map(lambda v: int(round(v)), point))
    assert xy in boundary, (point, "keypoint must lie on the external contour")
obb_vertices = {
    (round(float(x), 3), round(float(y), 3))
    for x, y in rotation_box["points"]
}
assert any(
    (round(float(p[0]), 3), round(float(p[1]), 3)) not in obb_vertices
    for p in kp.values()
), "strict-edge anchors must not simply copy the OBB corners"

# Curved-object Pose must not depend on minAreaRect angle jitter. Feed an
# intentionally rotated bogus OBB; strict contour corners should stay unchanged.
bogus = dict(rotation_box)
bogus["points"] = np.asarray(
    [[8, 20], [70, 5], [82, 70], [18, 84]], dtype=np.float32
).tolist()
q_ref = mask_to_surface_quad(mask, rotation_box)
q_bogus = mask_to_surface_quad(mask, bogus)
assert np.array_equal(q_ref, q_bogus), (q_ref, q_bogus)

# Regression for the real failure mode seen on water/soda bottles: the body is
# much wider than the cap and the shoulder is geometrically closer to an
# axis-aligned bbox corner. TL/TR must still stay on the *cap*, while BL/BR
# stay on the physical bottle base. This test is shape-driven and contains no
# SKU label, so it also guards generalization to unseen bottle/can classes.
shouldered = np.zeros((125, 105), dtype=np.uint8)
cv2.rectangle(shouldered, (46, 8), (58, 16), 1, -1)      # cap
cv2.rectangle(shouldered, (43, 16), (61, 22), 1, -1)     # neck
shoulder_poly = np.asarray(
    [
        [43, 22], [31, 27], [24, 37], [24, 106],
        [80, 106], [80, 37], [73, 27], [61, 22],
    ],
    dtype=np.int32,
)
cv2.fillPoly(shouldered, [shoulder_poly], 1)
shouldered_quad = mask_to_surface_quad(
    shouldered, mask_to_rotation_box(shouldered)
)
tl, tr, br, bl = shouldered_quad
assert max(tl[1], tr[1]) <= 17.0, shouldered_quad
assert 43.0 <= tl[0] <= 59.0 and 43.0 <= tr[0] <= 61.0, shouldered_quad
assert min(br[1], bl[1]) >= 105.0, shouldered_quad
assert bl[0] <= 26.0 and br[0] >= 78.0, shouldered_quad

# Reference-annotation regression: a tilted bottle must use the narrow physical
# cap for the upper pair and the *outer bottle-base corners* for the lower pair.
# The bottom pair must not collapse onto a narrow centre contact row/ellipse.
reference_like = np.zeros((180, 140), dtype=np.uint8)
cv2.rectangle(reference_like, (61, 12), (79, 25), 1, -1)
cv2.rectangle(reference_like, (57, 25), (83, 35), 1, -1)
reference_body = np.asarray(
    [
        [57, 35], [47, 40], [38, 52], [34, 70], [34, 142],
        [42, 154], [54, 160], [86, 160], [98, 154], [106, 142],
        [106, 70], [102, 52], [93, 40], [83, 35],
    ],
    dtype=np.int32,
)
cv2.fillPoly(reference_like, [reference_body], 1)
cv2.ellipse(reference_like, (70, 158), (20, 5), 0, 0, 180, 1, -1)
M = cv2.getRotationMatrix2D((70, 90), -14.0, 1.0)
reference_like = cv2.warpAffine(
    reference_like, M, (140, 180), flags=cv2.INTER_NEAREST, borderValue=0
)
assert _strong_polygon_quad(reference_like) is None
reference_quad = mask_to_surface_quad(
    reference_like, mask_to_rotation_box(reference_like)
)
reference_frame = _pose_local_frame(reference_like)
reference_uv = _to_local(reference_quad, reference_frame)
# The cap pair stays narrow, while the lower pair spans the real outer base.
# This matches the user's manual annotation: TL/TR on the cap corners and
# BL/BR on the bottle-base side corners, not on the tiny centre contact arc.
profile_width = reference_frame["u_max"] - reference_frame["u_min"]
top_pair_width = reference_uv[1, 0] - reference_uv[0, 0]
bottom_pair_width = reference_uv[2, 0] - reference_uv[3, 0]
assert top_pair_width < 0.55 * profile_width
assert bottom_pair_width > 0.65 * profile_width
assert bottom_pair_width > 2.0 * top_pair_width
# Both pairs stay at their physical ends in local coordinates even though the
# bottle is tilted in image coordinates.
local_h = reference_frame["v_max"] - reference_frame["v_min"]
assert np.max(reference_uv[:2, 1]) <= reference_frame["v_min"] + 0.08 * local_h
assert np.min(reference_uv[2:, 1]) >= reference_frame["v_max"] - 0.08 * local_h

# A perspective carton should use real silhouette corners rather than minAreaRect.
carton = np.zeros((120, 140), dtype=np.uint8)
carton_gt = np.asarray([[25, 20], [112, 12], [124, 98], [18, 104]], dtype=np.int32)
cv2.fillPoly(carton, [carton_gt], 1)
carton_quad = mask_to_surface_quad(carton, mask_to_rotation_box(carton))
carton_contours, _ = cv2.findContours(
    carton * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
)
carton_boundary = {
    tuple(map(int, xy))
    for xy in max(carton_contours, key=cv2.contourArea).reshape(-1, 2)
}
assert all(tuple(map(int, p)) in carton_boundary for p in carton_quad)
assert float(np.max(np.min(
    np.linalg.norm(carton_quad[:, None, :] - carton_gt[None, :, :], axis=2),
    axis=1,
))) <= 2.5

# Curved/bottle-like masks receive short temporal stabilization. Translation is
# removed by the mask-local representation, and final points remain on each
# current external contour. This regression specifically catches point hopping.
rng = np.random.default_rng(8)
pose_state = {}
raw_motion = []
stable_motion = []
for fid in range(60):
    tx = 8.0 + 0.55 * fid
    ty = 10.0 + 0.10 * fid
    m = np.zeros((150, 190), dtype=np.uint8)
    j = [int(rng.integers(-2, 3)) for _ in range(4)]
    cv2.rectangle(m, (int(tx + 42 + j[0]), int(ty + 8)),
                  (int(tx + 60 + j[1]), int(ty + 23)), 1, -1)
    cv2.rectangle(m, (int(tx + 33 + j[0]), int(ty + 23)),
                  (int(tx + 69 + j[1]), int(ty + 37)), 1, -1)
    cv2.rectangle(m, (int(tx + 28 + j[2]), int(ty + 37)),
                  (int(tx + 74 + j[3]), int(ty + 110)), 1, -1)
    rb = mask_to_rotation_box(m)
    raw_quad = mask_to_surface_quad(m, rb)
    stable_quad = stabilize_surface_quad(
        m, raw_quad, pose_state, track_id=7, frame_id=fid, rotation_box=rb
    )

    # The two top anchors must remain on the neck/cap region even after
    # temporal smoothing; they must never snap down to the wider shoulder.
    y_min = int(np.nonzero(m)[0].min())
    assert float(np.max(stable_quad[:2, 1])) <= y_min + 18.0, stable_quad

    contours, _ = cv2.findContours(m * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    boundary_arr = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    # Temporal output may remain sub-pixel and up to a tiny tolerance away from
    # the current noisy SAM edge; this is intentional to suppress mask flicker.
    for p in stable_quad:
        assert float(np.min(np.linalg.norm(boundary_arr - p[None, :], axis=1))) <= 2.5

    origin = np.asarray([tx, ty], dtype=np.float32)
    raw_motion.append(raw_quad - origin)
    stable_motion.append(stable_quad - origin)

raw_motion = np.asarray(raw_motion)
stable_motion = np.asarray(stable_motion)
raw_jump = float(np.mean(np.linalg.norm(np.diff(raw_motion, axis=0), axis=2)))
stable_jump = float(np.mean(np.linalg.norm(np.diff(stable_motion, axis=0), axis=2)))
assert stable_jump < 0.90 * raw_jump, (raw_jump, stable_jump)


# 2) Pose is ON by default; explicit false remains the per-SKU control.
with tempfile.TemporaryDirectory() as td:
    cfg_path = Path(td) / "sku.yaml"
    cfg_path.write_text(
        """schema_version: 1
profile: pose_test
classes:
  - label: sku_default_pose
    prompt: default pose box package
  - label: sku_pose
    prompt: explicit pose enabled box package
    pose_enabled: true
  - label: sku_obb
    prompt: explicit obb only bottle package
    pose_enabled: false
"""
    )
    profile = load_sku_config(str(cfg_path))
    default_pose, explicit_pose, obb_only = profile["classes"]
    for cfg in (default_pose, explicit_pose):
        assert class_pose_enabled(cfg) is True
        assert cfg["has_keypoints"] is True
        assert cfg["keypoint_mode"] == "corners"
        assert cfg["pose_keypoint_names"] == list(POSE_KEYPOINT_NAMES)
    assert class_pose_enabled(obb_only) is False
    assert obb_only["has_keypoints"] is False
    assert obb_only["keypoint_mode"] == "none"


# 3) End-to-end synthetic render: OBB dataset stays OBB-only; pose dataset
# retains both OBBs but adds points only when a SKU explicitly opts in/defaults in.
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    video = td / "input.mp4"
    raw_masks = td / "raw_masks"
    stable_masks = td / "stable_masks"
    obb_dataset = td / "obb_dataset"
    obb_preview = td / "obb_preview"
    pose_dataset = td / "pose_dataset"
    pose_preview = td / "pose_preview"
    raw_masks.mkdir()

    width, height, fps = 96, 64, 5.0
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    assert writer.isOpened()
    frame = np.full((height, width, 3), 180, dtype=np.uint8)
    writer.write(frame)
    writer.release()

    ids = np.zeros((height, width), dtype=np.uint16)
    ids[8:45, 8:32] = 1
    ids[15:55, 55:83] = 2
    assert cv2.imwrite(str(raw_masks / "000000.png"), ids)

    sam_frames = [[
        {
            "track_id": 0,
            "instance_value": 1,
            "raw_obj_id": 11,
            "raw_uid": "11",
            "segment_id": 0,
            "x1": 8,
            "y1": 8,
            "x2": 32,
            "y2": 45,
            "score": 0.95,
        },
        {
            "track_id": 1,
            "instance_value": 2,
            "raw_obj_id": 22,
            "raw_uid": "22",
            "segment_id": 0,
            "x1": 55,
            "y1": 15,
            "x2": 83,
            "y2": 55,
            "score": 0.90,
        },
    ]]
    track_labels = {
        0: {"label": "sku_pose", "display": "sku_pose"},
        1: {"label": "sku_obb", "display": "sku_obb"},
    }
    class_config = [
        {
            "label": "sku_pose",
            "display": "sku_pose",
            "has_keypoints": True,
            "keypoint_mode": "corners",
            "keypoint_face": "fixed_face",
            "pose_enabled": True,
            "pose_surface_inset": 0.08,
        },
        {
            "label": "sku_obb",
            "display": "sku_obb",
            "has_keypoints": False,
            "keypoint_mode": "none",
            "keypoint_face": "fixed_face",
            "pose_enabled": False,
            "pose_surface_inset": 0.08,
        },
    ]

    render_and_save(
        video=str(video),
        output_video=str(td / "preview.mp4"),
        json_path=str(td / "all.json"),
        raw_masks_dir=str(raw_masks),
        stable_masks_dir=str(stable_masks),
        stable_masks_preview_dir=None,
        sam_frames=sam_frames,
        track_labels=track_labels,
        match_records=[],
        raw_to_stable={"11": 0, "22": 1},
        class_config=class_config,
        width=width,
        height=height,
        fps=fps,
        dataset_profile="pose_test",
        export_xanylabeling=False,
        obb_dataset_dir=str(obb_dataset),
        obb_preview_dir=str(obb_preview),
        export_obb_dataset=True,
        pose_dataset_dir=str(pose_dataset),
        pose_preview_dir=str(pose_preview),
        export_pose_dataset=True,
        temporal_obb_repair=False,
    )

    obb = json.loads((obb_dataset / "frame_000000.json").read_text())
    assert [x["shape_type"] for x in obb["shapes"]] == ["rotation", "rotation"]

    pose = json.loads((pose_dataset / "frame_000000.json").read_text())
    rotations = [x for x in pose["shapes"] if x["shape_type"] == "rotation"]
    points = [x for x in pose["shapes"] if x["shape_type"] == "point"]
    assert len(rotations) == 2
    assert len(points) == 4
    assert [x["label"] for x in points] == [
        f"sku_pose {name}" for name in POSE_KEYPOINT_NAMES
    ]
    # Shape metadata is intentionally hidden from X-AnyLabeling to avoid
    # the large blue text overlays. Pose semantics remain in label/group_id.
    assert all((x.get("description") or "") == "" for x in rotations + points)
    assert all((x.get("attributes") or {}) == {} for x in rotations + points)
    assert [x["group_id"] for x in points] == [0, 0, 0, 0]

    for shape in points:
        x, y = map(lambda v: int(round(v)), shape["points"][0])
        assert ids[y, x] == 1

    merged = json.loads((td / "all.json").read_text())
    det0, det1 = merged["frames"][0]["detections"]
    assert det0["pose_enabled"] is True
    assert [x["name"] for x in det0["pose_keypoints"]] == list(POSE_KEYPOINT_NAMES)
    assert all(x["point"] is not None for x in det0["pose_keypoints"])
    assert det1["pose_enabled"] is False
    assert det1["pose_keypoints"] == []

    validator = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "validate_pose_dataset.py"),
            str(pose_dataset),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert validator.returncode == 0, validator.stderr
    assert '"pose_instances": 1' in validator.stdout
    assert '"pose_points": 4' in validator.stdout

print("pose export test OK; manual semantic corners and motion-compensated stability verified")
