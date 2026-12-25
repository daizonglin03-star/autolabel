# Validation

CPU/offline regression commands:

```bash
python -m compileall -q video_obb_pipeline tests tools run_pipeline.py
python tests/smoke_test.py
python tests/test_pose_export.py
python tests/test_semantic_recheck.py
python tests/test_sku_config.py
python tools/validate_sku_config.py configs/sku/v6.yaml
python tools/validate_sku_config.py configs/sku/static_6_11_v6_scene_calibrated.yaml
```

Validated invariants:

- all unspecified SKUs normalize to `pose_enabled=true` / four true-extent boundary anchors;
- explicit `pose_enabled=false` remains supported;
- TL / BL / TR / BR points are pixels on the dominant external SKU contour and are not raw OBB vertices;
- OBB-only dataset remains free of point shapes;
- pose point shapes keep the same `group_id=track_id` as their OBB; display-only descriptions/attributes remain empty;
- mask-isolated semantic recheck can recover deliberately wrong water/Coke labels in a synthetic scene containing strong background/gripper distractors, without fixed positions or inventory;
- bundled `v6.yaml` and built-in v6 class behavior remain compatible;
- legacy fixed-scene calibration is disabled in the compatibility config by default.

A full LocateAnything + SAM3 GPU run still requires the user's local checkpoints and X-AnyLabeling/SAM3 environment. Run a short real clip before a long production job.
## Pose reference-semantics/stability regression

`tests/test_pose_export.py` additionally verifies:

- all four exported Pose points are pixels on the dominant external contour, not merely foreground pixels;
- a narrow-cap / wide-shoulder bottle keeps TL/TR on the cap and BL/BR on the base;
- a tilted reference-like bottle keeps both cap and bottom/contact pairs narrow instead of expanding them to the bottle-body corners;
- local Pose semantics remain correct under in-plane SKU rotation;
- perspective quadrilateral corners stay near the true silhouette vertices;
- curved-object Pose is independent of a deliberately perturbed OBB angle;
- on a moving noisy bottle-like mask, temporal stabilization reduces motion-normalized point hopping while every final point remains on the current contour and within the correct top/base band.

