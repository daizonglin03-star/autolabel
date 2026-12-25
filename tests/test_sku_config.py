#!/usr/bin/env python3
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))
from copy import deepcopy
from pathlib import Path

import video_obb_pipeline.semantics as sem
from video_obb_pipeline.reference import build_annotation_catalog
from video_obb_pipeline.sku_config import build_catalog_from_sku_config, load_sku_config

ROOT = Path(__file__).resolve().parents[1]
V6 = ROOT / "configs" / "sku" / "v6.yaml"

profile = load_sku_config(str(V6))
yaml_cfg = build_catalog_from_sku_config(profile)
builtin = build_annotation_catalog("v6")

# The external v6 catalog must preserve every field consumed by the validated
# pipeline. color_bgr is intentionally an additional visualization-only field.
keys = {
    "prompt", "label", "display", "priority", "aliases",
    "annotation_type", "has_keypoints", "keypoint_mode", "keypoint_face",
}
assert len(yaml_cfg) == len(builtin) == 7
for a, b in zip(yaml_cfg, builtin):
    assert {k: a.get(k) for k in keys} == {k: b.get(k) for k in keys}, (a, b)

# Compare old hard-coded v6 sanity and new YAML-driven sanity against the same
# synthetic track evidence.  This exercises all six ordered v6 rules.
features = {
    0: dict(green=.50, white=.05, blue=.01, dark=.10, red=.01, orange=.05, yellow=.08, sat_mean=.6, val_mean=.7, frames=[1]),
    1: dict(green=.10, white=.35, blue=.10, dark=.10, red=.01, orange=.03, yellow=.05, sat_mean=.3, val_mean=.8, frames=[1]),
    2: dict(green=.05, white=.05, blue=.02, dark=.50, red=.04, orange=.02, yellow=.02, sat_mean=.6, val_mean=.4, frames=[1]),
    3: dict(green=.02, white=.04, blue=.01, dark=.15, red=.02, orange=.10, yellow=.55, sat_mean=.7, val_mean=.8, frames=[1]),
    4: dict(green=.02, white=.03, blue=.01, dark=.45, red=.08, orange=.25, yellow=.10, sat_mean=.7, val_mean=.5, frames=[1]),
    5: dict(green=.02, white=.05, blue=.01, dark=.15, red=.01, orange=.35, yellow=.12, sat_mean=.6, val_mean=.8, frames=[1]),
}
for f in features.values():
    f["count"] = 1

track_labels = {
    0: {"label": "arctic_ocean_orange_soda", "candidate_labels": [{"label": "sprite_green"}]},
    1: {"label": "oreo_strawberry", "candidate_labels": [{"label": "wuyishan_mineral_water"}]},
    2: {"label": "arctic_ocean_orange_soda", "candidate_labels": [{"label": "coca_cola_classic"}]},
    3: {"label": "lays_BBQ", "candidate_labels": [{"label": "lays_classic"}, {"label": "lays_BBQ"}]},
    4: {"label": "lays_classic", "candidate_labels": [{"label": "lays_BBQ"}, {"label": "lays_classic"}]},
    5: {"label": "coca_cola_classic", "candidate_labels": [{"label": "arctic_ocean_orange_soda"}]},
}
# Fill fields the mutation path expects to retain.
for info in track_labels.values():
    info.update(vote_count=1, verify_count=1)

old_collect = sem.collect_v6_profile_sanity_evidence
old_generic_collect = sem.collect_catalog_appearance_evidence
try:
    sem.collect_v6_profile_sanity_evidence = lambda *a, **k: deepcopy(features)
    sem.collect_catalog_appearance_evidence = lambda *a, **k: deepcopy(features)
    old_labels, _, _, old_corr = sem.apply_v6_profile_semantic_sanity(
        "dummy", [], deepcopy(track_labels), [], builtin, 15
    )
    new_labels, _, _, new_corr = sem.apply_catalog_appearance_sanity(
        "dummy", [], deepcopy(track_labels), [], yaml_cfg,
        profile["appearance_sanity"], 15
    )
finally:
    sem.collect_v6_profile_sanity_evidence = old_collect
    sem.collect_catalog_appearance_evidence = old_generic_collect

assert {k: v["label"] for k, v in old_labels.items()} == {k: v["label"] for k, v in new_labels.items()}
assert old_corr == new_corr
print("SKU config compatibility test OK; external v6 matches built-in v6 decisions")
