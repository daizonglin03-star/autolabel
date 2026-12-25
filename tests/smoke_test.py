#!/usr/bin/env python3
import sys
from pathlib import Path as _BootstrapPath
sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))
from video_obb_pipeline.cli import main
from video_obb_pipeline.reference import build_annotation_catalog

cfg = build_annotation_catalog("v6")
assert len(cfg) == 7, len(cfg)
labels = {x["label"] for x in cfg}
expected = {
    "sprite_green",
    "wuyishan_mineral_water",
    "arctic_ocean_orange_soda",
    "oreo_strawberry",
    "lays_BBQ",
    "lays_classic",
    "coca_cola_classic",
}
assert labels == expected, labels
print("smoke test OK; v6 classes=7")
