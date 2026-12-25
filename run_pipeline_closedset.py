#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Alternative entrypoint that uses locate_closedset.py without touching locate.py.

The original project file video_obb_pipeline/locate.py remains untouched.
Only the three Locate functions imported by video_obb_pipeline.cli are replaced
with the implementations from video_obb_pipeline.locate_closedset.
"""

from video_obb_pipeline import cli
from video_obb_pipeline import locate_closedset

# cli.py imports exactly these Locate symbols from .locate. Replace the local
# references only for this entrypoint, leaving the original module/file intact.
cli.load_locate_worker = locate_closedset.load_locate_worker
cli.run_locate_keyframes = locate_closedset.run_locate_keyframes
cli.save_locate_only_outputs = locate_closedset.save_locate_only_outputs


if __name__ == "__main__":
    cli.main()
