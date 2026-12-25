#!/usr/bin/env python3
"""Entry point for the abnormal-view three-snack annotation profile."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "sku" / "retail_3sku_lays_yatudou_oreo_interference_locateanything3b_sam.yaml"
IMPLEMENTATION = ROOT / "auto_annotate_3sku_locateanything3b_sam.py"


def main() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    argv = list(sys.argv[1:])
    defaults = [
        ("--sku-config", str(CONFIG)),
        ("--project-root", "/home/yhn/Documents/dzl/X-anglabeling"),
        ("--xany-server-root", "/home/yhn/Documents/dzl/X-anglabeling/X-AnyLabeling-Server"),
        ("--locate-checkpoint", "/home/yhn/LocateAnything-3B"),
        ("--sam-checkpoint", "/home/yhn/LocateAnything-3B/sam3/sam3.pt"),
    ]
    for flag, value in reversed(defaults):
        if flag not in argv:
            argv[0:0] = [flag, value]
    old_argv = sys.argv
    try:
        sys.argv = [str(IMPLEMENTATION), *argv]
        runpy.run_path(str(IMPLEMENTATION), run_name="__main__")
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
