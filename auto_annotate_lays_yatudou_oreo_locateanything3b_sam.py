#!/usr/bin/env python3
"""Dedicated three-SKU entry point for the global 6SKU snack images.

The implementation lives in the project's validated image annotator.  This
entry point supplies the requested catalog and machine-local model paths while
leaving every normal CLI override available for testing or full runs.
"""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "sku" / "retail_3sku_lays_yatudou_oreo_global_locateanything3b_sam.yaml"
IMPLEMENTATION = ROOT / "auto_annotate_3sku_locateanything3b_sam.py"


def main() -> None:
    # Import the shared implementation rather than duplicating its Locate /
    # SAM3 / OBB / Pose logic, so fixes to the established pipeline apply here.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import runpy

    argv = list(sys.argv[1:])
    if "--sku-config" not in argv:
        argv[0:0] = ["--sku-config", str(CONFIG)]
    if "--project-root" not in argv:
        argv[0:0] = ["--project-root", "/home/yhn/Documents/dzl/X-anglabeling"]
    if "--xany-server-root" not in argv:
        argv[0:0] = [
            "--xany-server-root",
            "/home/yhn/Documents/dzl/X-anglabeling/X-AnyLabeling-Server",
        ]
    if "--locate-checkpoint" not in argv:
        argv[0:0] = ["--locate-checkpoint", "/home/yhn/LocateAnything-3B"]
    if "--sam-checkpoint" not in argv:
        argv[0:0] = ["--sam-checkpoint", "/home/yhn/LocateAnything-3B/sam3/sam3.pt"]

    old_argv = sys.argv
    try:
        sys.argv = [str(IMPLEMENTATION), *argv]
        runpy.run_path(str(IMPLEMENTATION), run_name="__main__")
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
