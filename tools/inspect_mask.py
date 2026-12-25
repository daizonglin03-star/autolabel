#!/usr/bin/env python3
"""Inspect the actual numeric contents of a machine-readable instance mask."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mask")
    args = p.parse_args()

    path = Path(args.mask).expanduser().resolve()
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise SystemExit(f"cannot read mask: {path}")

    unique = np.unique(m)
    print("path    :", path)
    print("dtype   :", m.dtype)
    print("shape   :", m.shape)
    print("min/max :", int(m.min()), int(m.max()))
    print("nonzero :", int(np.count_nonzero(m)))
    print("unique  :", unique[:100].tolist(), "..." if len(unique) > 100 else "")


if __name__ == "__main__":
    main()
