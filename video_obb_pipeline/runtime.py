"""Project path resolution, CUDA/RAM guards, model release, and resumable cache helpers."""

import argparse
import difflib
import gc
import json
import os
import re
import sys
import shutil
import tempfile
import time
from collections import defaultdict, deque
from contextlib import nullcontext

import cv2
import numpy as np
from PIL import Image

from .config import DEFAULT_PROJECT_ROOT

def setup_project_imports(project_root):
    """Add the local SAM3 project parent to ``sys.path``."""
    project_root = os.path.abspath(project_root)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

def resolve_locate_config(xany_server_root, locate_config=None):
    """Resolve and validate the X-AnyLabeling LocateAnything YAML config."""
    xany_server_root = os.path.abspath(os.path.expanduser(xany_server_root))

    if locate_config:
        locate_config = os.path.expanduser(locate_config)
        if not os.path.isabs(locate_config):
            locate_config = os.path.join(xany_server_root, locate_config)
        config_path = os.path.abspath(locate_config)
    else:
        config_path = os.path.join(
            xany_server_root,
            "configs",
            "auto_labeling",
            "locateanything.yaml",
        )

    if not os.path.isfile(config_path):
        raise FileNotFoundError(
            "LocateAnything config not found: " + config_path
        )

    return config_path

def _looks_like_local_path(value):
    if not value:
        return False
    value = os.path.expanduser(str(value))
    return value.startswith("/") or value.startswith(".") or os.sep in value

def _cuda_cleanup():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
    except Exception:
        pass

def _cuda_mem_line(prefix="CUDA"):
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        free_b, total_b = torch.cuda.mem_get_info()
        alloc_b = torch.cuda.memory_allocated()
        reserv_b = torch.cuda.memory_reserved()
        line = (
            f"[{prefix}] GPU free={free_b / 1024**3:.2f} GiB / "
            f"{total_b / 1024**3:.2f} GiB, "
            f"torch_alloc={alloc_b / 1024**3:.2f} GiB, "
            f"torch_reserved={reserv_b / 1024**3:.2f} GiB"
        )
        print(line)
        return free_b / 1024**3
    except Exception:
        return None

class CudaMemoryPressure(RuntimeError):
    """Raised before a hard CUDA OOM so the current SAM3 stage can back off."""

def _cuda_mem_info_gb():
    try:
        import torch
        if not torch.cuda.is_available():
            return None, None
        free_b, total_b = torch.cuda.mem_get_info()
        return free_b / 1024**3, total_b / 1024**3
    except Exception:
        return None, None

def recommend_sam_chunk_frames_for_gpu():
    """Conservative per-session frame cap based on total CUDA VRAM.

    The 31.35-GiB RTX 5090 profile intentionally chooses 160 frames.  The
    observed full-video run reached ~30 GiB by frame 423, so 160 leaves a
    substantial safety margin for scene/object-count variation.
    """
    _free_gb, total_gb = _cuda_mem_info_gb()
    if total_gb is None:
        return 96
    if total_gb <= 16.5:
        return 64
    if total_gb <= 24.5:
        return 96
    if total_gb <= 36.5:
        return 160
    if total_gb <= 48.5:
        return 220
    return 280

def enforce_vram_guard(min_free_vram_gb, where=""):
    if min_free_vram_gb is None or float(min_free_vram_gb) <= 0:
        return
    free_gb, total_gb = _cuda_mem_info_gb()
    if free_gb is None:
        return
    if free_gb < float(min_free_vram_gb):
        raise CudaMemoryPressure(
            f"GPU memory guard at {where or 'runtime'}: free={free_gb:.2f} GiB "
            f"< required={float(min_free_vram_gb):.2f} GiB "
            f"(total={total_gb:.2f} GiB)"
        )

def _is_cuda_oom(exc):
    if isinstance(exc, CudaMemoryPressure):
        return True
    text = str(exc).lower()
    if "cuda out of memory" in text or "cuda error: out of memory" in text:
        return True
    try:
        import torch
        return isinstance(exc, torch.OutOfMemoryError)
    except Exception:
        return False

def release_locate_worker(worker):
    """Unload LocateAnything, including native batch module globals."""
    if worker is None:
        return

    for method_name in ("shutdown", "close"):
        try:
            method = getattr(worker, method_name, None)
            if callable(method):
                method()
                break
        except Exception as exc:
            print(f"[LOCATE] warning while releasing model: {exc}")

    _cuda_cleanup()
    _cuda_mem_line("LOCATE-RELEASE")

def load_sam_builder(project_root):
    """
    Local SAM3 repository layout:

        /home/ubuntu/code/perception/
        └── sam3Main/
            └── sam3/
                ├── __init__.py
                ├── model_builder.py
                └── model/

    SAM3 source uses absolute imports such as:
        from sam3.model.decoder import ...

    Therefore sys.path must contain the repository root `sam3Main`,
    and the package must be imported as `sam3`, NOT `sam3Main.sam3`.
    """
    sam3_repo = os.path.join(
        os.path.abspath(project_root),
        "sam3Main",
    )

    if sam3_repo not in sys.path:
        sys.path.insert(0, sam3_repo)

    from sam3.model_builder import build_sam3_predictor
    return build_sam3_predictor

def resolve_sam_checkpoint(path):
    """Resolve SAM3 sam3.pt checkpoint."""
    if path is None:
        return None

    path = os.path.abspath(path)

    if not os.path.isdir(path):
        return path

    for name in ("sam3.pt", "model.pt"):
        candidate = os.path.join(path, name)
        if os.path.isfile(candidate):
            print(f"[SAM3] Resolved checkpoint: {candidate}")
            return candidate

    raise FileNotFoundError(
        f"No sam3.pt found under checkpoint directory: {path}"
    )

def available_ram_gb():
    """Return currently available system RAM in GiB without extra dependencies."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            values = {}
            for line in f:
                if ":" not in line:
                    continue
                key, rest = line.split(":", 1)
                token = rest.strip().split()[0]
                if token.isdigit():
                    values[key] = int(token)
        kb = values.get("MemAvailable")
        if kb is not None:
            return float(kb) / (1024.0 * 1024.0)
    except Exception:
        pass
    return None

def enforce_ram_guard(min_available_gb, where="runtime"):
    if min_available_gb is None or float(min_available_gb) <= 0:
        return
    available = available_ram_gb()
    if available is None:
        return
    if available < float(min_available_gb):
        raise MemoryError(
            f"[MEMORY-GUARD] {where}: available RAM={available:.2f} GiB, "
            f"below limit={float(min_available_gb):.2f} GiB. "
            "Stopping before system OOM."
        )

def _video_signature(path):
    path = os.path.abspath(path)
    st = os.stat(path)
    return {
        "path": path,
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
    }

def _atomic_json_dump(path, payload):
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)

def _load_locate_cache(path, expected_signature):
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("signature") != expected_signature:
            print("[LOCATE-CACHE] signature changed; ignoring stale cache.")
            return {}
        frames = payload.get("frames", {})
        out = {int(k): v for k, v in frames.items()}
        print(f"[LOCATE-CACHE] resumed {len(out)} keyframe(s) from {path}")
        return out
    except Exception as exc:
        print(f"[LOCATE-CACHE] cannot read cache; starting fresh: {exc}")
        return {}

def _save_locate_cache(path, signature, frames):
    if not path:
        return
    payload = {
        "version": 1,
        "signature": signature,
        "frames": {str(int(k)): v for k, v in sorted(frames.items())},
    }
    _atomic_json_dump(path, payload)
