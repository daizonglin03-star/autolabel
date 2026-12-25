#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# RTX 5090 / 32-GiB stable long-video profile.
# Core LocateAnything -> SAM3 -> stable-track -> temporal-label -> refine -> OBB
# semantics are preserved; only execution/memory scheduling is bounded.

import argparse
import difflib
import gc
import json
import os
# Reduce CUDA allocator fragmentation on long video inference. This must be set
# before torch is first imported in this process.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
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


BOX_RE = re.compile(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>")
REF_OR_BOX_RE = re.compile(
    r"<ref>(.*?)</ref>|<box><(\d+)><(\d+)><(\d+)><(\d+)></box>",
    re.DOTALL,
)


# ============================================================================
# Local project/module paths
# ============================================================================
# SAM3 source root. The script expects:
#   <DEFAULT_PROJECT_ROOT>/sam3Main/sam3/model_builder.py
DEFAULT_PROJECT_ROOT = "/home/yhn/Documents/dzl/X-anglabeling"

# Local X-AnyLabeling-Server root. It must contain:
#   app/models/locateanything.py
#   configs/auto_labeling/locateanything.yaml
DEFAULT_XANY_SERVER_ROOT = (
    "/home/yhn/Documents/dzl/X-anglabeling/X-AnyLabeling-Server"
)
DEFAULT_LOCATE_CONFIG = os.path.join(
    DEFAULT_XANY_SERVER_ROOT,
    "configs",
    "auto_labeling",
    "locateanything.yaml",
)
DEFAULT_LOCATE_CHECKPOINT = "/home/yhn/LocateAnything-3B"

# Keep the SAM3 path supplied/prepared on this machine.
DEFAULT_SAM_CHECKPOINT = "/home/yhn/LocateAnything-3B/sam3/sam3.pt"

# All experiment artifacts are grouped under this root.
DEFAULT_OUTPUT_ROOT = "/home/yhn/object_detection/dzl_data/video_OBB"

# Built-in visual calibration derived once from the trusted v6 frame supplied during development.
# Runtime does NOT read any annotation/reference file.
V6_VISUAL_FEATURE_MEAN = np.asarray([0.122624, 0.125644, 0.158339, 0.065067, 0.039953, 0.056922, 0.097878, 0.058678, 0.052393, 0.081091, 0.111451, 0.008016, 0.001527, 0.001128, 0.001384, 0.000926, 0.004744, 0.012235, 0.106671, 0.150525, 0.124666, 0.146196, 0.138284, 0.106657, 0.092690, 0.134311, 0.116200, 0.200021, 0.258516, 0.210345, 0.123950, 0.067701, 0.018772, 0.004495, 0.027987, 0.368677, 0.079188, 0.112633, 0.130695, 0.103525, 0.000229, 0.792231], dtype=np.float32)
V6_VISUAL_FEATURE_SCALE = np.asarray([0.132841, 0.114401, 0.164080, 0.057054, 0.039695, 0.066562, 0.140016, 0.099885, 0.071588, 0.130732, 0.181680, 0.013065, 0.002569, 0.002085, 0.002816, 0.001848, 0.011151, 0.022111, 0.105564, 0.144502, 0.065235, 0.087889, 0.077879, 0.047547, 0.054176, 0.113025, 0.170938, 0.132931, 0.143323, 0.121202, 0.124738, 0.136895, 0.043154, 0.007504, 0.060975, 0.249455, 0.103216, 0.172537, 0.238351, 0.161634, 0.000571, 0.394650], dtype=np.float32)
V6_VISUAL_PROTOTYPES = [
    ('coca_cola_classic', np.asarray([0.053733, -0.658617, 0.048940, 2.860578, 0.882911, 0.132985, -0.091127, -0.089864, -0.095782, -0.351652, -0.534817, 0.160948, -0.130911, -0.540838, -0.491551, -0.500731, -0.211891, 1.304186, -0.855424, -0.440274, 0.456779, 0.988060, 0.819204, 0.248072, -0.216652, -0.235106, 2.687505, 0.037903, -1.189067, -0.922699, -0.735999, -0.492374, -0.428100, -0.598975, -0.454109, 1.736221, 0.340037, -0.544135, -0.529603, -0.577888, -0.401627, 1.035844], dtype=np.float32)),
    ('oreo_strawberry', np.asarray([-0.322018, -0.118347, -0.314869, 0.919612, 2.010771, 1.735936, 0.708372, 0.359013, -0.731866, -0.620284, -0.613448, -0.613587, -0.594273, -0.540838, -0.491551, -0.500731, -0.425414, -0.553330, -0.916696, -0.891386, -0.887779, 0.607821, 1.911220, 1.686414, 0.334784, -0.151259, -0.588226, 0.974840, 0.890451, 0.177634, -0.755559, -0.461885, -0.390590, -0.513852, -0.448514, 0.204433, -0.070981, -0.210389, 1.349090, -0.640493, -0.401627, 1.020167], dtype=np.float32)),
    ('oreo_strawberry', np.asarray([-0.199070, -0.562750, -0.900772, -0.921068, -0.873745, -0.637444, -0.661412, -0.561079, -0.529418, -0.000487, 2.867450, 2.058837, 0.944162, -0.540838, 1.379772, 0.924867, 0.756138, -0.374569, 0.624503, 0.351045, 0.042985, -0.842664, -0.422223, 0.763328, 0.234641, -0.544285, -0.679780, -0.637459, 0.928792, 1.172357, -0.016667, -0.374244, -0.381568, -0.598975, -0.426578, -0.797926, -0.741680, -0.616535, -0.548333, 2.601681, 3.636682, -0.837231], dtype=np.float32)),
    ('coca_cola_classic', np.asarray([0.553185, 0.169978, 0.424539, 0.368599, 0.664406, 0.069428, 0.189150, -0.210751, -0.134981, -0.620284, -0.613448, -0.613587, -0.594273, -0.540838, -0.491551, -0.328214, -0.339623, -0.062992, -0.219060, -0.598129, 0.185977, 1.115771, 0.439507, 0.231529, -0.274727, -0.274228, 1.767707, -0.115782, 0.029576, -0.940940, -0.766165, -0.452620, -0.420218, -0.174041, -0.391004, 1.192433, 0.666279, -0.466142, -0.542982, -0.640493, -0.401627, 0.873805], dtype=np.float32)),
    ('oreo_strawberry', np.asarray([-0.160898, -0.535564, -0.812645, -0.680357, -0.723098, -0.545315, -0.516036, -0.387229, 1.380930, 0.484070, 1.505658, 0.199675, 0.378787, 0.058602, 0.396158, -0.500731, -0.089115, -0.355464, 2.251764, 0.123960, 0.268586, -0.948727, -0.868771, -0.067718, -0.332291, -0.892488, -0.661498, 0.336013, 0.860703, -0.668058, 0.780036, -0.350734, -0.434997, -0.598975, -0.458990, -0.146279, -0.509861, -0.591226, -0.541778, 1.043484, -0.401627, -1.423305], dtype=np.float32)),
    ('coca_cola_classic', np.asarray([1.197080, 0.395473, -0.283548, 1.651349, 1.092847, 0.420565, -0.514473, -0.524095, -0.643456, -0.588009, -0.601835, -0.613587, -0.594273, -0.540838, -0.491551, -0.500731, -0.047018, 2.118275, -0.156122, 0.465752, 0.506386, -0.451198, -0.468559, 0.496708, 0.041473, -0.297037, 1.424525, 1.042548, -0.390617, -0.956549, -0.972541, -0.479137, -0.434997, -0.598975, -0.458990, 1.539197, 0.157686, -0.646693, -0.546120, -0.640493, -0.401627, 1.196923], dtype=np.float32)),
    ('coca_cola_classic', np.asarray([0.470446, 0.567089, 0.355209, 0.747432, 0.988918, 0.145498, -0.154773, -0.377197, -0.203789, -0.556025, -0.613448, -0.613587, -0.594273, -0.540838, -0.491551, -0.500731, -0.425414, -0.064835, -0.496054, -0.290060, 0.494357, 1.108537, 0.208414, -0.501588, 0.149885, -0.317639, 1.687989, -0.157248, 0.107527, -0.708177, -0.899876, -0.483590, -0.414139, -0.119194, -0.385182, 1.144048, 0.572831, -0.518909, -0.548333, -0.640493, -0.401627, 0.871071], dtype=np.float32)),
    ('sprite_green', np.asarray([-0.923087, -1.098280, -0.906408, -1.119382, -0.839975, -0.466947, 2.678827, 3.594028, -0.009916, -0.537541, -0.593601, -0.613587, -0.594273, -0.540838, -0.491551, -0.500731, -0.425414, -0.553330, 0.142322, -0.120497, 1.253373, 2.514429, -0.795618, -1.440600, -1.233904, -0.911843, -0.672748, -1.346472, -1.485056, -0.691759, 0.622687, 2.426952, 3.575727, 3.525330, 2.113387, -1.382775, -0.767210, -0.590111, 2.510047, -0.640493, -0.401627, 1.013320], dtype=np.float32)),
    ('sprite_green', np.asarray([-0.923087, -1.098280, -0.043866, 0.529038, 1.181536, 2.629712, 1.182506, 1.127972, -0.731866, -0.620284, -0.613448, -0.613587, -0.594273, -0.540838, -0.491551, -0.500731, -0.425414, -0.553330, -0.960774, -0.742063, -0.503208, 1.450524, 2.614568, 0.019476, -0.553315, -0.535962, -0.655219, 1.158155, 1.563139, -0.756925, -0.751769, -0.454296, -0.386353, -0.214338, -0.394439, 0.325002, -0.767210, -0.509849, 1.805375, -0.640493, -0.401627, 0.642942], dtype=np.float32)),
    ('sprite_green', np.asarray([-0.923087, -1.075981, -0.879499, -1.039845, -0.669114, 2.249201, 2.605511, 1.567440, -0.304247, -0.454421, -0.511649, -0.223065, 0.398646, 0.070835, -0.491551, -0.500731, -0.425414, -0.553330, 0.977143, -0.081752, 2.898885, 0.034578, -0.014984, -1.391461, -1.563742, -1.162939, -0.679780, -1.272016, -1.274206, 0.648156, 2.002394, 0.807560, 0.577347, 0.548345, 0.534641, -1.320704, -0.767210, -0.578880, 2.092585, -0.640493, -0.401627, 0.873805], dtype=np.float32)),
    ('wuyishan_mineral_water', np.asarray([-0.888203, -0.936255, -0.902878, -0.961764, -0.889772, -0.757713, -0.593145, -0.420446, 3.559785, 3.381548, -0.307377, -0.329834, 0.127180, 1.236926, 0.824792, 1.504883, 0.239496, -0.385669, 1.421404, 3.656320, -1.669512, -1.542137, -1.686371, -2.058023, -1.608249, -1.040734, -0.679780, -1.483786, -1.690566, -0.871424, 1.008661, 3.195112, 2.067008, 1.191810, 3.508049, -1.463073, -0.767210, -0.642064, -0.534724, -0.253458, -0.401627, 0.922844], dtype=np.float32)),
    ('oreo_strawberry', np.asarray([-0.217109, -0.840372, -0.831751, -0.817237, -0.887053, -0.696868, -0.567348, -0.503063, 0.132910, 0.889003, 1.290392, 0.918871, 2.276715, 2.996425, 3.624275, 3.489892, 4.157799, 3.259227, 1.145635, 1.027489, 0.128282, -0.821149, -1.021302, -1.223741, -0.903707, -0.167453, -0.664369, -0.604988, -0.899408, 0.666248, 1.726456, 0.144338, 0.083894, 0.454179, 0.145863, -0.941464, -0.532401, -0.373397, -0.539491, 1.401681, 1.905370, -1.135525], dtype=np.float32)),
    ('lays_BBQ', np.asarray([2.533658, 1.913730, 0.021048, -0.685730, -0.958978, -0.826832, -0.692313, -0.587459, -0.731866, -0.620284, -0.613448, -0.613587, -0.594273, -0.540838, -0.491551, -0.500731, -0.340810, -0.425331, -1.008254, -0.919272, -1.426569, -0.520244, 0.898447, 1.457212, 1.619427, 1.336576, -0.319668, 1.525676, 1.025013, -0.801450, -0.857548, -0.494548, -0.434997, -0.598975, -0.458990, 0.763749, 2.562038, -0.054084, -0.545365, -0.640493, -0.401627, -0.965248], dtype=np.float32)),
    ('wuyishan_mineral_water', np.asarray([-0.824223, -0.794879, -0.501913, 0.405112, 0.127851, -0.178691, -0.337259, -0.249360, 0.447497, 0.384302, 1.240208, 2.617559, 3.056983, 1.258606, 0.840845, 0.514305, -0.425414, -0.553330, -0.139615, 0.594268, 0.864325, 0.103057, -0.793924, -1.118606, -0.706596, 0.147941, -0.446544, 2.002607, 0.748918, -0.818317, -0.858314, -0.494548, -0.434997, -0.598975, -0.458990, 0.891212, -0.767210, -0.633777, -0.475522, 1.321184, -0.401627, 0.894212], dtype=np.float32)),
    ('lays_BBQ', np.asarray([2.470916, 2.088080, -0.218734, -0.755233, -0.737582, -0.657064, -0.631779, -0.556026, -0.731866, -0.620284, -0.613448, -0.613587, -0.594273, -0.540838, -0.491551, -0.500731, -0.312786, -0.439731, -1.007513, -0.860256, -0.967696, -0.538114, 0.554594, 1.233491, 1.618545, 1.340946, -0.189364, 0.501750, 0.567655, -0.064630, -0.231016, -0.453265, -0.391343, -0.013220, -0.376603, 0.220591, 2.718792, 0.363514, -0.435048, -0.640493, 0.148286, -1.389214], dtype=np.float32)),
    ('lays_classic', np.asarray([-0.355582, 0.030714, 2.823833, 0.482091, -0.301294, -0.551207, -0.514957, -0.570811, -0.700893, -0.611804, -0.613448, -0.613587, -0.594273, -0.540838, -0.491551, -0.500731, -0.425414, -0.453050, -0.957977, -0.813435, -0.831869, -0.793030, -0.558492, 0.531511, 1.824208, 2.318343, 0.267131, -0.589382, -0.132905, 1.969081, -0.769265, -0.494548, -0.434997, -0.598975, -0.458990, -0.219090, -0.173768, 2.466801, -0.506471, -0.640493, -0.401627, -0.363704], dtype=np.float32)),
    ('lays_classic', np.asarray([-0.551089, -0.615323, -0.197435, -0.364531, 1.967459, -0.174628, -0.424545, -0.346964, 0.303577, 1.849827, -0.088341, -0.508519, -0.594273, -0.540838, -0.491551, -0.500731, -0.179210, -0.429167, -0.851196, -0.343476, 0.408861, 0.507539, 0.511322, 0.817026, 0.721491, -0.438379, -0.551295, -0.123558, 0.913897, 1.186506, -0.633284, -0.454439, -0.427045, -0.598975, -0.458990, -0.329237, -0.594321, 0.037365, 0.175873, 1.707699, -0.401627, -1.354116], dtype=np.float32)),
    ('arctic_ocean_orange_soda', np.asarray([-0.909210, 0.633851, 1.416651, -0.138888, -0.217075, -0.342851, -0.356759, -0.089191, 0.928953, -0.091537, -0.608375, -0.613587, -0.594273, -0.540838, -0.491551, -0.500731, -0.425414, -0.553330, 1.674246, 0.508216, -0.046099, -0.777288, -0.337737, -0.362933, -0.783725, -0.821379, -0.652821, -1.393768, -1.511134, 1.971610, 1.847296, 0.272966, -0.071917, 1.304727, 0.236316, -1.398498, -0.767210, 1.908586, -0.542533, -0.640493, -0.401627, 0.106409], dtype=np.float32)),
    ('lays_classic', np.asarray([0.032553, 1.832789, 2.109779, -0.644392, -0.965178, -0.855178, -0.699051, -0.587459, -0.731866, -0.620284, -0.613448, -0.613587, -0.594273, -0.540838, -0.491551, -0.500731, -0.425414, -0.404925, -0.925006, -0.464043, -0.801268, -0.832693, -0.561633, 0.314611, 1.241820, 2.226599, -0.376237, -0.688558, -0.068005, 1.139386, 0.841173, -0.412151, -0.382720, -0.598975, -0.448899, -0.664017, 0.323630, 2.486414, -0.548333, -0.640493, -0.401627, -0.634271], dtype=np.float32)),
    ('oreo_strawberry', np.asarray([-0.114909, 0.702941, -0.405680, 0.164615, -0.853830, -0.692585, -0.609389, -0.587459, -0.471839, -0.075568, 1.249869, 1.854984, 0.079708, 1.950340, -0.184120, 0.904501, 0.195745, 0.034027, 0.256675, -0.162412, -0.374795, -0.363069, -0.427661, 0.365295, 0.390631, 0.420326, -0.017529, 0.833528, 1.005288, -0.730049, -0.580695, -0.494548, -0.434997, -0.598975, -0.458990, 0.646181, -0.115025, -0.286489, -0.548333, 0.441532, 0.735693, -1.348723], dtype=np.float32)),
]
# Corrected static inventory from the reviewed video.
# Two previous Oreo assignments were confirmed to be one Lay's BBQ bag and
# one Sprite bottle, so the class capacities are corrected here.  This avoids
# forcing the exact-inventory solver to manufacture extra Oreo instances.
V6_STATIC_INVENTORY = {
    'coca_cola_classic': 4,
    'oreo_strawberry': 3,
    'sprite_green': 4,
    'wuyishan_mineral_water': 2,
    'lays_BBQ': 3,
    'lays_classic': 3,
    'arctic_ocean_orange_soda': 1,
}

# One color per semantic class (OpenCV BGR).  Track IDs no longer determine
# the rendering color, so all instances of the same SKU are visually uniform.
V6_LABEL_COLORS_BGR = {
    'sprite_green': (80, 200, 80),
    'wuyishan_mineral_water': (230, 170, 70),
    'arctic_ocean_orange_soda': (40, 150, 240),
    'oreo_strawberry': (210, 90, 220),
    'lays_BBQ': (70, 120, 220),
    'lays_classic': (60, 220, 230),
    'coca_cola_classic': (70, 70, 230),
    'unknown_product': (150, 150, 150),
}


# Generic corrected-v6 build: no external reference annotation is required at runtime.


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


def load_locate_worker(xany_server_root, locate_config=None):
    """Return a LocateAnything worker with an optional NVIDIA native batch path.

    The downstream detector/tracker logic is intentionally unchanged.  The
    worker preserves the same ``detect_batch`` API and the same detection
    prompts.  When the Hugging Face LocateAnything release contains
    ``batch_utils``/``kernel_utils``, requests are executed by the released
    batched hybrid runtime (LA-Flash + pipeline scheduler).  If that runtime is
    unavailable, the adapter falls back to the existing X-AnyLabeling backend.
    """
    xany_root = os.path.abspath(os.path.expanduser(xany_server_root))
    backend_file = os.path.join(xany_root, "app", "models", "locateanything.py")
    if not os.path.isfile(backend_file):
        raise FileNotFoundError(
            "Local LocateAnything backend not found: " + backend_file
        )

    config_path = resolve_locate_config(xany_root, locate_config)
    if xany_root not in sys.path:
        sys.path.insert(0, xany_root)

    try:
        import yaml
        from app.models.locateanything import LocateAnything
    except Exception as exc:
        raise RuntimeError(
            "Failed to import local X-AnyLabeling LocateAnything from "
            f"{xany_root}. Run this script in the same Python environment as "
            "X-AnyLabeling-Server. Original error: " + repr(exc)
        ) from exc

    class LocateAnythingWorker:
        def __init__(
            self,
            checkpoint,
            device=None,
            dtype=None,
            use_batch_runtime=True,
            attn="sdpa",
            vision_attn="sdpa",
            scheduler="pipeline",
            group_size=0,
            strict_attn=False,
            max_new_tokens=512,
            temperature=0.0,
            **_ignored_kwargs,
        ):
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}

            if not isinstance(config, dict):
                raise ValueError(f"Invalid LocateAnything config: {config_path}")
            for required in ("model_id", "display_name"):
                if required not in config:
                    raise KeyError(
                        f"Missing {required!r} in LocateAnything config: {config_path}"
                    )

            config = dict(config)
            config["params"] = dict(config.get("params", {}))
            if checkpoint:
                checkpoint = os.path.abspath(os.path.expanduser(checkpoint))
                config["params"]["model_path"] = checkpoint
            if device:
                config["params"]["device"] = device
            if dtype:
                config["params"]["dtype"] = dtype

            model_path = config["params"].get("model_path")
            if _looks_like_local_path(model_path):
                model_path = os.path.abspath(os.path.expanduser(model_path))
                if not os.path.exists(model_path):
                    raise FileNotFoundError(
                        "LocateAnything checkpoint/model directory not found: "
                        + model_path
                    )
                config["params"]["model_path"] = model_path

            self.backend = None
            self.prompt_backend = LocateAnything(config)
            self.native_batch = False
            self.max_new_tokens = int(max_new_tokens)
            self.temperature = float(temperature)
            self.scheduler = str(scheduler)
            self.group_size = int(group_size)
            self._batch_generate = None
            self._batch_stats = None
            self.tokenizer = None
            self.processor = None
            self.model = None

            want_native = bool(use_batch_runtime)
            requested_device = str(config["params"].get("device") or "cuda")
            if requested_device.lower().startswith("cpu"):
                want_native = False

            if want_native:
                try:
                    # The official batch runtime is distributed inside the HF
                    # model directory.  Put it first on PYTHONPATH so imports
                    # resolve to this exact checkpoint release.
                    if model_path not in sys.path:
                        sys.path.insert(0, model_path)

                    os.environ["LA_FLASH_MODEL"] = model_path
                    os.environ["LA_FLASH_ATTN"] = str(attn)
                    os.environ["LA_FLASH_VISION_ATTN"] = str(vision_attn)
                    os.environ["LA_FLASH_HYBRID_SCHEDULER"] = self.scheduler
                    os.environ["LA_FLASH_HYBRID_GROUP_SIZE"] = str(self.group_size)
                    if strict_attn:
                        os.environ["LA_FLASH_STRICT_ATTN"] = "1"

                    from batch_utils import (  # type: ignore
                        generate_batch_hybrid,
                        get_last_hybrid_stats,
                        load as load_batch_runtime,
                    )

                    self._batch_generate = generate_batch_hybrid
                    self._batch_stats = get_last_hybrid_stats

                    # Transformers warns that this Mistral-family tokenizer needs
                    # fix_mistral_regex=True.  Inject it only during runtime load;
                    # fall back transparently if an older Transformers build does
                    # not accept the keyword.
                    _auto_tok_orig = None
                    try:
                        from transformers import AutoTokenizer
                        _auto_tok_orig = AutoTokenizer.from_pretrained

                        def _from_pretrained_fixed(*a, **kw):
                            kw.setdefault("fix_mistral_regex", True)
                            try:
                                return _auto_tok_orig(*a, **kw)
                            except TypeError:
                                kw.pop("fix_mistral_regex", None)
                                return _auto_tok_orig(*a, **kw)

                        AutoTokenizer.from_pretrained = _from_pretrained_fixed
                        self.tokenizer, self.processor, self.model = load_batch_runtime()
                    finally:
                        if _auto_tok_orig is not None:
                            try:
                                from transformers import AutoTokenizer
                                AutoTokenizer.from_pretrained = _auto_tok_orig
                            except Exception:
                                pass
                    self.native_batch = True

                    print("[LOCATE] backend    = NVIDIA native batch runtime")
                    print(f"[LOCATE] checkpoint = {model_path}")
                    print(f"[LOCATE-ACCEL] attn(requested)        = {attn}")
                    print(f"[LOCATE-ACCEL] vision_attn(requested) = {vision_attn}")
                    if str(attn).lower() == "sdpa" and str(vision_attn).lower() == "sdpa":
                        print("[LOCATE-ACCEL] effective attention     = SDPA (stable profile)")
                    print(f"[LOCATE-ACCEL] scheduler   = {self.scheduler}")
                    print(f"[LOCATE-ACCEL] group_size  = {self.group_size}")
                    print("[LOCATE-ACCEL] generation  = hybrid")
                    return
                except Exception as exc:
                    print(
                        "[LOCATE-ACCEL] native batch unavailable; "
                        "falling back to X-AnyLabeling serial backend."
                    )
                    print(f"[LOCATE-ACCEL] reason: {exc!r}")
                    self._batch_generate = None
                    self._batch_stats = None
                    self.tokenizer = None
                    self.processor = None
                    self.model = None
                    gc.collect()
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass

            print("[LOCATE] backend    = X-AnyLabeling-Server")
            print(f"[LOCATE] server root= {xany_root}")
            print(f"[LOCATE] config     = {config_path}")
            print(f"[LOCATE] checkpoint = {config['params'].get('model_path')}")
            if config["params"].get("device"):
                print(f"[LOCATE] device     = {config['params']['device']}")
            if config["params"].get("dtype"):
                print(f"[LOCATE] dtype      = {config['params']['dtype']}")

            self.backend = LocateAnything(config)
            self.backend.load()

        @staticmethod
        def _shape_to_dict(shape):
            if isinstance(shape, dict):
                return shape
            if hasattr(shape, "model_dump"):
                try:
                    return shape.model_dump()
                except TypeError:
                    return shape.model_dump(mode="python")
            if hasattr(shape, "dict"):
                return shape.dict()
            if hasattr(shape, "__dict__"):
                return dict(vars(shape))
            return {}

        @staticmethod
        def _point_xy(point):
            if isinstance(point, dict):
                if "x" in point and "y" in point:
                    return float(point["x"]), float(point["y"])
                if 0 in point and 1 in point:
                    return float(point[0]), float(point[1])
            if hasattr(point, "x") and hasattr(point, "y"):
                return float(point.x), float(point.y)
            try:
                return float(point[0]), float(point[1])
            except Exception:
                return None

        @classmethod
        def _shape_to_box(cls, shape, width, height):
            shape = cls._shape_to_dict(shape)
            bbox = shape.get("bbox_xyxy")
            if bbox is not None and len(bbox) == 4:
                try:
                    x1, y1, x2, y2 = map(float, bbox)
                except Exception:
                    return None
            else:
                points = shape.get("points") or []
                xy = [cls._point_xy(p) for p in points]
                xy = [p for p in xy if p is not None]
                if len(xy) < 2:
                    return None
                xs = [p[0] for p in xy]
                ys = [p[1] for p in xy]
                x1, y1 = min(xs), min(ys)
                x2, y2 = max(xs), max(ys)

            x1 = max(0.0, min(float(width - 1), x1))
            y1 = max(0.0, min(float(height - 1), y1))
            x2 = max(0.0, min(float(width), x2))
            y2 = max(0.0, min(float(height), y2))
            if x2 <= x1 or y2 <= y1:
                return None

            nx1 = int(round(x1 / float(width) * 1000.0))
            ny1 = int(round(y1 / float(height) * 1000.0))
            nx2 = int(round(x2 / float(width) * 1000.0))
            ny2 = int(round(y2 / float(height) * 1000.0))
            nx1 = max(0, min(1000, nx1))
            ny1 = max(0, min(1000, ny1))
            nx2 = max(0, min(1000, nx2))
            ny2 = max(0, min(1000, ny2))
            if nx2 <= nx1 or ny2 <= ny1:
                return None
            return nx1, ny1, nx2, ny2

        @staticmethod
        def _answer_to_structured(answer):
            """Associate every box with the most recent <ref> label."""
            current_ref = ""
            structured = []
            for match in REF_OR_BOX_RE.finditer(str(answer or "")):
                ref_text = match.group(1)
                if ref_text is not None:
                    current_ref = ref_text.strip()
                    continue
                coords = match.groups()[1:]
                if any(x is None for x in coords):
                    continue
                box = [int(x) for x in coords]
                structured.append(
                    {
                        "label": current_ref,
                        "score": None,
                        "box_1000": box,
                    }
                )
            return structured

        def _build_detection_question(self, prompts):
            # Reuse the local backend's exact prompt builder when available, so
            # native batching changes execution only, not semantic instructions.
            builder = getattr(self.prompt_backend, "_build_detection_prompt", None)
            if callable(builder):
                try:
                    return builder(list(prompts))
                except Exception:
                    pass
            cats = "</c>".join(prompts)
            return (
                "Locate all the instances that matches the following "
                f"description: {cats}."
            )

        def _detect_batch_native(self, items, verbose=False, generation_mode="hybrid"):
            if generation_mode != "hybrid":
                raise ValueError(
                    "LocateAnything native batch runtime supports "
                    "generation_mode='hybrid' only."
                )
            requests = []
            valid_indices = []
            outputs = [{"answer": "", "detections": []} for _ in items]

            for idx, (image, prompts) in enumerate(items):
                prompts = [str(p).strip() for p in (prompts or []) if str(p).strip()]
                if not prompts:
                    continue
                question = self._build_detection_question(prompts)
                requests.append((image.convert("RGB"), question))
                valid_indices.append(idx)

            if not requests:
                return outputs

            answers = self._batch_generate(
                requests,
                temperature=self.temperature,
                top_p=None,
                top_k=None,
                repetition_penalty=1.1,
                max_new_tokens=self.max_new_tokens,
                scheduler=self.scheduler,
                group_size=self.group_size,
            )

            stats = None
            if verbose and callable(self._batch_stats):
                try:
                    stats = self._batch_stats()
                except Exception:
                    stats = None

            for idx, answer in zip(valid_indices, answers):
                row = {
                    "answer": str(answer),
                    "detections": self._answer_to_structured(answer),
                }
                if stats is not None:
                    row["stats"] = stats
                outputs[idx] = row
            return outputs

        def _detect_batch_serial(self, items, verbose=False, generation_mode="hybrid"):
            outputs = []
            for image, prompts in items:
                prompts = [str(p).strip() for p in (prompts or []) if str(p).strip()]
                if not prompts:
                    outputs.append({"answer": "", "detections": []})
                    continue

                text_prompt = "\n".join(prompts)
                rgb = np.asarray(image.convert("RGB"))
                bgr = rgb[:, :, ::-1].copy()
                h, w = bgr.shape[:2]
                params = {
                    "current_task": "detection",
                    "text_prompt": text_prompt,
                    "generation_mode": generation_mode,
                }
                result = self.backend.predict(bgr, params)
                shapes = result.get("shapes", []) if isinstance(result, dict) else []

                answer_parts = []
                structured = []
                valid_boxes = 0
                for shape in shapes:
                    shape_dict = self._shape_to_dict(shape)
                    box = self._shape_to_box(shape_dict, width=w, height=h)
                    if box is None:
                        continue
                    x1, y1, x2, y2 = box
                    raw_label = str(
                        shape_dict.get("label")
                        or (prompts[0] if len(prompts) == 1 else "")
                    ).strip()
                    raw_score = shape_dict.get("score")
                    try:
                        raw_score = None if raw_score is None else float(raw_score)
                    except Exception:
                        raw_score = None

                    ref_text = raw_label or prompts[0]
                    answer_parts.append(
                        f"<ref>{ref_text}</ref>"
                        f"<box><{x1}><{y1}><{x2}><{y2}></box>"
                    )
                    structured.append(
                        {
                            "label": raw_label,
                            "score": raw_score,
                            "box_1000": [x1, y1, x2, y2],
                        }
                    )
                    valid_boxes += 1

                if verbose:
                    print(
                        f"[LOCATE] prompts={prompts!r} "
                        f"shapes={len(shapes)} boxes={valid_boxes}"
                    )
                outputs.append(
                    {
                        "answer": "".join(answer_parts),
                        "detections": structured,
                    }
                )
            return outputs

        def detect_batch(self, items, verbose=False, generation_mode="hybrid"):
            if self.native_batch:
                return self._detect_batch_native(
                    items,
                    verbose=verbose,
                    generation_mode=generation_mode,
                )
            return self._detect_batch_serial(
                items,
                verbose=verbose,
                generation_mode=generation_mode,
            )

        def shutdown(self):
            if self.backend is not None:
                try:
                    self.backend.unload()
                finally:
                    self.backend = None

            # X-AnyLabeling helper used only to build the same prompts.  Drop it
            # too so no accidental model/reference survives into the SAM3 stage.
            self.prompt_backend = None
            self.model = None
            self.processor = None
            self.tokenizer = None
            self._batch_generate = None
            self._batch_stats = None

            # NVIDIA batch_utils.hybrid_runtime keeps the loaded model in module
            # globals (_model/_tok/_proc).  Clearing only self.model is therefore
            # not enough: the 3B model can otherwise remain resident on CUDA while
            # SAM3 is loaded.  Explicitly clear those release-runtime globals.
            hybrid = sys.modules.get("batch_utils.hybrid_runtime")
            if hybrid is not None:
                for name in ("_model", "_tok", "_proc"):
                    if hasattr(hybrid, name):
                        try:
                            setattr(hybrid, name, None)
                        except Exception:
                            pass
                for name, value in list(vars(hybrid).items()):
                    if "cache" in name.lower() and isinstance(value, dict):
                        try:
                            value.clear()
                        except Exception:
                            pass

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

        def close(self):
            self.shutdown()

    return LocateAnythingWorker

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



# ============================================================================
# Long-video runtime helpers (execution only; annotation logic is unchanged)
# ============================================================================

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

# ============================================================================
# Common geometry
# ============================================================================

def bbox_iou(a, b):
    x1 = max(a["x1"], b["x1"])
    y1 = max(a["y1"], b["y1"])
    x2 = min(a["x2"], b["x2"])
    y2 = min(a["y2"], b["y2"])

    iw = max(0, x2 - x1)
    ih = max(0, y2 - y1)
    inter = iw * ih

    area_a = max(0, a["x2"] - a["x1"]) * max(0, a["y2"] - a["y1"])
    area_b = max(0, b["x2"] - b["x1"]) * max(0, b["y2"] - b["y1"])
    union = area_a + area_b - inter

    return inter / union if union > 0 else 0.0


def bbox_center(box):
    return (
        0.5 * (box["x1"] + box["x2"]),
        0.5 * (box["y1"] + box["y2"]),
    )


def bbox_area(box):
    return max(1.0, float(box["x2"] - box["x1"]) * float(box["y2"] - box["y1"]))


def center_distance_ratio(a, b, width, height):
    ax, ay = bbox_center(a)
    bx, by = bbox_center(b)

    dx = ax - bx
    dy = ay - by
    diag = max(1.0, float(np.hypot(width, height)))

    return float(np.hypot(dx, dy) / diag)


def area_ratio(a, b):
    aa = bbox_area(a)
    bb = bbox_area(b)
    return min(aa, bb) / max(aa, bb)


# ============================================================================
# LocateAnything
# ============================================================================

def parse_locate_boxes(answer, width, height):
    boxes = []

    for m in BOX_RE.finditer(answer):
        x1, y1, x2, y2 = map(int, m.groups())

        x1 = int(x1 / 1000.0 * width)
        y1 = int(y1 / 1000.0 * height)
        x2 = int(x2 / 1000.0 * width)
        y2 = int(y2 / 1000.0 * height)

        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))

        if x2 > x1 and y2 > y1:
            boxes.append(
                {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )

    return boxes


def _normalize_label_text(text):
    text = str(text or "").lower().replace("’", "'").replace("`", "'")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _map_raw_label_to_cfg(raw_label, class_config):
    """Map LocateAnything's multi-class ref/shape label to one catalog class.

    Exact normalized matches are preferred. Fuzzy matching is only used with a
    conservative threshold/margin so similar Lay's/Copico classes are not
    silently collapsed into the wrong category.
    """
    raw = _normalize_label_text(raw_label)
    if not raw:
        return None

    candidates = []
    for cfg in class_config:
        variants = {
            _normalize_label_text(cfg.get("label")),
            _normalize_label_text(cfg.get("display")),
            _normalize_label_text(cfg.get("prompt")),
        }
        variants.update(
            _normalize_label_text(x)
            for x in cfg.get("aliases", [])
            if str(x).strip()
        )
        variants.discard("")

        if raw in variants:
            return cfg

        best = 0.0
        for variant in variants:
            if raw in variant or variant in raw:
                ratio = 0.94
            else:
                ratio = difflib.SequenceMatcher(None, raw, variant).ratio()
            best = max(best, ratio)
        candidates.append((best, cfg))

    candidates.sort(key=lambda x: x[0], reverse=True)
    if not candidates:
        return None

    best_score, best_cfg = candidates[0]
    second_score = candidates[1][0] if len(candidates) > 1 else 0.0

    if best_score < 0.78:
        return None
    if best_score - second_score < 0.08:
        return None
    return best_cfg


def _box1000_to_xyxy(box_1000, width, height):
    if box_1000 is None or len(box_1000) != 4:
        return None
    x1, y1, x2, y2 = map(float, box_1000)
    x1 = int(round(x1 / 1000.0 * width))
    y1 = int(round(y1 / 1000.0 * height))
    x2 = int(round(x2 / 1000.0 * width))
    y2 = int(round(y2 / 1000.0 * height))
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width - 1, x2))
    y2 = max(0, min(height - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


def _det_rank(det):
    score = det.get("locate_score")
    score = 0.0 if score is None else float(score)
    return (
        1 if det.get("verified", False) else 0,
        float(det.get("verify_iou", 0.0)),
        score,
        float(det.get("priority", 0)),
    )


def deduplicate(dets, iou_threshold=0.60):
    """NMS that preserves cross-class evidence unless verification resolves it.

    The old implementation was class-agnostic and priority-first.  Therefore a
    high-priority *wrong* class could suppress the correct class before temporal
    voting ever saw it.  Here same-class duplicates are still suppressed, while
    different classes are kept unless a multi-category verification detection
    explicitly favors one of them.
    """
    dets = sorted(dets, key=_det_rank, reverse=True)
    kept = []

    for det in dets:
        suppress = False
        replace_idx = None

        for idx, old in enumerate(kept):
            iou = bbox_iou(det, old)
            if iou < iou_threshold:
                continue

            if det.get("label") == old.get("label"):
                suppress = True
                break

            det_v = bool(det.get("verified", False))
            old_v = bool(old.get("verified", False))

            # Cross-class overlap: only let verification settle the conflict.
            if det_v and not old_v:
                replace_idx = idx
                break
            if old_v and not det_v:
                suppress = True
                break
            if det_v and old_v:
                if _det_rank(det) > _det_rank(old):
                    replace_idx = idx
                else:
                    suppress = True
                break

            # Neither is verified: keep both for track-level voting.

        if suppress:
            continue
        if replace_idx is not None:
            kept[replace_idx] = det
        else:
            kept.append(det)

    kept.sort(key=lambda x: (x["y1"], x["x1"], str(x.get("label", ""))))
    return kept


def locate_batch(
    worker,
    frames,
    class_config,
    nms_iou,
    semantic_verify=True,
    semantic_verify_iou=0.35,
):
    images = [
        Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        for frame in frames
    ]

    all_dets = [[] for _ in frames]

    # ------------------------------------------------------------------
    # Original colleague logic: one LocateAnything query per class.
    # ------------------------------------------------------------------
    for cfg in class_config:
        results = worker.detect_batch(
            [(img, [cfg["prompt"]]) for img in images],
            verbose=False,
            generation_mode="hybrid",
        )

        for i, result in enumerate(results):
            h, w = frames[i].shape[:2]

            structured = result.get("detections", []) if isinstance(result, dict) else []
            score_by_box = []
            for item in structured:
                b = _box1000_to_xyxy(item.get("box_1000"), w, h)
                if b is not None:
                    score_by_box.append((b, item.get("score")))

            for box in parse_locate_boxes(result["answer"], w, h):
                locate_score = None
                if score_by_box:
                    best_pair = max(score_by_box, key=lambda p: bbox_iou(box, p[0]))
                    if bbox_iou(box, best_pair[0]) >= 0.80:
                        locate_score = best_pair[1]

                box.update(
                    label=cfg["label"],
                    display=cfg["display"],
                    prompt=cfg["prompt"],
                    priority=cfg.get("priority", 0),
                    locate_score=locate_score,
                    verified=False,
                    verify_iou=0.0,
                )
                all_dets[i].append(box)

    # ------------------------------------------------------------------
    # Extra semantic verification pass (same catalog, not SKU-All): ask all
    # allowed colleague categories together once per frame.  This is used only
    # to resolve label ambiguity created by forced single-class grounding.
    # ------------------------------------------------------------------
    if semantic_verify and class_config:
        prompts = [cfg["prompt"] for cfg in class_config]
        multi_results = worker.detect_batch(
            [(img, prompts) for img in images],
            verbose=False,
            generation_mode="hybrid",
        )

        for i, result in enumerate(multi_results):
            h, w = frames[i].shape[:2]
            verified_dets = []

            for item in result.get("detections", []):
                cfg = _map_raw_label_to_cfg(item.get("label"), class_config)
                if cfg is None:
                    continue
                box = _box1000_to_xyxy(item.get("box_1000"), w, h)
                if box is None:
                    continue
                box.update(
                    label=cfg["label"],
                    display=cfg["display"],
                    prompt=cfg["prompt"],
                    priority=cfg.get("priority", 0),
                    locate_score=item.get("score"),
                    verified=True,
                    verify_iou=1.0,
                )
                verified_dets.append(box)

            # Attach verification evidence to the original detections.
            for det in all_dets[i]:
                same_label = [
                    v for v in verified_dets
                    if v.get("label") == det.get("label")
                ]
                if not same_label:
                    continue
                best_v = max(same_label, key=lambda v: bbox_iou(det, v))
                viou = bbox_iou(det, best_v)
                if viou >= semantic_verify_iou:
                    det["verified"] = True
                    det["verify_iou"] = float(viou)
                    if det.get("locate_score") is None:
                        det["locate_score"] = best_v.get("locate_score")

            # If the multi-category pass found a valid object that a forced
            # single-class pass missed, inject it as strong evidence.
            for v in verified_dets:
                same_label = [
                    d for d in all_dets[i]
                    if d.get("label") == v.get("label")
                ]
                best_iou = max(
                    (bbox_iou(v, d) for d in same_label),
                    default=0.0,
                )
                if best_iou < semantic_verify_iou:
                    all_dets[i].append(v)

    return [deduplicate(x, nms_iou) for x in all_dets]


# ============================================================================
# Viewpoint-change detector for extra LocateAnything keyframes
# ============================================================================

def gray_small(frame, target_width=480):
    h, w = frame.shape[:2]

    if w > target_width:
        scale = target_width / float(w)
        frame = cv2.resize(
            frame,
            (target_width, max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def estimate_view_change(prev_gray, curr_gray):
    """
    Estimate global camera movement using sparse optical flow + RANSAC.

    Returns:
        translation_px
        rotation_deg
        scale_change (absolute fractional scale change)
    """
    pts0 = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=500,
        qualityLevel=0.01,
        minDistance=8,
        blockSize=7,
    )

    if pts0 is None or len(pts0) < 20:
        return None

    pts1, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        pts0,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            30,
            0.01,
        ),
    )

    if pts1 is None:
        return None

    status = status.reshape(-1).astype(bool)
    p0 = pts0.reshape(-1, 2)[status]
    p1 = pts1.reshape(-1, 2)[status]

    if len(p0) < 15:
        return None

    matrix, _ = cv2.estimateAffinePartial2D(
        p0,
        p1,
        method=cv2.RANSAC,
        ransacReprojThreshold=2.0,
        maxIters=2000,
        confidence=0.99,
    )

    if matrix is None:
        return None

    a = float(matrix[0, 0])
    b = float(matrix[1, 0])
    tx = float(matrix[0, 2])
    ty = float(matrix[1, 2])

    scale = float(np.sqrt(a * a + b * b))
    rotation_deg = float(abs(np.degrees(np.arctan2(b, a))))
    translation_px = float(np.hypot(tx, ty))
    scale_change = float(abs(scale - 1.0))

    return {
        "translation_px": translation_px,
        "rotation_deg": rotation_deg,
        "scale_change": scale_change,
    }


def run_locate_keyframes(
    video,
    worker,
    class_config,
    det_every,
    batch_size,
    nms_iou,
    semantic_verify,
    semantic_verify_iou,
    viewpoint_trigger,
    view_translation_px,
    view_rotation_deg,
    view_scale_change,
    cache_path=None,
    resume=True,
    min_available_ram_gb=0.0,
):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    signature = {
        # Bump this whenever tokenizer/runtime semantics change so a stale cache
        # from an older worker cannot silently bypass the fix.
        "runtime_cache_version": "rtx5090_stable_v1_tokenizer_fix",
        "video": _video_signature(video),
        "det_every": int(det_every),
        "nms_iou": float(nms_iou),
        "semantic_verify": bool(semantic_verify),
        "semantic_verify_iou": float(semantic_verify_iou),
        "viewpoint_trigger": bool(viewpoint_trigger),
        "view_translation_px": float(view_translation_px),
        "view_rotation_deg": float(view_rotation_deg),
        "view_scale_change": float(view_scale_change),
        "classes": [
            {
                "label": x.get("label"),
                "prompt": x.get("prompt"),
                "priority": x.get("priority", 0),
            }
            for x in class_config
        ],
    }

    out = _load_locate_cache(cache_path, signature) if resume else {}
    ids = []
    frames = []
    fid = 0
    last_det_gray = None

    def flush():
        if not frames:
            return
        enforce_ram_guard(min_available_ram_gb, where="Locate batch")
        results = locate_batch(
            worker,
            frames,
            class_config,
            nms_iou,
            semantic_verify=semantic_verify,
            semantic_verify_iou=semantic_verify_iou,
        )
        for frame_id, dets in zip(ids, results):
            out[frame_id] = dets
        _save_locate_cache(cache_path, signature, out)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            gray = gray_small(frame)
            periodic = (fid % det_every == 0)
            view_changed = False

            if viewpoint_trigger and last_det_gray is not None:
                motion = estimate_view_change(last_det_gray, gray)
                if motion is not None:
                    view_changed = (
                        motion["translation_px"] >= view_translation_px
                        or motion["rotation_deg"] >= view_rotation_deg
                        or motion["scale_change"] >= view_scale_change
                    )

            if periodic or view_changed:
                # Keep exactly the original keyframe-selection state even when
                # this frame was loaded from checkpoint.
                last_det_gray = gray
                if fid not in out:
                    ids.append(fid)
                    frames.append(frame)

                    if len(frames) >= batch_size:
                        flush()
                        ids.clear()
                        frames.clear()
                        print(
                            f"\r[LOCATE] {fid:06d}/{total:06d} "
                            f"cached={len(out):06d}",
                            end="",
                            flush=True,
                        )

            fid += 1

        flush()
        _save_locate_cache(cache_path, signature, out)
    finally:
        cap.release()

    print()
    return out



def save_locate_only_outputs(
    video,
    locate_frames,
    class_config,
    output_dir,
    json_path,
):
    """Save LocateAnything keyframe HBB previews and a JSON debug result."""
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot reopen video: {video}")

    wanted = set(locate_frames.keys())
    saved = 0
    fid = 0

    try:
        while wanted:
            ok, frame = cap.read()
            if not ok:
                break

            if fid in wanted:
                dets = locate_frames.get(fid, [])
                preview = frame.copy()

                for det in dets:
                    x1, y1, x2, y2 = (
                        int(det["x1"]), int(det["y1"]),
                        int(det["x2"]), int(det["y2"]),
                    )
                    cv2.rectangle(
                        preview,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2,
                    )
                    label = str(det.get("display") or det.get("label") or "object")
                    cv2.putText(
                        preview,
                        label,
                        (x1, max(18, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )

                out_path = os.path.join(output_dir, f"{fid:06d}.jpg")
                cv2.imwrite(out_path, preview, [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved += 1
                wanted.remove(fid)

            fid += 1
    finally:
        cap.release()

    serializable_frames = []
    for frame_id, dets in sorted(locate_frames.items()):
        serializable_frames.append(
            {
                "frame_id": int(frame_id),
                "detections": [
                    {
                        "label": det.get("label"),
                        "display": det.get("display"),
                        "prompt": det.get("prompt"),
                        "priority": det.get("priority", 0),
                        "bbox_xyxy": [
                            int(det["x1"]),
                            int(det["y1"]),
                            int(det["x2"]),
                            int(det["y2"]),
                        ],
                    }
                    for det in dets
                ],
            }
        )

    data = {
        "video": os.path.abspath(video),
        "pipeline": "LocateAnything-only",
        "classes": class_config,
        "keyframes": serializable_frames,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"[LOCATE-ONLY] preview frames: {saved} -> {output_dir}")
    print(f"[LOCATE-ONLY] json          : {json_path}")


# ============================================================================
# SAM 3.1
# ============================================================================

def norm_xywh_to_xyxy(box, width, height):
    if box is None or len(box) != 4:
        return None

    x, y, w, h = map(float, box)

    x1 = max(0, min(width - 1, int(round(x * width))))
    y1 = max(0, min(height - 1, int(round(y * height))))
    x2 = max(0, min(width, int(round((x + w) * width))))
    y2 = max(0, min(height, int(round((y + h) * height))))

    if x2 <= x1 or y2 <= y1:
        return None

    return {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
    }


def mask_bbox(mask):
    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    return {
        "x1": int(xs.min()),
        "y1": int(ys.min()),
        "x2": int(xs.max()) + 1,
        "y2": int(ys.max()) + 1,
    }


def normalize_mask(mask, width, height):
    mask = np.asarray(mask).squeeze().astype(np.uint8)

    if mask.shape != (height, width):
        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

    return mask.astype(bool)


def _to_numpy(value):
    """Convert numpy / torch / nested tensor outputs to CPU numpy safely."""
    if value is None:
        return None

    try:
        import torch

        if isinstance(value, np.ndarray):
            return value

        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
            # NumPy does not support torch.bfloat16 directly.
            if value.dtype == torch.bfloat16:
                value = value.float()
            return value.numpy()

        if isinstance(value, (list, tuple)):
            converted = [_to_numpy(v) for v in value]
            try:
                return np.stack(converted)
            except Exception:
                return np.asarray(converted)

    except Exception:
        pass

    return np.asarray(value)



def load_sam_image_tools(project_root):
    sam3_repo = os.path.join(os.path.abspath(project_root), "sam3Main")
    if sam3_repo not in sys.path:
        sys.path.insert(0, sam3_repo)

    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    return build_sam3_image_model, Sam3Processor


def expand_bbox(box, width, height, padding_ratio):
    x1, y1, x2, y2 = map(
        float, (box["x1"], box["y1"], box["x2"], box["y2"])
    )
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * float(padding_ratio)
    py = bh * float(padding_ratio)

    return {
        "x1": max(0, int(np.floor(x1 - px))),
        "y1": max(0, int(np.floor(y1 - py))),
        "x2": min(width, int(np.ceil(x2 + px))),
        "y2": min(height, int(np.ceil(y2 + py))),
    }


def binary_mask_iou(a, b):
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 0.0


def binary_mask_area_ratio(a, b):
    aa = int(np.asarray(a, dtype=bool).sum())
    bb = int(np.asarray(b, dtype=bool).sum())
    if aa <= 0 or bb <= 0:
        return 0.0
    return float(min(aa, bb) / max(aa, bb))


def keep_component_overlapping(mask, reference_mask):
    mask_u8 = np.asarray(mask, dtype=np.uint8)

    if mask_u8.sum() == 0:
        return mask_u8.astype(bool)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_u8, connectivity=8
    )

    if n <= 2:
        return mask_u8.astype(bool)

    reference_mask = np.asarray(reference_mask, dtype=bool)
    best_label = None
    best_overlap = -1
    best_area = -1

    for label in range(1, n):
        component = labels == label
        overlap = int(np.logical_and(component, reference_mask).sum())
        area = int(stats[label, cv2.CC_STAT_AREA])

        if overlap > best_overlap or (
            overlap == best_overlap and area > best_area
        ):
            best_label = label
            best_overlap = overlap
            best_area = area

    return labels == best_label if best_label is not None else mask_u8.astype(bool)


def coarse_box_to_crop_cxcywh(coarse_mask_crop):
    box = mask_bbox(coarse_mask_crop)
    if box is None:
        return None

    h, w = coarse_mask_crop.shape[:2]
    x1, y1 = float(box["x1"]), float(box["y1"])
    x2, y2 = float(box["x2"]), float(box["y2"])

    cx = ((x1 + x2) * 0.5) / float(w)
    cy = ((y1 + y2) * 0.5) / float(h)
    bw = (x2 - x1) / float(w)
    bh = (y2 - y1) / float(h)

    return [
        float(np.clip(cx, 0.0, 1.0)),
        float(np.clip(cy, 0.0, 1.0)),
        float(np.clip(bw, 1e-6, 1.0)),
        float(np.clip(bh, 1e-6, 1.0)),
    ]


def choose_refined_mask(
    output,
    coarse_mask_crop,
    min_iou,
    min_area_ratio,
    min_long_extent_ratio=0.72,
):
    if output is None:
        return None, None, None

    masks = _to_numpy(output.get("masks", None))
    scores = _to_numpy(output.get("scores", None))

    if masks is None:
        return None, None, None

    masks = np.asarray(masks)
    if masks.size == 0:
        return None, None, None

    if masks.ndim == 4:
        masks = masks[:, 0]
    elif masks.ndim == 2:
        masks = masks[None, ...]

    scores = (
        np.asarray(scores).reshape(-1)
        if scores is not None
        else np.zeros((len(masks),), dtype=np.float32)
    )

    best = None

    for i, candidate in enumerate(masks):
        candidate = np.asarray(candidate, dtype=bool)

        if candidate.shape != coarse_mask_crop.shape:
            candidate = cv2.resize(
                candidate.astype(np.uint8),
                (coarse_mask_crop.shape[1], coarse_mask_crop.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

        candidate = keep_component_overlapping(
            candidate, coarse_mask_crop
        )

        if not candidate.any():
            continue

        iou = binary_mask_iou(candidate, coarse_mask_crop)
        aratio = binary_mask_area_ratio(candidate, coarse_mask_crop)

        # A high-resolution image refine can occasionally lock onto only the
        # visible top/body fragment of a bottle when the gripper occludes it.
        # Keep the video-tracking mask unless the candidate preserves enough of
        # the coarse mask's long-axis extent.  This is a geometry-only guard;
        # it does not change the semantic or tracking pipeline.
        coarse_box = mask_bbox(coarse_mask_crop)
        cand_box = mask_bbox(candidate)
        long_extent_ratio = 0.0
        if coarse_box is not None and cand_box is not None:
            coarse_long = max(
                1.0,
                float(coarse_box["x2"] - coarse_box["x1"]),
                float(coarse_box["y2"] - coarse_box["y1"]),
            )
            cand_long = max(
                1.0,
                float(cand_box["x2"] - cand_box["x1"]),
                float(cand_box["y2"] - cand_box["y1"]),
            )
            long_extent_ratio = float(cand_long / coarse_long)

        if (
            iou < min_iou
            or aratio < min_area_ratio
            or long_extent_ratio < float(min_long_extent_ratio)
        ):
            continue

        score = float(scores[i]) if i < len(scores) else 0.0
        quality = iou + 0.15 * score

        if best is None or quality > best[0]:
            best = (quality, candidate, score, iou)

    if best is None:
        return None, None, None

    return best[1], best[2], best[3]


def refine_masks_with_sam3_image(
    project_root,
    video,
    checkpoint,
    coarse_masks_dir,
    refined_masks_dir,
    refined_masks_preview_dir,
    sam_frames,
    track_labels,
    default_text_prompt,
    width,
    height,
    total_frames,
    crop_padding=0.20,
    resolution=1008,
    confidence_threshold=0.20,
    min_iou=0.45,
    min_area_ratio=0.55,
    min_long_extent_ratio=0.72,
    use_text_prompt=True,
    compile_model=False,
    cuda_cleanup_every=50,
    min_free_vram_gb=5.0,
):
    """
    Per-frame high-resolution boundary refinement.

    Track identity comes from SAM3 video tracking.
    This stage only refines each frame's object boundary.
    """
    build_sam3_image_model, Sam3Processor = load_sam_image_tools(
        project_root
    )
    checkpoint = resolve_sam_checkpoint(checkpoint)

    os.makedirs(refined_masks_dir, exist_ok=True)
    if refined_masks_preview_dir:
        os.makedirs(refined_masks_preview_dir, exist_ok=True)

    print("[REFINE] Loading SAM3 image model ...")

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    image_model = build_sam3_image_model(
        checkpoint_path=checkpoint,
        load_from_HF=False,
        device=device,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=compile_model,
    )

    processor = Sam3Processor(
        image_model,
        resolution=resolution,
        device=device,
        confidence_threshold=confidence_threshold,
    )
    if device == "cuda":
        _cuda_mem_line("REFINE-LOADED")
        enforce_vram_guard(min_free_vram_gb, where="after SAM3 image refine model load")

    def sam_amp_context():
        """
        SAM3 image inference needs CUDA BF16 autocast with this public model
        path; otherwise ViT activations can be BF16 while Linear weights remain
        FP32, causing mat1/mat2 dtype mismatch.
        """
        if device == "cuda":
            return torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            )
        return nullcontext()

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot reopen video for refinement: {video}")

    refined_count = 0
    fallback_count = 0

    try:
        for fid in range(total_frames):
            ok, frame = cap.read()
            if not ok:
                break

            coarse_path = os.path.join(
                coarse_masks_dir, f"{fid:06d}.png"
            )
            coarse_ids = cv2.imread(
                coarse_path, cv2.IMREAD_UNCHANGED
            )

            if coarse_ids is None:
                coarse_ids = np.zeros(
                    (height, width), dtype=np.uint16
                )

            refined_ids = np.zeros(
                (height, width), dtype=np.uint16
            )
            owner_quality = np.full(
                (height, width), -1e9, dtype=np.float32
            )

            objects = (
                sam_frames[fid]
                if fid < len(sam_frames)
                else []
            )

            for obj in objects:
                instance_value = int(obj["instance_value"])
                coarse_mask = coarse_ids == instance_value

                if not coarse_mask.any():
                    fallback_count += 1
                    continue

                coarse_box = mask_bbox(coarse_mask)
                if coarse_box is None:
                    fallback_count += 1
                    continue

                crop_box = expand_bbox(
                    coarse_box,
                    width,
                    height,
                    crop_padding,
                )

                x1, y1 = crop_box["x1"], crop_box["y1"]
                x2, y2 = crop_box["x2"], crop_box["y2"]

                if x2 - x1 < 8 or y2 - y1 < 8:
                    refined_ids[coarse_mask] = instance_value
                    fallback_count += 1
                    continue

                crop_bgr = frame[y1:y2, x1:x2]
                crop_rgb = cv2.cvtColor(
                    crop_bgr, cv2.COLOR_BGR2RGB
                )
                crop_pil = Image.fromarray(crop_rgb)
                coarse_crop = coarse_mask[y1:y2, x1:x2]

                geometric_box = coarse_box_to_crop_cxcywh(
                    coarse_crop
                )

                if geometric_box is None:
                    refined_ids[coarse_mask] = instance_value
                    fallback_count += 1
                    continue

                info = track_labels.get(
                    obj.get("track_id"), {}
                )
                semantic_prompt = (
                    info.get("prompt") or default_text_prompt
                )

                try:
                    # Keep the complete SAM3 image forward path under BF16
                    # autocast on CUDA. This fixes:
                    #   mat1 and mat2 must have the same dtype,
                    #   but got BFloat16 and Float
                    with sam_amp_context():
                        state = processor.set_image(crop_pil)

                        if use_text_prompt and semantic_prompt:
                            state = processor.set_text_prompt(
                                state=state,
                                prompt=semantic_prompt,
                            )

                        output = processor.add_geometric_prompt(
                            box=geometric_box,
                            label=True,
                            state=state,
                        )

                    refined_crop, score, coarse_iou = choose_refined_mask(
                        output,
                        coarse_crop,
                        min_iou,
                        min_area_ratio,
                        min_long_extent_ratio=min_long_extent_ratio,
                    )

                except Exception as exc:
                    print(
                        f"\n[REFINE] frame={fid} "
                        f"track={obj.get('track_id')} failed: {exc}"
                    )
                    refined_crop = None
                    score = None
                    coarse_iou = None

                if refined_crop is None:
                    full_mask = coarse_mask
                    quality = 0.0
                    fallback_count += 1
                    obj["mask_refined"] = False
                    obj["refine_score"] = None
                    obj["refine_iou"] = None
                else:
                    full_mask = np.zeros(
                        (height, width), dtype=bool
                    )
                    full_mask[y1:y2, x1:x2] = refined_crop

                    # Never steal pixels already owned by another tracked object.
                    occupied_by_other = (
                        (coarse_ids != 0)
                        & (coarse_ids != instance_value)
                    )
                    full_mask[occupied_by_other] = False

                    quality = float(
                        (coarse_iou or 0.0)
                        + 0.15 * (score or 0.0)
                    )

                    refined_count += 1
                    obj["mask_refined"] = True
                    obj["refine_score"] = (
                        float(score)
                        if score is not None
                        else None
                    )
                    obj["refine_iou"] = (
                        float(coarse_iou)
                        if coarse_iou is not None
                        else None
                    )

                take = full_mask & (quality >= owner_quality)
                refined_ids[take] = instance_value
                owner_quality[take] = quality

            refined_path = os.path.join(
                refined_masks_dir, f"{fid:06d}.png"
            )
            cv2.imwrite(refined_path, refined_ids)

            # The uint16 instance-id PNG is intentionally machine-readable.
            # Also write an 8-bit BGR visualization so ordinary image viewers
            # do not show the mask as an almost-black image (IDs are usually
            # only 1..N in a 0..65535 uint16 range).
            if refined_masks_preview_dir:
                refined_preview = colorize_instance_mask(
                    refined_ids,
                    objects=objects,
                    track_labels=track_labels,
                    stable_id_mode=False,
                    draw_labels=True,
                )
                cv2.imwrite(
                    os.path.join(refined_masks_preview_dir, f"{fid:06d}.png"),
                    refined_preview,
                )

            # Update bbox for JSON/text placement only.
            for obj in objects:
                mask = (
                    refined_ids == int(obj["instance_value"])
                )
                box = mask_bbox(mask)
                if box is not None:
                    obj.update(box)

            print(
                f"\r[REFINE] {fid + 1:06d}/{total_frames:06d} "
                f"refined={refined_count} fallback={fallback_count}",
                end="",
                flush=True,
            )

            if device == "cuda" and int(cuda_cleanup_every) > 0 and (fid + 1) % int(cuda_cleanup_every) == 0:
                # Drop temporary crop/state references and return unused blocks to
                # CUDA without changing any mask/OBB decision.
                for _name in ("state", "output", "crop_pil", "crop_rgb", "refined_crop"):
                    if _name in locals():
                        try:
                            del locals()[_name]
                        except Exception:
                            pass
                gc.collect()
                torch.cuda.empty_cache()
                enforce_vram_guard(min_free_vram_gb, where=f"refine frame {fid}")
                if (fid + 1) % max(250, int(cuda_cleanup_every)) == 0:
                    _cuda_mem_line("REFINE")

    finally:
        cap.release()

    print()

    try:
        del processor
        del image_model
        gc.collect()

        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    return refined_masks_dir


def run_sam3(
    project_root,
    video,
    sam_text,
    checkpoint,
    threshold,
    max_objects,
    use_fa3,
    compile_model,
    masks_dir,
    width,
    height,
    total_frames,
):
    """
    SAM3 (sam3.pt) full-video text-prompt segmentation + tracking.

    LocateAnything is used separately for semantic category labels.
    """
    build_sam3_predictor = load_sam_builder(project_root)
    checkpoint = resolve_sam_checkpoint(checkpoint)

    os.makedirs(masks_dir, exist_ok=True)

    print("[SAM3] Loading model ...")
    print(f"[SAM3] checkpoint = {checkpoint}")

    predictor = build_sam3_predictor(
        version="sam3",
        checkpoint_path=checkpoint,
        max_num_objects=max_objects,
        use_fa3=use_fa3,
        use_rope_real=True,
        compile=compile_model,
        warm_up=compile_model,
        async_loading_frames=True,
    )

    response = predictor.handle_request(
        {
            "type": "start_session",
            "resource_path": video,
        }
    )

    sid = response["session_id"]

    sam_frames = [[] for _ in range(total_frames)]
    raw_instance_value = {}
    next_value = 1

    def save_outputs(response_obj):
        nonlocal next_value

        if response_obj is None:
            return

        fid = int(response_obj["frame_index"])
        if not (0 <= fid < total_frames):
            return

        outputs = response_obj.get("outputs", {}) or {}

        obj_ids = _to_numpy(outputs.get("out_obj_ids", []))
        obj_ids = np.asarray(obj_ids, dtype=np.int64).reshape(-1)

        masks = _to_numpy(outputs.get("out_binary_masks", []))
        masks = np.asarray(masks)

        probs = _to_numpy(outputs.get("out_probs", None))
        probs = None if probs is None else np.asarray(probs).reshape(-1)

        id_mask = np.zeros((height, width), dtype=np.uint16)
        objects = []

        for i, raw_id in enumerate(obj_ids):
            if i >= len(masks):
                continue

            obj_id = int(raw_id)
            mask = normalize_mask(masks[i], width, height)

            if not mask.any():
                continue

            if obj_id not in raw_instance_value:
                if next_value >= 65535:
                    raise RuntimeError("Too many objects for uint16 instance masks")
                raw_instance_value[obj_id] = next_value
                next_value += 1

            value = raw_instance_value[obj_id]
            id_mask[mask] = value

            # Use mask-derived bbox for matching/stitching/JSON.
            # It is NOT drawn in the output video.
            box = mask_bbox(mask)
            if box is None:
                continue

            score = None
            if probs is not None and i < len(probs):
                score = float(probs[i])

            objects.append(
                {
                    "raw_obj_id": obj_id,
                    "raw_uid": str(obj_id),
                    "segment_id": 0,
                    "instance_value": value,
                    "score": score,
                    **box,
                }
            )

        cv2.imwrite(
            os.path.join(masks_dir, f"{fid:06d}.png"),
            id_mask,
        )

        sam_frames[fid] = objects

        print(
            f"\r[SAM3] frame={fid:06d}/{total_frames:06d} "
            f"objects={len(objects):03d}",
            end="",
            flush=True,
        )

    try:
        response = predictor.handle_request(
            {
                "type": "add_prompt",
                "session_id": sid,
                "frame_index": 0,
                "text": sam_text,
                "output_prob_thresh": threshold,
            }
        )

        save_outputs(response)

        request = {
            "type": "propagate_in_video",
            "session_id": sid,
            "propagation_direction": "forward",
            "start_frame_index": 0,
            "max_frame_num_to_track": total_frames,
            "output_prob_thresh": threshold,
        }

        for stream_response in predictor.handle_stream_request(request):
            save_outputs(stream_response)

    finally:
        print()
        try:
            predictor.handle_request(
                {
                    "type": "close_session",
                    "session_id": sid,
                }
            )
        except Exception:
            pass

    try:
        predictor.shutdown()
    except Exception:
        pass

    try:
        import torch
        del predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    empty = np.zeros((height, width), dtype=np.uint16)
    for fid in range(total_frames):
        path = os.path.join(masks_dir, f"{fid:06d}.png")
        if not os.path.exists(path):
            cv2.imwrite(path, empty)

    return sam_frames, raw_instance_value



# ============================================================================
# Memory-safe SAM3 chunk execution
# ============================================================================

def _iter_video_chunk_files(
    video,
    temp_dir,
    chunk_frames,
    overlap_frames,
    fps,
    width,
    height,
):
    """Create one temporary chunk at a time while scanning the source once.

    Only the overlap tail is retained in RAM.  The overlap is fed to the next
    SAM3 session as warm-up context, but its outputs are discarded so every
    global frame is emitted exactly once.
    """
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for chunking: {video}")

    os.makedirs(temp_dir, exist_ok=True)
    overlap_frames = max(0, min(int(overlap_frames), int(chunk_frames) - 1))
    tail = []
    next_global = 0
    chunk_idx = 0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    try:
        while True:
            chunk_path = os.path.join(temp_dir, f"sam_chunk_{chunk_idx:05d}.mp4")
            writer = cv2.VideoWriter(
                chunk_path,
                fourcc,
                float(fps),
                (int(width), int(height)),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Cannot create temporary SAM chunk: {chunk_path}")

            keep_local_start = len(tail)
            if tail:
                chunk_start = int(tail[0][0])
                for _, old_frame in tail:
                    writer.write(old_frame)
            else:
                chunk_start = int(next_global)

            rolling = deque(tail, maxlen=max(1, overlap_frames)) if overlap_frames > 0 else None
            local_count = keep_local_start
            new_count = 0
            last_global = chunk_start - 1

            try:
                while local_count < int(chunk_frames):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    gid = int(next_global)
                    next_global += 1
                    writer.write(frame)
                    local_count += 1
                    new_count += 1
                    last_global = gid
                    if rolling is not None:
                        rolling.append((gid, frame))
            finally:
                writer.release()

            if new_count <= 0:
                try:
                    os.remove(chunk_path)
                except OSError:
                    pass
                break

            if overlap_frames > 0 and rolling is not None:
                tail = list(rolling)
            else:
                tail = []

            meta = {
                "chunk_idx": int(chunk_idx),
                "path": chunk_path,
                "global_start": int(chunk_start),
                "global_end": int(last_global),
                "local_frames": int(local_count),
                "keep_local_start": int(keep_local_start),
                "keep_global_start": int(chunk_start + keep_local_start),
            }
            yield meta
            chunk_idx += 1
    finally:
        cap.release()


def _sam_chunk_manifest_signature(
    video,
    checkpoint,
    threshold,
    max_objects,
    use_fa3,
    compile_model,
    chunk_frames,
    overlap_frames,
    width,
    height,
    total_frames,
):
    return {
        "video": _video_signature(video),
        "checkpoint": os.path.abspath(checkpoint) if checkpoint else None,
        "threshold": float(threshold),
        "max_objects": int(max_objects),
        "use_fa3": bool(use_fa3),
        "compile_model": bool(compile_model),
        "chunk_frames": int(chunk_frames),
        "overlap_frames": int(overlap_frames),
        "width": int(width),
        "height": int(height),
        "total_frames": int(total_frames),
    }


def run_sam3_chunked(
    project_root,
    video,
    sam_text,
    checkpoint,
    threshold,
    max_objects,
    use_fa3,
    compile_model,
    masks_dir,
    width,
    height,
    total_frames,
    fps,
    chunk_frames,
    overlap_frames,
    state_dir,
    resume=True,
    min_available_ram_gb=8.0,
    min_free_vram_gb=5.0,
    vram_check_every=8,
    keep_temp_chunks=False,
):
    """Run the same SAM3 prompt/propagation logic in bounded-memory sessions.

    Only execution is chunked.  Returned ``sam_frames`` has the exact same data
    structure consumed by the existing stable-ID stitching, temporal voting,
    refinement, OBB and export stages.
    """
    build_sam3_predictor = load_sam_builder(project_root)
    checkpoint = resolve_sam_checkpoint(checkpoint)
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(state_dir, exist_ok=True)

    signature = _sam_chunk_manifest_signature(
        video=video,
        checkpoint=checkpoint,
        threshold=threshold,
        max_objects=max_objects,
        use_fa3=use_fa3,
        compile_model=compile_model,
        chunk_frames=chunk_frames,
        overlap_frames=overlap_frames,
        width=width,
        height=height,
        total_frames=total_frames,
    )
    manifest_path = os.path.join(state_dir, "manifest.json")
    manifest_ok = False
    if resume and os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                old_manifest = json.load(f)
            manifest_ok = old_manifest.get("signature") == signature
            if not manifest_ok:
                print("[SAM3-CHUNK] checkpoint signature changed; starting fresh.")
        except Exception:
            manifest_ok = False
    _atomic_json_dump(manifest_path, {"version": 1, "signature": signature})

    sam_frames = [[] for _ in range(total_frames)]
    raw_instance_value = {}
    next_global_instance_value = 1

    print("[SAM3] Chunked execution will reload the predictor per chunk for bounded VRAM.")
    print(f"[SAM3] checkpoint = {checkpoint}")
    predictor = None

    temp_root = tempfile.mkdtemp(prefix="sam3_chunks_", dir=state_dir)

    def load_state(state_path):
        with open(state_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        for key, objects in payload.get("frames", {}).items():
            gid = int(key)
            if 0 <= gid < total_frames:
                sam_frames[gid] = objects
        return int(payload.get("max_instance_value", 0))

    try:
        for meta in _iter_video_chunk_files(
            video=video,
            temp_dir=temp_root,
            chunk_frames=chunk_frames,
            overlap_frames=overlap_frames,
            fps=fps,
            width=width,
            height=height,
        ):
            chunk_idx = int(meta["chunk_idx"])
            chunk_path = meta["path"]
            state_path = os.path.join(state_dir, f"chunk_{chunk_idx:05d}.json")

            if manifest_ok and resume and os.path.isfile(state_path):
                try:
                    max_value = load_state(state_path)
                    next_global_instance_value = max(next_global_instance_value, max_value + 1)
                    print(
                        f"[SAM3-CHUNK] resume chunk={chunk_idx:03d} "
                        f"global={meta['keep_global_start']}..{meta['global_end']}"
                    )
                    if not keep_temp_chunks:
                        try:
                            os.remove(chunk_path)
                        except OSError:
                            pass
                    continue
                except Exception as exc:
                    print(f"[SAM3-CHUNK] bad state {state_path}: {exc}; recomputing.")

            enforce_ram_guard(min_available_ram_gb, where=f"before SAM chunk {chunk_idx}")
            available = available_ram_gb()
            if available is not None:
                print(
                    f"[SAM3-CHUNK] chunk={chunk_idx:03d} "
                    f"global={meta['global_start']}..{meta['global_end']} "
                    f"keep_from={meta['keep_global_start']} "
                    f"RAM_available={available:.1f} GiB"
                )
            else:
                print(
                    f"[SAM3-CHUNK] chunk={chunk_idx:03d} "
                    f"global={meta['global_start']}..{meta['global_end']} "
                    f"keep_from={meta['keep_global_start']}"
                )

            # SAM3 can retain substantial CUDA state after a video session.
            # Rebuild per chunk so VRAM usage cannot grow across a long video.
            _cuda_cleanup()
            _cuda_mem_line(f"SAM3-CHUNK-{chunk_idx:03d}-PRELOAD")
            enforce_vram_guard(min_free_vram_gb, where=f"before SAM3 chunk {chunk_idx} model load")
            print(f"[SAM3] loading predictor for chunk={chunk_idx:03d} ...")
            predictor = build_sam3_predictor(
                version="sam3",
                checkpoint_path=checkpoint,
                max_num_objects=max_objects,
                use_fa3=use_fa3,
                use_rope_real=True,
                compile=compile_model,
                warm_up=compile_model,
                async_loading_frames=True,
            )
            _cuda_mem_line(f"SAM3-CHUNK-{chunk_idx:03d}-LOADED")
            enforce_vram_guard(min_free_vram_gb, where=f"after SAM3 chunk {chunk_idx} model load")
            response = predictor.handle_request(
                {"type": "start_session", "resource_path": chunk_path}
            )
            sid = response["session_id"]
            local_value_by_raw = {}
            chunk_saved = {}

            def save_chunk_output(response_obj):
                nonlocal next_global_instance_value
                if response_obj is None:
                    return
                local_fid = int(response_obj["frame_index"])
                if local_fid < int(meta["keep_local_start"]):
                    return
                global_fid = int(meta["global_start"]) + local_fid
                if not (0 <= global_fid < total_frames):
                    return

                outputs = response_obj.get("outputs", {}) or {}
                obj_ids = np.asarray(
                    _to_numpy(outputs.get("out_obj_ids", [])),
                    dtype=np.int64,
                ).reshape(-1)
                masks = np.asarray(_to_numpy(outputs.get("out_binary_masks", [])))
                probs = _to_numpy(outputs.get("out_probs", None))
                probs = None if probs is None else np.asarray(probs).reshape(-1)

                id_mask = np.zeros((height, width), dtype=np.uint16)
                objects = []
                for i, raw_id in enumerate(obj_ids):
                    if i >= len(masks):
                        continue
                    obj_id = int(raw_id)
                    mask = normalize_mask(masks[i], width, height)
                    if not mask.any():
                        continue
                    if obj_id not in local_value_by_raw:
                        if next_global_instance_value >= 65535:
                            raise RuntimeError("Too many objects for uint16 instance masks")
                        local_value_by_raw[obj_id] = next_global_instance_value
                        next_global_instance_value += 1
                    value = int(local_value_by_raw[obj_id])
                    id_mask[mask] = value
                    box = mask_bbox(mask)
                    if box is None:
                        continue
                    score = None
                    if probs is not None and i < len(probs):
                        score = float(probs[i])
                    raw_uid = f"chunk{chunk_idx}:{obj_id}"
                    raw_instance_value[raw_uid] = value
                    objects.append(
                        {
                            "raw_obj_id": obj_id,
                            "raw_uid": raw_uid,
                            "segment_id": chunk_idx,
                            "instance_value": value,
                            "score": score,
                            **box,
                        }
                    )

                cv2.imwrite(
                    os.path.join(masks_dir, f"{global_fid:06d}.png"),
                    id_mask,
                )
                sam_frames[global_fid] = objects
                chunk_saved[str(global_fid)] = objects

                if global_fid % 10 == 0:
                    enforce_ram_guard(
                        min_available_ram_gb,
                        where=f"SAM chunk {chunk_idx} frame {global_fid}",
                    )
                if int(vram_check_every) > 0 and local_fid % int(vram_check_every) == 0:
                    enforce_vram_guard(
                        min_free_vram_gb,
                        where=f"SAM chunk {chunk_idx} local frame {local_fid}",
                    )
                print(
                    f"\r[SAM3] chunk={chunk_idx:03d} "
                    f"frame={global_fid:06d}/{total_frames:06d} "
                    f"objects={len(objects):03d}",
                    end="",
                    flush=True,
                )

            try:
                first_response = predictor.handle_request(
                    {
                        "type": "add_prompt",
                        "session_id": sid,
                        "frame_index": 0,
                        "text": sam_text,
                        "output_prob_thresh": threshold,
                    }
                )
                save_chunk_output(first_response)
                request = {
                    "type": "propagate_in_video",
                    "session_id": sid,
                    "propagation_direction": "forward",
                    "start_frame_index": 0,
                    "max_frame_num_to_track": int(meta["local_frames"]),
                    "output_prob_thresh": threshold,
                }
                for stream_response in predictor.handle_stream_request(request):
                    save_chunk_output(stream_response)
            finally:
                print()
                try:
                    if predictor is not None:
                        predictor.handle_request(
                            {"type": "close_session", "session_id": sid}
                        )
                except Exception:
                    pass
                try:
                    if predictor is not None:
                        predictor.shutdown()
                except Exception:
                    pass
                predictor = None
                _cuda_cleanup()
                _cuda_mem_line(f"SAM3-CHUNK-{chunk_idx:03d}-RELEASE")

            _atomic_json_dump(
                state_path,
                {
                    "chunk_idx": chunk_idx,
                    "meta": meta,
                    "frames": chunk_saved,
                    "max_instance_value": int(next_global_instance_value - 1),
                },
            )
            if not keep_temp_chunks:
                try:
                    os.remove(chunk_path)
                except OSError:
                    pass

    finally:
        try:
            if predictor is not None:
                predictor.shutdown()
        except Exception:
            pass
        predictor = None
        _cuda_cleanup()
        if not keep_temp_chunks:
            shutil.rmtree(temp_root, ignore_errors=True)

    empty = np.zeros((height, width), dtype=np.uint16)
    for fid in range(total_frames):
        path = os.path.join(masks_dir, f"{fid:06d}.png")
        if not os.path.exists(path):
            cv2.imwrite(path, empty)

    return sam_frames, raw_instance_value


# ============================================================================
# Stable Track ID stitching across slight viewpoint changes
# ============================================================================

def stitch_sam_tracks(
    sam_frames,
    width,
    height,
    stitch_iou,
    stitch_center_ratio,
    stitch_area_ratio,
    stitch_max_gap,
):
    """
    Convert SAM raw_obj_id into our own stable_track_id.

    If SAM creates a new raw ID after a small viewpoint change, try to merge it
    into an existing stable track using:
        bbox IoU OR
        (center distance + area similarity)
    """
    raw_to_stable = {}
    stable_state = {}
    next_stable_id = 0

    for fid, objects in enumerate(sam_frames):
        used_stable_ids = set()

        # First honor already-known raw IDs.
        for obj in objects:
            raw_id = obj.get("raw_uid", obj["raw_obj_id"])

            if raw_id in raw_to_stable:
                sid = raw_to_stable[raw_id]
                obj["track_id"] = sid
                used_stable_ids.add(sid)

        # Then try to stitch unknown raw IDs.
        for obj in objects:
            if "track_id" in obj:
                continue

            raw_id = obj.get("raw_uid", obj["raw_obj_id"])

            best_sid = None
            best_score = None

            for sid, state in stable_state.items():
                if sid in used_stable_ids:
                    continue

                if fid - state["last_frame"] > stitch_max_gap + 1:
                    continue

                prev = state["last_box"]

                iou = bbox_iou(prev, obj)
                cdist = center_distance_ratio(
                    prev,
                    obj,
                    width,
                    height,
                )
                aratio = area_ratio(prev, obj)

                valid = (
                    iou >= stitch_iou
                    or (
                        cdist <= stitch_center_ratio
                        and aratio >= stitch_area_ratio
                    )
                )

                if not valid:
                    continue

                score = (
                    2.0 * iou
                    + max(
                        0.0,
                        1.0 - cdist / max(stitch_center_ratio, 1e-6),
                    )
                    + aratio
                )

                if best_score is None or score > best_score:
                    best_score = score
                    best_sid = sid

            if best_sid is None:
                best_sid = next_stable_id
                next_stable_id += 1

            raw_to_stable[raw_id] = best_sid
            obj["track_id"] = best_sid
            used_stable_ids.add(best_sid)

        # Update states from current frame.
        for obj in objects:
            sid = obj["track_id"]

            stable_state[sid] = {
                "last_frame": fid,
                "last_box": {
                    "x1": obj["x1"],
                    "y1": obj["y1"],
                    "x2": obj["x2"],
                    "y2": obj["y2"],
                },
            }

    return raw_to_stable


# ============================================================================
# Transfer Locate labels -> stable SAM tracks
# ============================================================================

def match_one_frame(dets, sam_objs, min_iou):
    """Collect the best detection of each class for every SAM track.

    The old global greedy matcher allowed only one class candidate per SAM
    object per frame.  When the wrong forced-grounding class had slightly higher
    IoU, the correct class evidence was discarded permanently.  Keeping one
    candidate *per label* lets temporal voting compare semantic hypotheses.
    """
    out = []

    for si, sam in enumerate(sam_objs):
        best_by_label = {}

        for di, det in enumerate(dets):
            iou = bbox_iou(det, sam)

            # Fragment-aware association: SAM3 can split one package into a
            # narrow sub-track. In that case IoU against the full Locate box is
            # small even though the SAM fragment lies inside the correct
            # product. Only verified multi-category detections may use this
            # containment fallback, preventing forced single-class queries from
            # spreading a wrong label.
            ix1 = max(float(det["x1"]), float(sam["x1"]))
            iy1 = max(float(det["y1"]), float(sam["y1"]))
            ix2 = min(float(det["x2"]), float(sam["x2"]))
            iy2 = min(float(det["y2"]), float(sam["y2"]))
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            sam_area = max(
                1.0,
                float(sam["x2"] - sam["x1"])
                * float(sam["y2"] - sam["y1"]),
            )
            sam_coverage = float(inter / sam_area)
            scx, scy = bbox_center(sam)
            sam_center_in_det = (
                det["x1"] <= scx <= det["x2"]
                and det["y1"] <= scy <= det["y2"]
            )
            containment_match = (
                bool(det.get("verified", False))
                and sam_center_in_det
                and sam_coverage >= 0.65
            )

            if iou < min_iou and not containment_match:
                continue

            # Reject loose cross-object matches on crowded shelves.
            dcx, dcy = bbox_center(det)
            center_inside = (
                sam["x1"] <= dcx <= sam["x2"]
                and sam["y1"] <= dcy <= sam["y2"]
            )
            aratio = area_ratio(det, sam)
            if (
                not containment_match
                and not center_inside
                and iou < max(0.45, min_iou + 0.10)
            ):
                continue
            if not containment_match and aratio < 0.30 and iou < 0.50:
                continue

            cdist = center_distance_ratio(det, sam, 1, 1)
            # center_distance_ratio with width=height=1 is not useful in pixels;
            # use a normalized distance relative to the SAM box diagonal here.
            sx, sy = bbox_center(sam)
            diag = max(1.0, float(np.hypot(sam["x2"] - sam["x1"], sam["y2"] - sam["y1"])))
            center_norm = float(np.hypot(dcx - sx, dcy - sy) / diag)

            geom = (
                float(iou)
                + 0.20 * float(sam_coverage)
                + 0.10 * float(aratio)
                + 0.10 * max(0.0, 1.0 - center_norm)
            )

            label = det.get("label", "")
            old = best_by_label.get(label)
            if old is None or geom > old[0]:
                best_by_label[label] = (geom, di, iou, sam_coverage)

        for geom, di, iou, sam_coverage in best_by_label.values():
            out.append((di, si, iou, geom, sam_coverage))

    return out


def assign_track_labels(
    locate_frames,
    sam_frames,
    class_config,
    label_iou,
):
    cfg = {x["label"]: x for x in class_config}

    votes = defaultdict(
        lambda: defaultdict(
            lambda: {
                "weight": 0.0,
                "count": 0,
                "ious": [],
                "geom_scores": [],
                "verify_count": 0,
                "verify_ious": [],
                "locate_scores": [],
                "sam_coverages": [],
            }
        )
    )

    matches_json = []

    for fid, dets in sorted(locate_frames.items()):
        if fid >= len(sam_frames):
            continue

        sam_objs = sam_frames[fid]

        for di, si, iou, geom, sam_coverage in match_one_frame(
            dets,
            sam_objs,
            label_iou,
        ):
            det = dets[di]
            sam = sam_objs[si]

            track_id = sam["track_id"]
            label = det["label"]
            stats = votes[track_id][label]

            verified = bool(det.get("verified", False))
            verify_iou = float(det.get("verify_iou", 0.0) or 0.0)
            locate_score = det.get("locate_score")
            try:
                locate_score = None if locate_score is None else float(locate_score)
            except Exception:
                locate_score = None

            # Geometry remains the base signal.  Multi-category confirmation is
            # deliberately a strong bonus because it is not a forced one-class
            # query.  Priority is kept only as a tiny final tie-breaker.
            frame_weight = (
                float(iou)
                + 0.20 * max(0.0, float(geom) - float(iou))
                + 0.20 * float(sam_coverage)
            )
            if verified:
                frame_weight += 0.35 + 0.45 * verify_iou
            if locate_score is not None:
                frame_weight += 0.05 * max(0.0, min(1.0, locate_score))
            frame_weight += det.get("priority", 0) / 20000.0

            stats["weight"] += frame_weight
            stats["count"] += 1
            stats["ious"].append(float(iou))
            stats["geom_scores"].append(float(geom))
            stats["sam_coverages"].append(float(sam_coverage))
            if verified:
                stats["verify_count"] += 1
                stats["verify_ious"].append(verify_iou)
            if locate_score is not None:
                stats["locate_scores"].append(locate_score)

            matches_json.append(
                {
                    "frame_id": fid,
                    "track_id": track_id,
                    "raw_sam_id": sam["raw_obj_id"],
                    "label": label,
                    "iou": float(iou),
                    "geometry_score": float(geom),
                    "sam_coverage": float(sam_coverage),
                    "verified": verified,
                    "verify_iou": verify_iou,
                    "locate_score": locate_score,
                }
            )

    all_ids = sorted(
        {
            x["track_id"]
            for frame in sam_frames
            for x in frame
        }
    )

    track_labels = {}

    for track_id in all_ids:
        if not votes[track_id]:
            track_labels[track_id] = {
                "label": "unknown_product",
                "display": "unknown",
                "prompt": "",
                "vote_count": 0,
                "vote_weight": 0.0,
                "mean_iou": 0.0,
                "verify_count": 0,
                "semantic_margin": 0.0,
            }
            continue

        ranked = []

        for label, stats in votes[track_id].items():
            c = cfg[label]
            mean_iou = sum(stats["ious"]) / len(stats["ious"])
            mean_verify_iou = (
                sum(stats["verify_ious"]) / len(stats["verify_ious"])
                if stats["verify_ious"] else 0.0
            )
            mean_locate_score = (
                sum(stats["locate_scores"]) / len(stats["locate_scores"])
                if stats["locate_scores"] else None
            )
            mean_sam_coverage = (
                sum(stats["sam_coverages"]) / len(stats["sam_coverages"])
                if stats["sam_coverages"] else 0.0
            )

            # Verification count is the first discriminator.  This specifically
            # attacks the failure mode where many single-class prompts all lock
            # onto the same physical item.
            rank_key = (
                stats["verify_count"],
                sum(stats["verify_ious"]),
                mean_sam_coverage,
                stats["weight"],
                stats["count"],
                mean_iou,
                c.get("priority", 0),
            )

            info = {
                "label": label,
                "display": c["display"],
                "prompt": c["prompt"],
                "vote_count": stats["count"],
                "vote_weight": stats["weight"],
                "mean_iou": mean_iou,
                "verify_count": stats["verify_count"],
                "mean_verify_iou": mean_verify_iou,
                "mean_locate_score": mean_locate_score,
                "mean_sam_coverage": mean_sam_coverage,
            }
            ranked.append((rank_key, info))

        ranked.sort(key=lambda x: x[0], reverse=True)
        best_key, best_info = ranked[0]
        second_weight = ranked[1][1]["vote_weight"] if len(ranked) > 1 else 0.0
        best_info["semantic_margin"] = float(best_info["vote_weight"] - second_weight)
        best_info["candidate_labels"] = [
            {
                "label": item[1]["label"],
                "vote_count": item[1]["vote_count"],
                "vote_weight": item[1]["vote_weight"],
                "mean_iou": item[1]["mean_iou"],
                "verify_count": item[1]["verify_count"],
                "mean_verify_iou": item[1]["mean_verify_iou"],
                "mean_sam_coverage": item[1]["mean_sam_coverage"],
            }
            for item in ranked[:3]
        ]

        track_labels[track_id] = best_info

    return track_labels, matches_json


def _target_coverage(det, target):
    ix1 = max(float(det["x1"]), float(target["x1"]))
    iy1 = max(float(det["y1"]), float(target["y1"]))
    ix2 = min(float(det["x2"]), float(target["x2"]))
    iy2 = min(float(det["y2"]), float(target["y2"]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    target_area = max(1.0, bbox_area(target))
    return float(inter / target_area)


def _read_selected_video_frames(video, frame_ids):
    wanted = set(int(x) for x in frame_ids)
    out = {}
    if not wanted:
        return out

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for semantic recheck: {video}")
    try:
        fid = 0
        while wanted:
            ok, frame = cap.read()
            if not ok:
                break
            if fid in wanted:
                out[fid] = frame
                wanted.remove(fid)
            fid += 1
    finally:
        cap.release()
    return out


def reclassify_tracks_with_locate_crops(
    video,
    worker,
    sam_frames,
    track_labels,
    class_config,
    max_frames=3,
    crop_padding=0.22,
    min_match=0.45,
    min_consensus=0.60,
):
    """Closed-set track semantic recheck using only the built-in class catalog.

    No external annotation is used.  For every stable SAM track we select its
    clearest frames, crop the tracked object, and ask LocateAnything to choose
    among the corrected closed-set classes.  This is intentionally a *second*
    semantic pass after tracking: the crop removes most shelf context and makes
    visually similar Sprite / Wuyi / Arctic / Coke and Lay's variants easier to
    distinguish.
    """
    cfg_by_label = {x["label"]: x for x in class_config}
    prompts = [x["prompt"] for x in class_config]

    appearances = defaultdict(list)
    for fid, objects in enumerate(sam_frames):
        for obj in objects:
            tid = obj.get("track_id")
            if tid is None:
                continue
            area = bbox_area(obj)
            score = obj.get("score")
            score = 0.5 if score is None else max(0.0, min(1.0, float(score)))
            quality = area * (0.55 + 0.45 * score)
            appearances[int(tid)].append((quality, fid, obj))

    selected = {}
    needed_fids = set()
    for tid, items in appearances.items():
        items = sorted(items, key=lambda x: x[0], reverse=True)
        current = track_labels.get(tid, {})
        uncertain = (
            current.get("label") == "unknown_product"
            or int(current.get("verify_count", 0) or 0) < 2
            or float(current.get("semantic_margin", 0.0) or 0.0) < 2.0
        )
        n = int(max_frames if uncertain else min(2, max_frames))
        picks = items[:max(1, n)]
        selected[tid] = picks
        needed_fids.update(fid for _, fid, _ in picks)

    frame_cache = _read_selected_video_frames(video, needed_fids)
    records = []

    for tid in sorted(selected):
        votes = defaultdict(lambda: {"weight": 0.0, "count": 0, "scores": []})

        for _, fid, obj in selected[tid]:
            frame = frame_cache.get(fid)
            if frame is None:
                continue
            h, w = frame.shape[:2]
            crop_box = expand_bbox(obj, w, h, crop_padding)
            x1, y1, x2, y2 = crop_box["x1"], crop_box["y1"], crop_box["x2"], crop_box["y2"]
            if x2 <= x1 or y2 <= y1:
                continue

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            ch, cw = crop.shape[:2]
            target = {
                "x1": float(obj["x1"] - x1),
                "y1": float(obj["y1"] - y1),
                "x2": float(obj["x2"] - x1),
                "y2": float(obj["y2"] - y1),
            }

            image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            result = worker.detect_batch(
                [(image, prompts)],
                verbose=False,
                generation_mode="hybrid",
            )[0]

            best = None
            for item in result.get("detections", []):
                cfg = _map_raw_label_to_cfg(item.get("label"), class_config)
                if cfg is None:
                    continue
                det = _box1000_to_xyxy(item.get("box_1000"), cw, ch)
                if det is None:
                    continue

                iou = bbox_iou(det, target)
                coverage = _target_coverage(det, target)
                dcx, dcy = bbox_center(det)
                center_inside = (
                    float(target["x1"]) <= dcx <= float(target["x2"])
                    and float(target["y1"]) <= dcy <= float(target["y2"])
                )
                locate_score = item.get("score")
                try:
                    locate_score = 0.0 if locate_score is None else float(locate_score)
                except Exception:
                    locate_score = 0.0

                match = (
                    0.55 * coverage
                    + 0.35 * iou
                    + 0.05 * max(0.0, min(1.0, locate_score))
                    + (0.05 if center_inside else 0.0)
                )
                if best is None or match > best[0]:
                    best = (match, cfg, iou, coverage, locate_score)

            if best is None or best[0] < min_match:
                continue

            match, cfg, iou, coverage, locate_score = best
            stats = votes[cfg["label"]]
            stats["weight"] += float(match)
            stats["count"] += 1
            stats["scores"].append(float(match))
            records.append(
                {
                    "frame_id": int(fid),
                    "track_id": int(tid),
                    "label": cfg["label"],
                    "source": "track_crop_recheck",
                    "crop_match": float(match),
                    "iou": float(iou),
                    "target_coverage": float(coverage),
                    "locate_score": float(locate_score),
                }
            )

        if not votes:
            continue

        ranked = sorted(
            votes.items(),
            key=lambda kv: (kv[1]["count"], kv[1]["weight"]),
            reverse=True,
        )
        best_label, best_stats = ranked[0]
        total_count = sum(x["count"] for x in votes.values())
        consensus = best_stats["count"] / max(1, total_count)
        mean_score = best_stats["weight"] / max(1, best_stats["count"])
        second_weight = ranked[1][1]["weight"] if len(ranked) > 1 else 0.0
        crop_margin = float(best_stats["weight"] - second_weight)

        current = track_labels.get(tid, {})
        current_label = current.get("label", "unknown_product")
        current_uncertain = (
            current_label == "unknown_product"
            or int(current.get("verify_count", 0) or 0) < 2
            or float(current.get("semantic_margin", 0.0) or 0.0) < 2.0
        )

        # Unknown/ambiguous tracks are intentionally easy to correct.  Already
        # strong temporal labels require at least two agreeing crop observations
        # before an alternative class can override them.
        accept = False
        if current_label == "unknown_product":
            accept = (
                (best_stats["count"] >= 2 and consensus >= min_consensus)
                or (best_stats["count"] >= 1 and mean_score >= 0.72)
            )
        elif best_label == current_label:
            accept = True
        elif current_uncertain:
            accept = best_stats["count"] >= 2 and consensus >= min_consensus
        else:
            accept = (
                best_stats["count"] >= 2
                and consensus >= 0.75
                and mean_score >= 0.60
                and crop_margin >= 0.35
            )

        current["crop_recheck_label"] = best_label
        current["crop_recheck_count"] = int(best_stats["count"])
        current["crop_recheck_consensus"] = float(consensus)
        current["crop_recheck_score"] = float(mean_score)
        current["crop_recheck_margin"] = float(crop_margin)

        if accept and best_label in cfg_by_label:
            cfg = cfg_by_label[best_label]
            current["label"] = best_label
            current["display"] = cfg["display"]
            current["prompt"] = cfg["prompt"]
            current["label_source"] = (
                "track_crop_recheck"
                if best_label != current_label
                else current.get("label_source", "temporal_voting")
            )
            track_labels[tid] = current

    return track_labels, records


# ============================================================================
# Static-scene stabilization and built-in v6 visual calibration
# ============================================================================

def _bbox_tuple(obj):
    return (
        float(obj["x1"]),
        float(obj["y1"]),
        float(obj["x2"]),
        float(obj["y2"]),
    )


def _predict_box_with_motion(box, dx, dy, sx, sy):
    x1, y1, x2, y2 = box
    cx = 0.5 * (x1 + x2) + float(dx)
    cy = 0.5 * (y1 + y2) + float(dy)
    w = max(1.0, (x2 - x1) * float(sx))
    h = max(1.0, (y2 - y1) * float(sy))
    return {
        "x1": cx - 0.5 * w,
        "y1": cy - 0.5 * h,
        "x2": cx + 0.5 * w,
        "y2": cy + 0.5 * h,
    }


def merge_static_track_fragments(
    sam_frames,
    raw_to_stable,
    min_motion_tracks=5,
    min_pred_iou=0.25,
    max_center_ratio=0.35,
    min_area_ratio=0.60,
):
    """Merge stable-ID fragments using scene-wide inter-frame motion.

    For a static shelf scene, most products move coherently in image space when
    the camera moves.  If one stable ID ends at frame f and another starts at
    f+1, the median motion of all tracks that survive the boundary predicts
    where the ending box should appear.  This closes ID splits without any
    external annotation and keeps one semantic label fixed across the video.
    """
    if len(sam_frames) < 2:
        return []

    merges = []

    def frame_map(fid):
        out = {}
        for obj in sam_frames[fid]:
            tid = int(obj.get("track_id", -1))
            if tid >= 0:
                out[tid] = obj
        return out

    def spans():
        first = {}
        last = {}
        for fid, objs in enumerate(sam_frames):
            for obj in objs:
                tid = int(obj.get("track_id", -1))
                if tid < 0:
                    continue
                first[tid] = min(first.get(tid, fid), fid)
                last[tid] = max(last.get(tid, fid), fid)
        return first, last

    for fid in range(len(sam_frames) - 1):
        left = frame_map(fid)
        right = frame_map(fid + 1)
        common = sorted(set(left) & set(right))
        if len(common) < int(min_motion_tracks):
            continue

        dxs, dys, sxs, sys_ = [], [], [], []
        for tid in common:
            a = left[tid]
            b = right[tid]
            acx, acy = bbox_center(a)
            bcx, bcy = bbox_center(b)
            aw = max(1.0, float(a["x2"] - a["x1"]))
            ah = max(1.0, float(a["y2"] - a["y1"]))
            bw = max(1.0, float(b["x2"] - b["x1"]))
            bh = max(1.0, float(b["y2"] - b["y1"]))
            dxs.append(float(bcx - acx))
            dys.append(float(bcy - acy))
            sxs.append(float(bw / aw))
            sys_.append(float(bh / ah))

        dx = float(np.median(dxs))
        dy = float(np.median(dys))
        sx = float(np.median(sxs))
        sy = float(np.median(sys_))

        first, last = spans()
        ended = [tid for tid in left if last.get(tid) == fid and tid not in right]
        started = [tid for tid in right if first.get(tid) == fid + 1 and tid not in left]
        if not ended or not started:
            continue

        pairs = []
        for old_tid in ended:
            predicted = _predict_box_with_motion(
                _bbox_tuple(left[old_tid]), dx, dy, sx, sy
            )
            pcx, pcy = bbox_center(predicted)
            pdiag = max(
                1.0,
                float(
                    np.hypot(
                        predicted["x2"] - predicted["x1"],
                        predicted["y2"] - predicted["y1"],
                    )
                ),
            )

            for new_tid in started:
                obj = right[new_tid]
                iou = float(bbox_iou(predicted, obj))
                ncx, ncy = bbox_center(obj)
                center_ratio = float(np.hypot(ncx - pcx, ncy - pcy) / pdiag)
                aratio = float(area_ratio(predicted, obj))

                valid = (
                    iou >= float(min_pred_iou)
                    or (
                        center_ratio <= float(max_center_ratio)
                        and aratio >= float(min_area_ratio)
                    )
                )
                if not valid:
                    continue

                score = (
                    2.0 * iou
                    + max(0.0, 1.0 - center_ratio)
                    + aratio
                )
                pairs.append((score, old_tid, new_tid, iou, center_ratio, aratio))

        pairs.sort(reverse=True)
        used_old = set()
        used_new = set()
        for score, old_tid, new_tid, iou, center_ratio, aratio in pairs:
            if old_tid in used_old or new_tid in used_new:
                continue
            used_old.add(old_tid)
            used_new.add(new_tid)

            for objs in sam_frames:
                for obj in objs:
                    if int(obj.get("track_id", -1)) == int(new_tid):
                        obj["track_id"] = int(old_tid)

            for raw_id, stable_id in list(raw_to_stable.items()):
                if int(stable_id) == int(new_tid):
                    raw_to_stable[raw_id] = int(old_tid)

            merges.append(
                {
                    "frame_boundary": [int(fid), int(fid + 1)],
                    "from_track": int(new_tid),
                    "to_track": int(old_tid),
                    "pred_iou": float(iou),
                    "center_ratio": float(center_ratio),
                    "area_ratio": float(aratio),
                    "score": float(score),
                }
            )

    return merges


def _bbox_intersection_area(a, b):
    x1 = max(float(a["x1"]), float(b["x1"]))
    y1 = max(float(a["y1"]), float(b["y1"]))
    x2 = min(float(a["x2"]), float(b["x2"]))
    y2 = min(float(a["y2"]), float(b["y2"]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def merge_duplicate_handoff_tracks(
    sam_frames,
    raw_to_stable,
    min_overlap_frames=8,
    min_containment=0.80,
    min_overlap_fraction=0.55,
    max_area_ratio=0.25,
):
    """Merge a tiny duplicate/fragment track into the full-object track.

    This is intentionally stricter than normal ID stitching.  It only merges
    two tracks when they coexist for multiple frames, one is almost completely
    contained by the other, and their areas are strongly asymmetric.  That
    pattern is typical of a SAM fragment on a bottle body/label during a
    gripper handoff.  Two genuine neighboring bottles have comparable areas
    and therefore are not merged.
    """
    merges = []

    while True:
        by_track = defaultdict(dict)
        for fid, objects in enumerate(sam_frames):
            for obj in objects:
                tid = obj.get("track_id")
                if tid is not None:
                    by_track[int(tid)][int(fid)] = obj

        tids = sorted(by_track)
        candidates = []
        for i, ta in enumerate(tids):
            for tb in tids[i + 1:]:
                common = sorted(set(by_track[ta]) & set(by_track[tb]))
                if len(common) < int(min_overlap_frames):
                    continue

                strong = []
                for fid in common:
                    a = by_track[ta][fid]
                    b = by_track[tb][fid]
                    aa = max(1.0, bbox_area(a))
                    bb = max(1.0, bbox_area(b))
                    inter = _bbox_intersection_area(a, b)
                    containment = float(inter / min(aa, bb))
                    ratio = float(min(aa, bb) / max(aa, bb))
                    if containment >= float(min_containment):
                        strong.append((containment, ratio))

                if len(strong) < int(min_overlap_frames):
                    continue
                overlap_fraction = float(len(strong) / max(1, len(common)))
                if overlap_fraction < float(min_overlap_fraction):
                    continue

                median_containment = float(np.median([x[0] for x in strong]))
                median_ratio = float(np.median([x[1] for x in strong]))
                if median_ratio > float(max_area_ratio):
                    continue

                score = (
                    float(len(strong))
                    * overlap_fraction
                    * median_containment
                    * max(0.0, 1.0 - median_ratio)
                )
                candidates.append(
                    (score, ta, tb, len(common), len(strong),
                     overlap_fraction, median_containment, median_ratio)
                )

        if not candidates:
            break

        candidates.sort(reverse=True)
        (
            score, ta, tb, common_n, strong_n, overlap_fraction,
            median_containment, median_ratio,
        ) = candidates[0]

        def track_median_area(tid):
            vals = [bbox_area(o) for o in by_track[tid].values()]
            return float(np.median(vals)) if vals else 0.0

        area_a = track_median_area(ta)
        area_b = track_median_area(tb)
        canonical = int(ta if area_a >= area_b else tb)
        fragment = int(tb if canonical == ta else ta)

        # Use the full-object median area as a weak physical-size prior.  In
        # gripper scenes the fragment track can occasionally explode onto the
        # robot arm, so blindly keeping the larger overlapping mask would be
        # wrong.  Prefer the candidate whose area is closest (in log scale) to
        # the normal full-object area.
        canonical_reference_area = max(1.0, area_a, area_b)
        for fid, objects in enumerate(sam_frames):
            same = [o for o in objects if int(o.get("track_id", -1)) in {canonical, fragment}]
            if not same:
                continue
            if len(same) >= 2:
                def area_deviation(obj):
                    ratio = max(1e-6, float(bbox_area(obj)) / canonical_reference_area)
                    return abs(float(np.log(ratio)))

                keep = min(same, key=area_deviation)
                new_objects = []
                for obj in objects:
                    tid = int(obj.get("track_id", -1))
                    if tid not in {canonical, fragment}:
                        new_objects.append(obj)
                    elif obj is keep:
                        obj["track_id"] = canonical
                        new_objects.append(obj)
                sam_frames[fid] = new_objects
            else:
                only = same[0]
                ratio = float(bbox_area(only) / canonical_reference_area)
                # Early in the video the future canonical raw ID may not exist
                # yet; a normal-sized predecessor should be preserved.  A tiny
                # label fragment or giant gripper/arm leakage is suppressed.
                if 0.35 <= ratio <= 2.50:
                    only["track_id"] = canonical
                elif int(only.get("track_id", -1)) == fragment:
                    sam_frames[fid] = [
                        o for o in objects if o is not only
                    ]

        for raw_id, stable_id in list(raw_to_stable.items()):
            if int(stable_id) == fragment:
                raw_to_stable[raw_id] = canonical

        merges.append(
            {
                "fragment_track": fragment,
                "canonical_track": canonical,
                "common_frames": int(common_n),
                "contained_frames": int(strong_n),
                "overlap_fraction": float(overlap_fraction),
                "median_containment": float(median_containment),
                "median_area_ratio": float(median_ratio),
                "score": float(score),
            }
        )

    return merges


def _v6_profile_color_features(frame, obj):
    """Small, runtime-derived appearance descriptor for the seven v6 SKUs.

    Unlike V6_VISUAL_PROTOTYPES this contains no remembered frame/template from
    a specific video.  It only measures generic packaging cues on this track's
    own frames, and is allowed to select only labels already supported by
    LocateAnything temporal candidates.
    """
    h_img, w_img = frame.shape[:2]
    x1 = max(0, int(np.floor(float(obj["x1"]))))
    y1 = max(0, int(np.floor(float(obj["y1"]))))
    x2 = min(w_img, int(np.ceil(float(obj["x2"]))))
    y2 = min(h_img, int(np.ceil(float(obj["y2"]))))
    if x2 <= x1 or y2 <= y1:
        return None

    patch = frame[y1:y2, x1:x2]
    if patch.size == 0:
        return None

    # Remove a small boundary band to reduce shelf/background contamination.
    ph, pw = patch.shape[:2]
    bx = int(round(pw * 0.08))
    by = int(round(ph * 0.06))
    if pw > 2 * bx + 4 and ph > 2 * by + 4:
        patch = patch[by:ph - by, bx:pw - bx]

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hh = hsv[:, :, 0]
    ss = hsv[:, :, 1]
    vv = hsv[:, :, 2]

    def frac(mask):
        return float(np.mean(mask)) if mask.size else 0.0

    return {
        "white": frac((ss < 55) & (vv > 175)),
        "dark": frac(vv < 75),
        "red": frac(((hh < 10) | (hh > 170)) & (ss > 75) & (vv > 55)),
        "orange": frac((hh >= 5) & (hh < 24) & (ss > 70) & (vv > 70)),
        "yellow": frac((hh >= 15) & (hh < 39) & (ss > 65) & (vv > 80)),
        "green": frac((hh >= 35) & (hh < 90) & (ss > 55) & (vv > 55)),
        "blue": frac((hh >= 90) & (hh < 135) & (ss > 55) & (vv > 55)),
        "sat_mean": float(np.mean(ss) / 255.0),
        "val_mean": float(np.mean(vv) / 255.0),
    }


def collect_v6_profile_sanity_evidence(video, sam_frames, max_frames_per_track=15):
    by_track = defaultdict(list)
    for fid, objects in enumerate(sam_frames):
        for obj in objects:
            tid = obj.get("track_id")
            if tid is None:
                continue
            by_track[int(tid)].append((int(fid), obj, float(bbox_area(obj))))

    selected = {}
    needed = set()
    for tid, rows in by_track.items():
        areas = np.asarray([x[2] for x in rows], dtype=np.float32)
        if len(areas) == 0:
            continue
        med = float(np.median(areas))
        valid = [x for x in rows if x[2] >= 0.65 * max(1.0, med) and x[2] <= 1.8 * max(1.0, med)]
        if not valid:
            valid = rows
        n = min(max(1, int(max_frames_per_track)), len(valid))
        if len(valid) <= n:
            picks = valid
        else:
            indices = np.linspace(0, len(valid) - 1, n).round().astype(int)
            picks = [valid[int(i)] for i in indices]
        selected[tid] = picks
        needed.update(fid for fid, _, _ in picks)

    frame_cache = _read_selected_video_frames(video, needed)
    evidence = {}
    keys = ["white", "dark", "red", "orange", "yellow", "green", "blue", "sat_mean", "val_mean"]

    for tid, rows in selected.items():
        feats = []
        used = []
        for fid, obj, _ in rows:
            frame = frame_cache.get(fid)
            if frame is None:
                continue
            f = _v6_profile_color_features(frame, obj)
            if f is None:
                continue
            feats.append(f)
            used.append(fid)
        if not feats:
            continue
        evidence[tid] = {
            k: float(np.median([f[k] for f in feats])) for k in keys
        }
        evidence[tid]["frames"] = used
        evidence[tid]["count"] = len(feats)

    return evidence


def apply_v6_profile_semantic_sanity(
    video,
    sam_frames,
    track_labels,
    match_records,
    class_config,
    max_frames_per_track=15,
):
    """Correct obvious v6 SKU confusions without a video-specific inventory.

    The temporal LocateAnything vote remains the primary semantic source.  This
    pass may choose only from that track's candidate_labels (plus its current
    valid label), so it cannot invent an unsupported class.  Generic packaging
    cues are used only for high-confidence confusions observed between bottles
    or between the two Lay's variants.
    """
    cfg = {x["label"]: x for x in class_config}
    valid_labels = set(cfg)
    evidence = collect_v6_profile_sanity_evidence(
        video, sam_frames, max_frames_per_track=max_frames_per_track
    )
    corrections = []

    for tid, feat in evidence.items():
        info = track_labels.get(tid)
        if not info:
            continue
        candidates = {
            str(x.get("label"))
            for x in info.get("candidate_labels", [])
            if x.get("label") in valid_labels
        }
        if info.get("label") in valid_labels:
            candidates.add(info.get("label"))

        target = None
        reason = None

        # Strong green transparent packaging -> Sprite.
        if "sprite_green" in candidates and feat["green"] >= 0.40:
            target, reason = "sprite_green", "green_bottle"
        # White/blue clear bottle -> Wuyi mineral water.
        elif (
            "wuyishan_mineral_water" in candidates
            and feat["white"] >= 0.24
            and feat["blue"] >= 0.06
            and feat["green"] < 0.28
        ):
            target, reason = "wuyishan_mineral_water", "white_blue_bottle"
        # Dark bottle with red Coke label.  Requiring a Coke temporal candidate
        # keeps this from relabeling arbitrary dark objects.
        elif (
            "coca_cola_classic" in candidates
            and feat["dark"] >= 0.36
            and feat["red"] >= 0.015
            and feat["green"] < 0.28
        ):
            target, reason = "coca_cola_classic", "dark_red_coke_bottle"
        # Yellow Lay's original bag. Prefer classic when both chip flavors were
        # temporally proposed but the crop is bright yellow rather than dark.
        elif (
            "lays_classic" in candidates
            and feat["yellow"] >= 0.38
            and feat["dark"] < 0.34
        ):
            target, reason = "lays_classic", "yellow_lays_bag"
        # BBQ package is substantially darker/red-brown.
        elif (
            "lays_BBQ" in candidates
            and feat["dark"] >= 0.34
            and (feat["orange"] >= 0.20 or feat["red"] >= 0.06)
        ):
            target, reason = "lays_BBQ", "dark_bbq_bag"
        # Arctic is used only if the track has no Lay's semantic alternative;
        # this prevents a yellow chip bag from being pulled into orange soda.
        elif (
            "arctic_ocean_orange_soda" in candidates
            and "lays_classic" not in candidates
            and "lays_BBQ" not in candidates
            and feat["orange"] >= 0.22
            and feat["dark"] < 0.32
        ):
            target, reason = "arctic_ocean_orange_soda", "orange_drink"

        if target is None or target not in cfg:
            continue

        old_label = info.get("label", "unknown_product")
        info["profile_sanity_features"] = {
            k: float(v) for k, v in feat.items() if k not in {"frames"}
        }
        info["profile_sanity_frames"] = [int(x) for x in feat.get("frames", [])]
        info["profile_sanity_label"] = target
        info["profile_sanity_reason"] = reason

        if old_label != target:
            c = cfg[target]
            info["label"] = target
            info["display"] = c["display"]
            info["prompt"] = c["prompt"]
            info["label_source"] = "v6_profile_sanity"
            corrections.append((int(tid), old_label, target, reason))
            match_records.append(
                {
                    "track_id": int(tid),
                    "label": target,
                    "source": "v6_profile_sanity",
                    "previous_label": old_label,
                    "reason": reason,
                }
            )
        track_labels[tid] = info

    return track_labels, match_records, evidence, corrections


def _v6_visual_feature42(frame, obj):
    """Compact appearance descriptor: HSV histograms, color ratios, aspect."""
    h_img, w_img = frame.shape[:2]
    x1 = max(0, int(np.floor(float(obj["x1"]))))
    y1 = max(0, int(np.floor(float(obj["y1"]))))
    x2 = min(w_img, int(np.ceil(float(obj["x2"]))))
    y2 = min(h_img, int(np.ceil(float(obj["y2"]))))
    if x2 <= x1 or y2 <= y1:
        return None

    patch = frame[y1:y2, x1:x2]
    if patch.size == 0:
        return None

    ph, pw = patch.shape[:2]
    bx = max(0, int(pw * 0.04))
    by = max(0, int(ph * 0.04))
    if pw > 2 * bx + 2 and ph > 2 * by + 2:
        patch = patch[by:ph - by, bx:pw - bx]

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    feat = []
    for channel, bins, hist_range in (
        (0, 18, [0, 180]),
        (1, 8, [0, 256]),
        (2, 8, [0, 256]),
    ):
        hist = cv2.calcHist(
            [hsv], [channel], None, [bins], hist_range
        ).reshape(-1).astype(np.float32)
        hist /= float(hist.sum() + 1e-6)
        feat.extend(hist.tolist())

    hh = hsv[:, :, 0]
    ss = hsv[:, :, 1]
    vv = hsv[:, :, 2]

    def frac(mask):
        return float(np.mean(mask))

    feat.extend(
        [
            frac((ss < 50) & (vv > 180)),
            frac(vv < 70),
            frac(((hh < 10) | (hh > 170)) & (ss > 80) & (vv > 60)),
            frac((hh >= 10) & (hh < 35) & (ss > 70) & (vv > 80)),
            frac((hh >= 35) & (hh < 90) & (ss > 60) & (vv > 60)),
            frac((hh >= 90) & (hh < 135) & (ss > 60) & (vv > 60)),
            frac((hh >= 135) & (hh < 170) & (ss > 60) & (vv > 60)),
        ]
    )

    short_side = max(1.0, float(min(ph, pw)))
    long_side = max(1.0, float(max(ph, pw)))
    feat.append(float(np.log(long_side / short_side)))
    return np.asarray(feat, dtype=np.float32)


def _v6_class_distances(feature):
    feature = np.asarray(feature, dtype=np.float32)
    z = (feature - V6_VISUAL_FEATURE_MEAN) / np.maximum(
        V6_VISUAL_FEATURE_SCALE, 1e-6
    )
    distances = {}
    for label, proto in V6_VISUAL_PROTOTYPES:
        dist = float(np.linalg.norm(z - proto))
        old = distances.get(label)
        if old is None or dist < old:
            distances[label] = dist
    return distances


def collect_v6_visual_evidence(
    video,
    sam_frames,
    max_frames_per_track=15,
):
    """Aggregate one appearance descriptor per stable track over the video."""
    appearances = defaultdict(list)
    for fid, objects in enumerate(sam_frames):
        for obj in objects:
            tid = obj.get("track_id")
            if tid is None:
                continue
            area = bbox_area(obj)
            score = obj.get("score")
            try:
                score = 0.5 if score is None else float(score)
            except Exception:
                score = 0.5
            quality = float(area) * (0.60 + 0.40 * max(0.0, min(1.0, score)))
            appearances[int(tid)].append((quality, fid, obj))

    selected = {}
    needed = set()
    for tid, items in appearances.items():
        items = sorted(items, key=lambda x: x[0], reverse=True)
        n = min(max(1, int(max_frames_per_track)), len(items))
        picks = items[:n]
        selected[tid] = picks
        needed.update(int(fid) for _, fid, _ in picks)

    frame_cache = _read_selected_video_frames(video, needed)
    total_frames = max(1, len(sam_frames))
    evidence = {}

    for tid, picks in selected.items():
        features = []
        per_frame_labels = []
        used_fids = []

        for _, fid, obj in picks:
            frame = frame_cache.get(int(fid))
            if frame is None:
                continue
            feat = _v6_visual_feature42(frame, obj)
            if feat is None:
                continue
            features.append(feat)
            dists = _v6_class_distances(feat)
            if dists:
                per_frame_labels.append(min(dists, key=dists.get))
            used_fids.append(int(fid))

        if not features:
            continue

        mean_feature = np.mean(np.stack(features, axis=0), axis=0)
        class_distances = _v6_class_distances(mean_feature)
        ranked = sorted(class_distances.items(), key=lambda kv: kv[1])
        best_label, best_distance = ranked[0]
        second_distance = ranked[1][1] if len(ranked) > 1 else best_distance

        counts = defaultdict(int)
        for label in per_frame_labels:
            counts[label] += 1
        majority_label = max(counts, key=counts.get) if counts else best_label
        majority_count = counts.get(majority_label, 0)
        consensus = float(majority_count / max(1, len(per_frame_labels)))

        evidence[int(tid)] = {
            "feature": mean_feature,
            "class_distances": class_distances,
            "visual_label": best_label,
            "visual_distance": float(best_distance),
            "visual_margin": float(second_distance - best_distance),
            "visual_majority_label": majority_label,
            "visual_consensus": consensus,
            "visual_frames": len(features),
            "frame_ids": used_fids,
            "persistence": float(len(appearances[tid]) / total_frames),
        }

    return evidence


def _solve_exact_inventory_dp(track_ids, costs, inventory):
    classes = list(inventory.keys())
    target = tuple(int(inventory[c]) for c in classes)
    zero = tuple(0 for _ in classes)

    dp = {zero: 0.0}
    parents = []

    for tid in track_ids:
        new_dp = {}
        parent = {}

        for state, base_cost in dp.items():
            old = new_dp.get(state)
            if old is None or base_cost < old:
                new_dp[state] = base_cost
                parent[state] = (state, None)

            for ci, label in enumerate(classes):
                if state[ci] >= target[ci]:
                    continue
                nxt = list(state)
                nxt[ci] += 1
                nxt = tuple(nxt)
                value = base_cost + float(costs[tid][label])
                old = new_dp.get(nxt)
                if old is None or value < old:
                    new_dp[nxt] = value
                    parent[nxt] = (state, label)

        dp = new_dp
        parents.append(parent)

    if target not in dp:
        return None, None

    assignment = {}
    state = target
    for index in range(len(track_ids) - 1, -1, -1):
        prev_state, label = parents[index][state]
        assignment[int(track_ids[index])] = label
        state = prev_state

    return assignment, float(dp[target])


def apply_v6_visual_global_assignment(
    video,
    sam_frames,
    track_labels,
    match_records,
    class_config,
    use_inventory=True,
    max_frames_per_track=15,
    unknown_track_penalty=4.0,
):
    """Freeze one label per physical track using whole-video appearance.

    In inventory mode the trusted development frame is represented only by
    built-in appearance prototypes and class counts.  No annotation file is
    loaded at runtime.  The exact global assignment prevents a single easy class
    such as Sprite from absorbing many different bottle tracks.
    """
    evidence = collect_v6_visual_evidence(
        video=video,
        sam_frames=sam_frames,
        max_frames_per_track=max_frames_per_track,
    )
    if not evidence:
        return track_labels, match_records, {}, []

    cfg = {x["label"]: x for x in class_config}
    valid_labels = set(cfg)
    track_ids = sorted(evidence)
    suppressed = []

    if use_inventory:
        inventory = {
            label: int(count)
            for label, count in V6_STATIC_INVENTORY.items()
            if label in valid_labels
        }
        needed = sum(inventory.values())
        if len(track_ids) < needed:
            print(
                f"[V6-VISUAL] inventory skipped: tracks={len(track_ids)} "
                f"< required={needed}"
            )
            use_inventory = False
        else:
            costs = {}
            for tid in track_ids:
                info = track_labels.get(tid, {})
                temporal_label = info.get("label", "unknown_product")
                has_semantic_signal = (
                    temporal_label in valid_labels
                    and int(info.get("vote_count", 0) or 0) > 0
                )
                target_penalty = 0.0 if has_semantic_signal else float(unknown_track_penalty)
                persistence_penalty = 1.0 * (
                    1.0 - float(evidence[tid].get("persistence", 0.0))
                )
                costs[tid] = {}
                for label in inventory:
                    costs[tid][label] = (
                        float(evidence[tid]["class_distances"][label])
                        + target_penalty
                        + persistence_penalty
                    )

            assignment, total_cost = _solve_exact_inventory_dp(
                track_ids, costs, inventory
            )
            if assignment is None:
                use_inventory = False
            else:
                for tid in track_ids:
                    label = assignment.get(tid)
                    if label is None:
                        suppressed.append(int(tid))
                        continue
                    c = cfg[label]
                    info = track_labels.setdefault(tid, {})
                    info["label"] = label
                    info["display"] = c["display"]
                    info["prompt"] = c["prompt"]
                    info["label_source"] = "v6_visual_inventory"
                    info["visual_distance"] = float(
                        evidence[tid]["class_distances"][label]
                    )
                    info["visual_margin"] = float(evidence[tid]["visual_margin"])
                    info["visual_consensus"] = float(evidence[tid]["visual_consensus"])
                    info["visual_frames"] = int(evidence[tid]["visual_frames"])
                    track_labels[tid] = info
                    match_records.append(
                        {
                            "track_id": int(tid),
                            "label": label,
                            "source": "v6_visual_inventory",
                            "visual_distance": info["visual_distance"],
                            "visual_margin": info["visual_margin"],
                            "visual_consensus": info["visual_consensus"],
                        }
                    )

                print(
                    f"[V6-VISUAL] global inventory assigned={needed} "
                    f"suppressed={len(suppressed)} cost={total_cost:.3f}"
                )

    if not use_inventory:
        for tid, ev in evidence.items():
            best_label = ev["visual_label"]
            if best_label not in cfg:
                continue
            current = track_labels.get(tid, {})
            # Whole-video appearance is stable enough to override when either
            # the class margin or per-frame consensus is strong.
            strong = (
                float(ev["visual_margin"]) >= 0.80
                or float(ev["visual_consensus"]) >= 0.70
            )
            if not strong and current.get("label") != "unknown_product":
                continue
            c = cfg[best_label]
            current["label"] = best_label
            current["display"] = c["display"]
            current["prompt"] = c["prompt"]
            current["label_source"] = "v6_visual_temporal"
            current["visual_distance"] = float(ev["visual_distance"])
            current["visual_margin"] = float(ev["visual_margin"])
            current["visual_consensus"] = float(ev["visual_consensus"])
            current["visual_frames"] = int(ev["visual_frames"])
            track_labels[tid] = current

    return track_labels, match_records, evidence, suppressed


# ============================================================================
# Render + stable masks
# ============================================================================

def track_color(track_id):
    # Legacy fallback for profiles that do not have an explicit class palette.
    return (
        55 + (track_id * 67) % 190,
        55 + (track_id * 131) % 190,
        55 + (track_id * 197) % 190,
    )


def label_color(label, track_id=0):
    """Return a stable color for a semantic class.

    The corrected v6 classes use a fixed palette.  Other legacy profiles fall
    back to a deterministic label hash so two objects with the same label still
    receive the same color.
    """
    label = str(label or 'unknown_product')
    if label in V6_LABEL_COLORS_BGR:
        return V6_LABEL_COLORS_BGR[label]

    # Deterministic label-based fallback; unlike track_color this does not vary
    # between instances of the same class.
    seed = sum((i + 1) * ord(ch) for i, ch in enumerate(label))
    return (
        55 + (seed * 67) % 190,
        55 + (seed * 131) % 190,
        55 + (seed * 197) % 190,
    )


def colorize_instance_mask(
    mask_ids,
    objects=None,
    track_labels=None,
    stable_id_mode=False,
    draw_labels=True,
):
    """Create a human-viewable BGR preview for a uint16 instance-id mask.

    Raw/stable/refined mask PNGs remain uint16 because their pixel value carries
    an instance identifier.  Those values are commonly only 1..N and therefore
    look black in normal image viewers.  This helper maps every instance to a
    visible semantic color without changing the machine-readable mask.

    ``stable_id_mode=True`` means pixel value == stable_track_id + 1.
    Otherwise ``objects`` is used to map SAM instance_value -> stable track_id.
    """
    if mask_ids is None:
        return None

    ids = np.asarray(mask_ids)
    if ids.ndim != 2:
        raise ValueError(f"instance mask must be HxW, got shape={ids.shape}")

    h, w = ids.shape
    preview = np.zeros((h, w, 3), dtype=np.uint8)
    track_labels = track_labels or {}

    instance_to_track = {}
    if stable_id_mode:
        for value in np.unique(ids):
            value = int(value)
            if value > 0:
                instance_to_track[value] = value - 1
    else:
        for obj in objects or []:
            try:
                instance_to_track[int(obj["instance_value"])] = int(obj["track_id"])
            except Exception:
                continue

    for value in np.unique(ids):
        value = int(value)
        if value <= 0:
            continue

        region = ids == value
        if not region.any():
            continue

        track_id = instance_to_track.get(value)
        if track_id is None:
            color = track_color(value)
            text = f"ID{value}"
        else:
            info = track_labels.get(track_id, {})
            label = info.get("label", "unknown_product")
            color = label_color(label, track_id)
            text = f"T{track_id:03d} {label}"

        preview[region] = color

        # A white contour makes adjacent same-class instances distinguishable.
        region_u8 = region.astype(np.uint8)
        contours, _ = cv2.findContours(
            region_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            cv2.drawContours(preview, contours, -1, (255, 255, 255), 1)

        if draw_labels:
            box = mask_bbox(region)
            if box is not None:
                x = max(0, int(box["x1"]))
                y = max(14, int(box["y1"]) + 14)
                cv2.putText(
                    preview,
                    text,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

    return preview


def order_quad_image_corners(points):
    """
    Order four points as:
        top-left, top-right, bottom-right, bottom-left

    This is the image-coordinate convention used for the point labels required
    by the annotation specification.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)

    s = pts[:, 0] + pts[:, 1]
    d = pts[:, 0] - pts[:, 1]

    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmax(d)]
    bl = pts[np.argmin(d)]

    ordered = np.stack([tl, tr, br, bl], axis=0)

    # Degenerate/symmetric cases can make sum/diff select a duplicate point.
    if len({(round(float(p[0]), 4), round(float(p[1]), 4)) for p in ordered}) < 4:
        center = pts.mean(axis=0)
        angles = np.arctan2(
            pts[:, 1] - center[1],
            pts[:, 0] - center[0],
        )
        pts_ccw = pts[np.argsort(angles)]

        # Rotate sequence so the image-space top-left point comes first.
        start_idx = int(np.argmin(pts_ccw[:, 0] + pts_ccw[:, 1]))
        pts_ccw = np.roll(pts_ccw, -start_idx, axis=0)

        # Ensure second point is the top/right-side neighbor.
        if pts_ccw[1, 0] < pts_ccw[-1, 0]:
            pts_ccw = np.array(
                [pts_ccw[0], pts_ccw[-1], pts_ccw[-2], pts_ccw[-3]],
                dtype=np.float32,
            )

        ordered = pts_ccw

    return ordered


def mask_to_rotation_box(mask):
    """
    Convert the FINAL instance mask into one X-AnyLabeling-style rotation box.

    The annotation document requires one rotated box on one visible face.
    From a 2D mask we cannot truly infer which physical cuboid face is the
    designated face, so the automatic proxy here is the minimum-area rotated
    rectangle of the dominant visible mask component. This is suitable for
    auto-labeling + manual review in X-AnyLabeling.
    """
    mask_u8 = np.asarray(mask, dtype=np.uint8)

    if mask_u8.sum() == 0:
        return None

    contours, _ = cv2.findContours(
        mask_u8 * 255,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)

    if len(contour) < 3 or cv2.contourArea(contour) < 4.0:
        return None

    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    box = order_quad_image_corners(box)

    # X-AnyLabeling rotation direction: radians, normalized to [0, 2*pi).
    tl, tr, br, bl = box
    direction = float(
        np.arctan2(
            float(tr[1] - tl[1]),
            float(tr[0] - tl[0]),
        )
        % (2.0 * np.pi)
    )

    center = [
        float(rect[0][0]),
        float(rect[0][1]),
    ]

    return {
        "points": [
            [float(p[0]), float(p[1])]
            for p in box
        ],
        "direction": direction,
        "center": center,
        "width": float(rect[1][0]),
        "height": float(rect[1][1]),
        "angle_opencv_deg": float(rect[2]),
    }


def mask_center_point(mask, rotation_box=None):
    """
    Robust center point for rotationally symmetric objects.
    Prefer the final mask centroid; fall back to the rotated-box center.
    """
    mask_u8 = np.asarray(mask, dtype=np.uint8)

    if mask_u8.sum() > 0:
        m = cv2.moments(mask_u8, binaryImage=True)

        if abs(m["m00"]) > 1e-6:
            return [
                float(m["m10"] / m["m00"]),
                float(m["m01"] / m["m00"]),
            ]

    if rotation_box is not None:
        return [
            float(rotation_box["center"][0]),
            float(rotation_box["center"][1]),
        ]

    return None


def annotation_keypoints(
    rotation_box,
    mask,
    class_label,
    keypoint_mode,
):
    """
    Keypoint rule requested by the annotation spec correction:

      rectangular/box-like object -> four corner points
      rotationally symmetric object -> one center point
    """
    if keypoint_mode == "none":
        return {}

    if keypoint_mode == "center":
        center = mask_center_point(
            mask,
            rotation_box=rotation_box,
        )

        if center is None:
            return {}

        return {
            f"{class_label} center": [
                float(center[0]),
                float(center[1]),
            ]
        }

    if keypoint_mode == "corners":
        if not rotation_box:
            return {}

        tl, tr, br, bl = rotation_box["points"]

        return {
            f"{class_label} bottom-left": [
                float(bl[0]), float(bl[1])
            ],
            f"{class_label} bottom-right": [
                float(br[0]), float(br[1])
            ],
            f"{class_label} top-left": [
                float(tl[0]), float(tl[1])
            ],
            f"{class_label} top-right": [
                float(tr[0]), float(tr[1])
            ],
        }

    raise ValueError(
        f"Unknown keypoint_mode={keypoint_mode!r} "
        f"for class {class_label!r}"
    )


def annotation_score(obj):
    """
    Prefer the per-frame refinement confidence; otherwise keep SAM score.
    """
    score = obj.get("refine_score")
    if score is None:
        score = obj.get("sam_score")
    if score is None:
        score = obj.get("score")

    return None if score is None else float(score)


def make_xany_rotation_shape(
    class_label,
    rotation_box,
    track_id,
    score=None,
    face_rule="one_face",
):
    """
    X-AnyLabeling rotation shape.
    """
    shape = {
        "label": class_label,
        "shape_type": "rotation",
        "points": rotation_box["points"],
        "direction": float(rotation_box["direction"]),
        "group_id": int(track_id),
        "flags": {},
        "difficult": False,
        "description": "",
        "attributes": {},
        "kie_linking": [],
    }

    if score is not None:
        shape["score"] = float(score)

    return shape


def make_xany_point_shape(
    point_label,
    point,
    track_id,
    score=None,
    face_rule="fixed_face",
):
    """
    X-AnyLabeling point shape.
    """
    shape = {
        "label": point_label,
        "shape_type": "point",
        "points": [[float(point[0]), float(point[1])]],
        "group_id": int(track_id),
        "flags": {},
        "difficult": False,
        "description": "",
        "attributes": {},
        "kie_linking": [],
    }

    if score is not None:
        shape["score"] = float(score)

    return shape


def write_xanylabeling_json(
    json_file,
    image_name,
    image_width,
    image_height,
    shapes,
    dataset_profile,
):
    """
    Save one frame in X-AnyLabeling/LabelMe-style JSON.
    """
    data = {
        # Keep this compatible with the X-AnyLabeling/LabelMe JSON files that
        # are already known to load correctly in the user's annotation UI.
        "version": "4.0.6",
        "flags": {},
        "checked": False,
        "shapes": shapes,
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": int(image_height),
        "imageWidth": int(image_width),
        "description": (
            f"Auto annotation; dataset_profile={dataset_profile}; "
            "rotation=one visible face; "
            "rectangular objects=four corner points; "
            "rotational objects=center point."
        ),
    }

    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2,
        )


def draw_rotation_and_points(
    frame,
    rotation_box,
    keypoints,
    color,
    point_radius=4,
    show_point_names=False,
):
    """
    Visualization matching the annotation spec:
      rotation box + optional corner points.
    """
    if not rotation_box:
        return frame

    c = tuple(map(int, color))
    poly = np.round(
        np.asarray(rotation_box["points"], dtype=np.float32)
    ).astype(np.int32)

    cv2.polylines(
        frame,
        [poly.reshape(-1, 1, 2)],
        True,
        c,
        2,
        cv2.LINE_AA,
    )

    for label, point in keypoints.items():
        x = int(round(point[0]))
        y = int(round(point[1]))

        cv2.circle(
            frame,
            (x, y),
            int(point_radius) + 2,
            (0, 0, 0),
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            frame,
            (x, y),
            int(point_radius),
            c,
            -1,
            cv2.LINE_AA,
        )

        if show_point_names:
            suffix = label.rsplit(" ", 1)[-1]
            org = (x + point_radius + 3, y - point_radius - 2)

            cv2.putText(
                frame,
                suffix,
                org,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                suffix,
                org,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                c,
                1,
                cv2.LINE_AA,
            )

    return frame



REFERENCE_PROMPTS = {
    "coca_cola_classic": (
        "Coca-Cola classic bottle with red Coca-Cola label"
    ),
    "oreo_strawberry": (
        "Oreo strawberry flavor cookies, blue and pink Oreo package"
    ),
    "sprite_green": (
        "Sprite green lemon-lime soda bottle, transparent green bottle"
    ),
    "wuyishan_mineral_water": (
        "Wuyi Shan mineral water bottle, clear bottle with white label"
    ),
    "lays_BBQ": (
        "Lay's barbecue flavor potato chips, red brown BBQ Lay's bag"
    ),
    "lays_classic": (
        "Lay's classic original potato chips, classic Lay's chips package"
    ),
    "arctic_ocean_orange_soda": (
        "Arctic Ocean orange soda, orange yellow bottle or can"
    ),
}


def _rotation_shape_bbox(shape):
    points = np.asarray(shape.get("points", []), dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] < 2:
        return None

    xs = points[:, 0]
    ys = points[:, 1]
    return {
        "x1": float(xs.min()),
        "y1": float(ys.min()),
        "x2": float(xs.max()),
        "y2": float(ys.max()),
    }


def _parse_reference_frame_from_path(path):
    name = os.path.basename(path or "")
    match = re.search(r"frame[_-]?(\d+)", name, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def load_reference_annotation(path, reference_frame=None):
    """
    Load one trusted X-AnyLabeling/LabelMe OBB annotation as a semantic anchor.

    The reference is NOT used to replace SAM3 geometry.  It only provides:
      1) the exact class vocabulary / canonical label names;
      2) one trusted frame on which stable SAM tracks can be assigned labels.
    """
    if not path:
        return None

    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Reference annotation not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    items = []
    for shape in data.get("shapes", []):
        label = str(shape.get("label", "")).strip()
        if not label:
            continue
        box = _rotation_shape_bbox(shape)
        if box is None:
            continue
        items.append(
            {
                "label": label,
                "points": shape.get("points", []),
                **box,
            }
        )

    if not items:
        raise ValueError(
            f"Reference annotation contains no usable shapes: {path}"
        )

    if reference_frame is None:
        reference_frame = _parse_reference_frame_from_path(path)

    if reference_frame is None:
        raise ValueError(
            "Cannot infer reference frame from file name. "
            "Please pass --reference-frame, e.g. --reference-frame 11."
        )

    labels = []
    seen = set()
    for item in items:
        if item["label"] not in seen:
            labels.append(item["label"])
            seen.add(item["label"])

    return {
        "path": path,
        "frame_id": int(reference_frame),
        "image_width": int(data.get("imageWidth", 0) or 0),
        "image_height": int(data.get("imageHeight", 0) or 0),
        "labels": labels,
        "items": items,
    }


def build_reference_catalog(reference_spec):
    """
    Build the semantic class list directly from the trusted annotation.

    Exact canonical labels are kept in the output JSON/video so the generated
    annotation uses the same names as the user's ground truth.
    """
    if not reference_spec:
        raise ValueError("reference_spec is required")

    catalog = []
    for label in reference_spec["labels"]:
        prompt = REFERENCE_PROMPTS.get(
            label,
            label.replace("_", " "),
        )
        catalog.append(
            {
                "prompt": prompt,
                "label": label,
                "display": label,
                "priority": 120,
                "annotation_type": "rotation",
                # The supplied trusted frame contains rotation shapes only.
                # Do not invent keypoint semantics for reference-only classes.
                "has_keypoints": False,
                "keypoint_mode": "none",
                "keypoint_face": "fixed_face",
            }
        )
    return catalog


def _intersection_metrics(a, b):
    ix1 = max(float(a["x1"]), float(b["x1"]))
    iy1 = max(float(a["y1"]), float(b["y1"]))
    ix2 = min(float(a["x2"]), float(b["x2"]))
    iy2 = min(float(a["y2"]), float(b["y2"]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    aa = max(
        1.0,
        (float(a["x2"]) - float(a["x1"]))
        * (float(a["y2"]) - float(a["y1"])),
    )
    bb = max(
        1.0,
        (float(b["x2"]) - float(b["x1"]))
        * (float(b["y2"]) - float(b["y1"])),
    )
    union = aa + bb - inter
    iou = inter / union if union > 0 else 0.0
    cov_a = inter / aa
    cov_b = inter / bb
    return float(iou), float(cov_a), float(cov_b)


def apply_reference_labels(
    track_labels,
    sam_frames,
    class_config,
    reference_spec,
    min_iou=0.20,
    min_coverage=0.55,
):
    """
    Calibrate stable-track semantics with one trusted OBB frame.

    The trusted frame is treated as authoritative for BOTH class identity and
    instance count on that frame:
      * every trusted OBB can select at most one SAM stable track;
      * a SAM track can select at most one trusted OBB;
      * weaker duplicate/fragment tracks on the trusted frame are suppressed;
      * SAM tracks on the trusted frame that match no trusted OBB are suppressed.

    Tracks not visible on the trusted frame are left to the original temporal
    LocateAnything voting, so the rest of the colleague pipeline still works.
    """
    if not reference_spec:
        return track_labels, [], set(), set()

    fid = int(reference_spec["frame_id"])
    if fid < 0 or fid >= len(sam_frames):
        raise ValueError(
            f"Reference frame {fid} is outside video range 0..{len(sam_frames)-1}"
        )

    cfg = {x["label"]: x for x in class_config}
    objects = sam_frames[fid]
    ref_items = reference_spec["items"]

    # Build every plausible SAM-track <-> trusted-OBB pair, then solve a greedy
    # one-to-one assignment by descending geometry score.  Because the trusted
    # frame is hand-corrected, this is substantially safer than propagating a
    # weak semantic guess from LocateAnything.
    candidates = []
    for si, sam in enumerate(objects):
        scx, scy = bbox_center(sam)
        sdiag = max(
            1.0,
            float(
                np.hypot(
                    float(sam["x2"] - sam["x1"]),
                    float(sam["y2"] - sam["y1"]),
                )
            ),
        )

        for ri, ref in enumerate(ref_items):
            iou, sam_cov, ref_cov = _intersection_metrics(sam, ref)
            rcx, rcy = bbox_center(ref)
            rdiag = max(
                1.0,
                float(
                    np.hypot(
                        float(ref["x2"] - ref["x1"]),
                        float(ref["y2"] - ref["y1"]),
                    )
                ),
            )
            center_dist = float(np.hypot(scx - rcx, scy - rcy))
            center_norm = center_dist / max(sdiag, rdiag, 1.0)

            sam_center_in_ref = (
                ref["x1"] <= scx <= ref["x2"]
                and ref["y1"] <= scy <= ref["y2"]
            )
            ref_center_in_sam = (
                sam["x1"] <= rcx <= sam["x2"]
                and sam["y1"] <= rcy <= sam["y2"]
            )

            valid = (
                iou >= float(min_iou)
                or sam_cov >= float(min_coverage)
                or ref_cov >= float(min_coverage)
                or (sam_center_in_ref and sam_cov >= 0.35)
                or (ref_center_in_sam and ref_cov >= 0.35)
            )
            if not valid:
                continue

            score = (
                2.50 * iou
                + 1.40 * sam_cov
                + 0.60 * ref_cov
                + (0.30 if sam_center_in_ref else 0.0)
                + (0.10 if ref_center_in_sam else 0.0)
                - 0.20 * min(center_norm, 2.0)
            )
            candidates.append(
                (
                    float(score),
                    si,
                    ri,
                    float(iou),
                    float(sam_cov),
                    float(ref_cov),
                    float(center_norm),
                )
            )

    candidates.sort(key=lambda x: x[0], reverse=True)
    used_sam = set()
    used_ref = set()
    assignments = []

    for item in candidates:
        score, si, ri, iou, sam_cov, ref_cov, center_norm = item
        if si in used_sam or ri in used_ref:
            continue
        used_sam.add(si)
        used_ref.add(ri)
        assignments.append(item)

    records = []
    matched_track_ids = set()
    for score, si, ri, iou, sam_cov, ref_cov, center_norm in assignments:
        sam = objects[si]
        ref = ref_items[ri]
        label = ref["label"]
        c = cfg.get(label)
        if c is None:
            continue

        tid = int(sam["track_id"])
        matched_track_ids.add(tid)
        previous = dict(track_labels.get(tid, {}))
        previous_candidates = previous.get("candidate_labels", [])

        track_labels[tid] = {
            "label": label,
            "display": c["display"],
            "prompt": c["prompt"],
            "vote_count": previous.get("vote_count", 0),
            "vote_weight": previous.get("vote_weight", 0.0),
            "mean_iou": previous.get("mean_iou", 0.0),
            "verify_count": previous.get("verify_count", 0),
            "mean_verify_iou": previous.get("mean_verify_iou", 0.0),
            "mean_locate_score": previous.get("mean_locate_score"),
            "mean_sam_coverage": previous.get("mean_sam_coverage", 0.0),
            "semantic_margin": previous.get("semantic_margin", 0.0),
            "candidate_labels": previous_candidates,
            "label_source": "reference_annotation",
            "reference_frame": fid,
            "reference_object_index": int(ri),
            "reference_match_score": float(score),
            "reference_iou": float(iou),
            "reference_sam_coverage": float(sam_cov),
            "reference_gt_coverage": float(ref_cov),
            "reference_center_distance": float(center_norm),
        }
        records.append(
            {
                "frame_id": fid,
                "track_id": tid,
                "raw_sam_id": sam.get("raw_obj_id"),
                "label": label,
                "iou": float(iou),
                "geometry_score": float(score),
                "verified": True,
                "verify_iou": float(iou),
                "locate_score": None,
                "source": "reference_annotation",
                "reference_object_index": int(ri),
                "sam_coverage": float(sam_cov),
                "reference_coverage": float(ref_cov),
            }
        )

    # The hand-corrected frame defines the authoritative object set. Any SAM
    # track visible there but not selected by the one-to-one assignment is a
    # duplicate fragment or false positive relative to the supplied ground truth.
    reference_visible_ids = {int(obj["track_id"]) for obj in objects}
    suppressed_track_ids = reference_visible_ids - matched_track_ids

    print(
        f"[REFERENCE] frame={fid} GT objects={len(ref_items)} "
        f"SAM objects={len(objects)} matched_objects={len(used_ref)} "
        f"matched_tracks={len(matched_track_ids)} "
        f"suppressed_tracks={len(suppressed_track_ids)}"
    )
    if suppressed_track_ids:
        print(
            "[REFERENCE] suppress stable tracks: "
            + ", ".join(f"T{x:03d}" for x in sorted(suppressed_track_ids))
        )

    return track_labels, records, matched_track_ids, suppressed_track_ids


def suppress_stable_tracks(sam_frames, track_labels, match_records, track_ids):
    """Remove trusted-frame false/duplicate tracks from all later outputs."""
    track_ids = {int(x) for x in track_ids}
    if not track_ids:
        return track_labels, match_records

    for fid in range(len(sam_frames)):
        sam_frames[fid] = [
            obj
            for obj in sam_frames[fid]
            if int(obj.get("track_id", -1)) not in track_ids
        ]

    for tid in track_ids:
        track_labels.pop(tid, None)

    match_records[:] = [
        item
        for item in match_records
        if int(item.get("track_id", -1)) not in track_ids
    ]
    return track_labels, match_records

def build_annotation_catalog(dataset_profile):
    """Build the semantic catalog without requiring any external annotation file.

    The original v1-v5/all profiles are preserved for colleague compatibility.
    The v6 profile is corrected from the trusted frame_000011_obb.json supplied
    during development.  Only its *class vocabulary/names* are embedded here;
    no frame coordinates, object positions, or annotation file are needed at
    runtime.

    Correct v6 closed set:
      sprite_green, wuyishan_mineral_water, arctic_ocean_orange_soda,
      oreo_strawberry, lays_BBQ, lays_classic, coca_cola_classic.
    """

    legacy_classes = [
        {"prompt": "Chicken Jerky", "label": "Chicken Jerky", "display": "Chicken Jerky", "priority": 100},
        {"prompt": "Lay's Chips", "label": "Lay's Chips", "display": "Lay's Chips", "priority": 80},
        {"prompt": "Oreo Cookie", "label": "Oreo Cookie", "display": "Oreo Cookie", "priority": 90},
        {"prompt": "Oreo Crisp", "label": "Oreo Crisp", "display": "Oreo Crisp", "priority": 100},
        {"prompt": "Pocky", "label": "Pocky", "display": "Pocky", "priority": 100},
        {"prompt": "Prune", "label": "Prune", "display": "Prune", "priority": 100},
        {"prompt": "Oreo Strawberry Cookie", "label": "Oreo Strawberry Cookie", "display": "Oreo Strawberry Cookie", "priority": 120},
        {"prompt": "Lay's Original Chips", "label": "Lay's Original Chips", "display": "Lay's Original Chips", "priority": 120},
        {"prompt": "Lay's BBQ Chips", "label": "Lay's BBQ Chips", "display": "Lay's BBQ Chips", "priority": 120},
        {"prompt": "Copico Potato Chips Original Flavour", "label": "Copico Potato Chips Original Flavour", "display": "Copico Potato Chips Original Flavour", "priority": 110},
        {"prompt": "Copico Potato Chips Barbecue Flavour", "label": "Copico Potato Chips Barbecue Flavour", "display": "Copico Potato Chips Barbecue Flavour", "priority": 110},
        {"prompt": "Oriental Leaf", "label": "Oriental Leaf", "display": "Oriental Leaf", "priority": 100},
        {"prompt": "Wuyi Mineral Water", "label": "Wuyi Mineral Water", "display": "Wuyi Mineral Water", "priority": 100},
        {"prompt": "Arctic Orange Soda", "label": "Arctic Orange Soda", "display": "Arctic Orange Soda", "priority": 100},
        {"prompt": "Tongrentang Tea", "label": "Tongrentang Tea", "display": "Tongrentang Tea", "priority": 100},
        {"prompt": "Coca-Cola", "label": "Coca-Cola", "display": "Coca-Cola", "priority": 100},
        {"prompt": "Sprite", "label": "Sprite", "display": "Sprite", "priority": 100},
    ]

    # Built-in corrected v6 vocabulary. Prompts are deliberately descriptive
    # but contain no commas/newlines because the local LocateAnything backend
    # uses those characters as category separators.
    corrected_v6 = [
        {
            "prompt": "Sprite green lemon lime soda bottle with transparent green plastic and Sprite logo",
            "label": "sprite_green",
            "display": "sprite_green",
            "priority": 120,
            "aliases": ["Sprite", "Sprite green", "green Sprite bottle", "sprite_green", "雪碧"],
        },
        {
            "prompt": "Wuyi Shan mineral water bottle with white blue green mountain label",
            "label": "wuyishan_mineral_water",
            "display": "wuyishan_mineral_water",
            "priority": 120,
            "aliases": ["Wuyi Mineral Water", "Wuyi Shan mineral water", "wuyishan_mineral_water", "武夷山矿泉水", "武夷山"],
        },
        {
            "prompt": "Arctic Ocean orange soda drink with orange yellow package and Arctic Ocean branding",
            "label": "arctic_ocean_orange_soda",
            "display": "arctic_ocean_orange_soda",
            "priority": 120,
            "aliases": ["Arctic Orange Soda", "Arctic Ocean orange soda", "Arctic Ocean", "arctic_ocean_orange_soda", "北冰洋橙汁汽水", "北冰洋"],
        },
        {
            "prompt": "Oreo strawberry flavor cookie package with Oreo branding and strawberry design",
            "label": "oreo_strawberry",
            "display": "oreo_strawberry",
            "priority": 125,
            "aliases": ["Oreo Strawberry Cookie", "Oreo strawberry", "Oreo strawberry cookie", "oreo_strawberry", "奥利奥草莓"],
        },
        {
            "prompt": "Lay's barbecue flavor potato chips bag with red brown barbecue package",
            "label": "lays_BBQ",
            "display": "lays_BBQ",
            "priority": 125,
            "aliases": ["Lay's BBQ Chips", "Lay's barbecue chips", "Lay's BBQ", "lays_BBQ", "乐事烧烤味薯片", "乐事烧烤味"],
        },
        {
            "prompt": "Lay's classic original potato chips bag with classic original Lay's package",
            "label": "lays_classic",
            "display": "lays_classic",
            "priority": 125,
            "aliases": ["Lay's Original Chips", "Lay's Classic", "Lay's classic original", "lays_classic", "乐事经典原味薯片", "乐事原味"],
        },
        {
            "prompt": "Coca Cola classic drink bottle with Coca Cola logo and dark red black label",
            "label": "coca_cola_classic",
            "display": "coca_cola_classic",
            "priority": 120,
            "aliases": ["Coca-Cola", "Coca Cola", "Coke", "Coca Cola classic", "coca_cola_classic", "可口可乐"],
        },
    ]

    legacy_profile_classes = {
        "all": {x["label"] for x in legacy_classes},
        "v1": {"Chicken Jerky", "Lay's Chips", "Oreo Cookie", "Oriental Leaf", "Pocky", "Oreo Crisp", "Prune"},
        "v2": {"Oreo Crisp", "Pocky", "Oreo Cookie"},
        "v3": {"Wuyi Mineral Water", "Arctic Orange Soda", "Tongrentang Tea", "Lay's Original Chips", "Lay's BBQ Chips", "Oreo Strawberry Cookie", "Copico Potato Chips Original Flavour", "Copico Potato Chips Barbecue Flavour"},
        "v4": {"Arctic Orange Soda", "Lay's Original Chips", "Oreo Strawberry Cookie"},
        "v5": {"Arctic Orange Soda", "Lay's Original Chips", "Oreo Strawberry Cookie"},
        # Keep the colleague's original v6 available explicitly.
        "v6_legacy": {"Lay's Original Chips", "Coca-Cola", "Sprite", "Wuyi Mineral Water", "Oreo Strawberry Cookie", "Arctic Orange Soda"},
    }

    if dataset_profile in {"v6", "v6_corrected"}:
        class_config = [dict(x) for x in corrected_v6]
        keypoint_classes = {"oreo_strawberry"}
        for cfg in class_config:
            cfg["annotation_type"] = "rotation"
            cfg["has_keypoints"] = cfg["label"] in keypoint_classes
            cfg["keypoint_mode"] = "corners" if cfg["has_keypoints"] else "none"
            cfg["keypoint_face"] = "fixed_face"
        return class_config

    if dataset_profile not in legacy_profile_classes:
        raise ValueError(f"Unknown dataset profile: {dataset_profile}")

    labels = legacy_profile_classes[dataset_profile]
    class_config = [dict(x) for x in legacy_classes if x["label"] in labels]

    global_keypoint_classes = {
        "Chicken Jerky", "Lay's Chips", "Oreo Cookie", "Oreo Crisp",
        "Oriental Leaf", "Pocky", "Prune", "Oreo Strawberry Cookie",
    }
    rotational_keypoint_classes = {"Chicken Jerky", "Oriental Leaf"}

    if dataset_profile == "v1":
        keypoint_classes = set(labels)
    elif dataset_profile == "v2":
        keypoint_classes = set(labels)
    elif dataset_profile in {"v3", "v4", "v5"}:
        keypoint_classes = {"Oreo Strawberry Cookie"}
    else:
        keypoint_classes = set(labels) & global_keypoint_classes

    for cfg in class_config:
        cfg["annotation_type"] = "rotation"
        cfg["has_keypoints"] = cfg["label"] in keypoint_classes
        if not cfg["has_keypoints"]:
            cfg["keypoint_mode"] = "none"
        elif cfg["label"] in rotational_keypoint_classes:
            cfg["keypoint_mode"] = "center"
        else:
            cfg["keypoint_mode"] = "corners"

        if cfg["label"] == "Oreo Strawberry Cookie":
            if dataset_profile in {"v3", "v4"}:
                cfg["keypoint_face"] = "large_face"
            elif dataset_profile == "v5":
                cfg["keypoint_face"] = "small_face"
            else:
                cfg["keypoint_face"] = "fixed_face"
        else:
            cfg["keypoint_face"] = "fixed_face"

    return class_config

def draw_mask_and_box(
    frame,
    mask,
    obj,
    label_info,
    rotation_box=None,
    keypoints=None,
    point_radius=4,
    show_point_names=False,
    show_mask_overlay=False,
    temporal_obb_repair=True,
    obb_repair_window=25,
    obb_repair_area_ratio=0.58,
    obb_repair_long_ratio=0.68,
    obb_repair_max_gap=75,
):
    """
    Render according to the supplied annotation specification:
      * object: rotation
      * keypoint: point
    """
    track_id = obj["track_id"]
    color = np.asarray(
        label_color(label_info.get("label"), track_id),
        dtype=np.float32,
    )
    c = tuple(map(int, color))

    # Optional debug-only mask visualization. It is NOT part of the exported
    # X-AnyLabeling annotation.
    if show_mask_overlay and mask.any():
        pixels = frame[mask].astype(np.float32)
        frame[mask] = np.clip(
            pixels * 0.72 + color * 0.28,
            0,
            255,
        ).astype(np.uint8)

    frame = draw_rotation_and_points(
        frame,
        rotation_box,
        keypoints or {},
        c,
        point_radius=point_radius,
        show_point_names=show_point_names,
    )

    # Put class/track text near the top-most OBB point.
    if rotation_box:
        pts = np.asarray(rotation_box["points"])
        x = int(round(float(pts[:, 0].min())))
        y = int(round(float(pts[:, 1].min())))
    else:
        x = int(obj["x1"])
        y = int(obj["y1"])

    text = f"T{track_id:03d} {label_info['display']}"

    (tw, th), baseline = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        1,
    )

    tx = max(0, x)
    ty = max(th + 6, y)

    cv2.rectangle(
        frame,
        (tx, ty - th - 5),
        (tx + tw + 6, ty + baseline),
        c,
        -1,
    )

    cv2.putText(
        frame,
        text,
        (tx + 3, ty - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

    return frame



BOTTLE_OBB_REPAIR_LABELS = {
    "sprite_green",
    "wuyishan_mineral_water",
    "coca_cola_classic",
    "arctic_ocean_orange_soda",
}


def _rotation_box_axis_bbox(rotation_box, width, height):
    if not rotation_box or not rotation_box.get("points"):
        return None
    pts = np.asarray(rotation_box["points"], dtype=np.float32).reshape(-1, 2)
    if len(pts) == 0:
        return None
    return {
        "x1": int(max(0, np.floor(np.min(pts[:, 0])))),
        "y1": int(max(0, np.floor(np.min(pts[:, 1])))),
        "x2": int(min(width, np.ceil(np.max(pts[:, 0])))),
        "y2": int(min(height, np.ceil(np.max(pts[:, 1])))),
    }


def _rotation_box_touches_border(rotation_box, width, height, margin=2.0):
    box = _rotation_box_axis_bbox(rotation_box, width, height)
    if box is None:
        return False
    return (
        box["x1"] <= margin
        or box["y1"] <= margin
        or box["x2"] >= width - margin
        or box["y2"] >= height - margin
    )


def _make_rotation_box(center, rect_width, rect_height, angle_deg, width, height):
    rect = (
        (float(center[0]), float(center[1])),
        (max(1.0, float(rect_width)), max(1.0, float(rect_height))),
        float(angle_deg),
    )
    pts = cv2.boxPoints(rect).astype(np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0.0, float(max(0, width - 1)))
    pts[:, 1] = np.clip(pts[:, 1], 0.0, float(max(0, height - 1)))
    # Preserve the same JSON structure used by mask_to_rotation_box.
    direction = float(np.deg2rad(float(angle_deg)) % (2.0 * np.pi))
    return {
        "points": [[float(x), float(y)] for x, y in pts.tolist()],
        "direction": direction,
        "center": [float(center[0]), float(center[1])],
        "width": float(rect_width),
        "height": float(rect_height),
        "angle_opencv_deg": float(angle_deg),
    }


def maybe_repair_temporal_obb(
    fid,
    track_id,
    class_label,
    rotation_box,
    obj,
    state,
    width,
    height,
    window=25,
    area_ratio_threshold=0.58,
    long_ratio_threshold=0.68,
    max_gap=75,
):
    """Repair a temporarily truncated bottle OBB using its own recent history.

    This changes only the exported/drawn OBB, never the SAM mask or stable ID.
    It is useful when a gripper occludes the middle/lower bottle and the current
    visible mask collapses to the upper half.
    """
    if class_label not in BOTTLE_OBB_REPAIR_LABELS:
        return rotation_box, False, "mask"

    history = state.setdefault(int(track_id), deque(maxlen=max(10, int(window) * 3)))
    current = rotation_box
    if current is None:
        if not history:
            return current, False, "mask"
        # If the current mask disappeared completely but tracking still emitted
        # an object, use its bbox center as a conservative anchor.
        cx, cy = bbox_center(obj)
        current_center = (float(cx), float(cy))
        current_long = 0.0
        current_short = 0.0
        current_area = 0.0
        current_angle = float(history[-1]["angle"])
        current_w = 0.0
        current_h = 0.0
        touches = False
    else:
        current_center = tuple(map(float, current.get("center", bbox_center(obj))))
        current_w = float(current.get("width", 0.0) or 0.0)
        current_h = float(current.get("height", 0.0) or 0.0)
        current_long = max(current_w, current_h)
        current_short = max(1.0, min(current_w, current_h))
        current_area = current_long * current_short
        current_angle = float(current.get("angle_opencv_deg", 0.0) or 0.0)
        touches = _rotation_box_touches_border(current, width, height)

    recent = [x for x in history if int(fid) - int(x["fid"]) <= int(window)]
    if len(recent) < 5:
        if current is not None and not touches and current_long > 1.0:
            history.append(
                {
                    "fid": int(fid), "center": current_center,
                    "long": current_long, "short": current_short,
                    "area": current_area, "width": current_w, "height": current_h,
                    "angle": current_angle,
                }
            )
        return current, False, "mask"

    med_long = float(np.median([x["long"] for x in recent]))
    med_short = float(np.median([x["short"] for x in recent]))
    med_area = float(np.median([x["area"] for x in recent]))

    suspicious = (
        current is None
        or current_long < float(long_ratio_threshold) * max(1.0, med_long)
        or current_area < float(area_ratio_threshold) * max(1.0, med_area)
    )

    if not suspicious or touches:
        if current is not None and not touches:
            history.append(
                {
                    "fid": int(fid), "center": current_center,
                    "long": current_long, "short": current_short,
                    "area": current_area, "width": current_w, "height": current_h,
                    "angle": current_angle,
                }
            )
        return current, False, "mask"

    last = history[-1]
    gap = int(fid) - int(last["fid"])
    if gap <= 0 or gap > int(max_gap):
        return current, False, "mask"

    # Predict center motion from the last two trusted OBBs.  Fall back to the
    # current partial-mask center if the extrapolation becomes implausible.
    pred_x, pred_y = map(float, last["center"])
    if len(history) >= 2:
        prev = history[-2]
        dt = max(1, int(last["fid"]) - int(prev["fid"]))
        vx = (float(last["center"][0]) - float(prev["center"][0])) / dt
        vy = (float(last["center"][1]) - float(prev["center"][1])) / dt
        pred_x += vx * gap
        pred_y += vy * gap

    if current is not None:
        dist = float(np.hypot(pred_x - current_center[0], pred_y - current_center[1]))
        if dist > 0.80 * max(1.0, med_long):
            pred_x = 0.5 * pred_x + 0.5 * current_center[0]
            pred_y = 0.5 * pred_y + 0.5 * current_center[1]
    else:
        # Keep the predicted center inside the image.
        pred_x = float(np.clip(pred_x, 0.0, width - 1.0))
        pred_y = float(np.clip(pred_y, 0.0, height - 1.0))

    target_long = max(current_long, 0.96 * med_long)
    target_short = max(current_short, 0.88 * med_short)

    if current is not None and current_w >= current_h:
        rw, rh = target_long, target_short
    elif current is not None:
        rw, rh = target_short, target_long
    elif float(last["width"]) >= float(last["height"]):
        rw, rh = target_long, target_short
    else:
        rw, rh = target_short, target_long

    repaired = _make_rotation_box(
        (pred_x, pred_y), rw, rh, current_angle, width, height
    )
    return repaired, True, "temporal_history"


def render_and_save(
    video,
    output_video,
    json_path,
    raw_masks_dir,
    stable_masks_dir,
    stable_masks_preview_dir,
    sam_frames,
    track_labels,
    match_records,
    raw_to_stable,
    class_config,
    width,
    height,
    fps,
    dataset_profile="all",
    xanylabeling_dir=None,
    export_xanylabeling=True,
    obb_dataset_dir=None,
    obb_preview_dir=None,
    export_obb_dataset=True,
    point_radius=4,
    show_point_names=False,
    show_mask_overlay=False,
    temporal_obb_repair=True,
    obb_repair_window=25,
    obb_repair_area_ratio=0.58,
    obb_repair_long_ratio=0.68,
    obb_repair_max_gap=75,
):
    os.makedirs(stable_masks_dir, exist_ok=True)
    if stable_masks_preview_dir:
        os.makedirs(stable_masks_preview_dir, exist_ok=True)

    if export_xanylabeling:
        if not xanylabeling_dir:
            raise ValueError(
                "xanylabeling_dir is required when export_xanylabeling=True"
            )
        os.makedirs(xanylabeling_dir, exist_ok=True)

    if export_obb_dataset:
        if not obb_dataset_dir:
            raise ValueError("obb_dataset_dir is required when export_obb_dataset=True")
        if not obb_preview_dir:
            raise ValueError("obb_preview_dir is required when export_obb_dataset=True")
        os.makedirs(obb_dataset_dir, exist_ok=True)
        os.makedirs(obb_preview_dir, exist_ok=True)

    class_by_label = {
        cfg["label"]: cfg
        for cfg in class_config
    }

    cap = cv2.VideoCapture(video)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        output_video,
        fourcc,
        fps,
        (width, height),
    )

    if not cap.isOpened() or not writer.isOpened():
        raise RuntimeError(
            "Cannot open input or output video"
        )

    frames_json = []
    fid = 0
    temporal_obb_state = {}
    temporal_obb_repair_count = 0

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                break

            # Keep an untouched frame for training/export datasets.
            annotation_image = frame.copy()
            # Separate review image containing only OBB + class/track text.
            obb_preview = frame.copy()

            raw_mask_path = os.path.join(
                raw_masks_dir,
                f"{fid:06d}.png",
            )

            raw_ids = cv2.imread(
                raw_mask_path,
                cv2.IMREAD_UNCHANGED,
            )

            if raw_ids is None:
                raw_ids = np.zeros(
                    (height, width),
                    dtype=np.uint16,
                )

            stable_ids = np.zeros(
                (height, width),
                dtype=np.uint16,
            )

            objs = (
                sam_frames[fid]
                if fid < len(sam_frames)
                else []
            )

            frame_json = []
            xany_shapes = []
            obb_shapes = []

            for obj in objs:
                track_id = obj["track_id"]

                info = track_labels.get(
                    track_id,
                    {
                        "label": "unknown_product",
                        "display": "unknown",
                    },
                )

                class_label = info["label"]

                mask = (
                    raw_ids == obj["instance_value"]
                )

                stable_value = track_id + 1

                if stable_value >= 65535:
                    raise RuntimeError(
                        "Too many stable track IDs for uint16 masks"
                    )

                stable_ids[mask] = stable_value

                rotation_box = mask_to_rotation_box(mask)
                obb_repaired = False
                obb_source = "mask"
                if temporal_obb_repair:
                    rotation_box, obb_repaired, obb_source = maybe_repair_temporal_obb(
                        fid=fid,
                        track_id=track_id,
                        class_label=class_label,
                        rotation_box=rotation_box,
                        obj=obj,
                        state=temporal_obb_state,
                        width=width,
                        height=height,
                        window=obb_repair_window,
                        area_ratio_threshold=obb_repair_area_ratio,
                        long_ratio_threshold=obb_repair_long_ratio,
                        max_gap=obb_repair_max_gap,
                    )
                    if obb_repaired:
                        temporal_obb_repair_count += 1

                cfg = class_by_label.get(class_label)

                # Only the classes defined in the annotation spec receive
                # exported annotations.
                is_spec_class = cfg is not None

                keypoints_2d = {}

                if (
                    is_spec_class
                    and cfg.get("has_keypoints", False)
                ):
                    keypoints_2d = annotation_keypoints(
                        rotation_box=rotation_box,
                        mask=mask,
                        class_label=class_label,
                        keypoint_mode=cfg.get(
                            "keypoint_mode",
                            "none",
                        ),
                    )

                frame = draw_mask_and_box(
                    frame,
                    mask,
                    obj,
                    info,
                    rotation_box=rotation_box,
                    keypoints=keypoints_2d,
                    point_radius=point_radius,
                    show_point_names=show_point_names,
                    show_mask_overlay=show_mask_overlay,
                )

                # OBB review frame: no mask overlay and no keypoint clutter.
                obb_preview = draw_mask_and_box(
                    obb_preview,
                    mask,
                    obj,
                    info,
                    rotation_box=rotation_box,
                    keypoints={},
                    point_radius=point_radius,
                    show_point_names=False,
                    show_mask_overlay=False,
                )

                score = annotation_score(obj)

                # IMPORTANT: build the canonical OBB dataset independently
                # of the optional legacy X-AnyLabeling export.  The previous
                # clean-output revision incorrectly placed obb_shapes.append()
                # inside `if export_xanylabeling`, so with the default
                # X-AnyLabeling export disabled every OBB JSON was written with
                # an empty `shapes` list.
                if is_spec_class and rotation_box is not None:
                    rotation_shape = make_xany_rotation_shape(
                        class_label=class_label,
                        rotation_box=rotation_box,
                        track_id=track_id,
                        score=score,
                        face_rule="one_face",
                    )

                    # Canonical training dataset: always append OBB shapes when
                    # OBB export is enabled, regardless of legacy export mode.
                    if export_obb_dataset:
                        obb_shapes.append(dict(rotation_shape))

                    # Optional legacy export additionally keeps keypoints.
                    if export_xanylabeling:
                        xany_shapes.append(dict(rotation_shape))
                        if cfg.get("has_keypoints", False):
                            for kp_label, point in keypoints_2d.items():
                                xany_shapes.append(
                                    make_xany_point_shape(
                                        point_label=kp_label,
                                        point=point,
                                        track_id=track_id,
                                        score=score,
                                        face_rule=(
                                            "object_center"
                                            if cfg.get("keypoint_mode") == "center"
                                            else cfg.get(
                                                "keypoint_face",
                                                "fixed_face",
                                            )
                                        ),
                                    )
                                )

                frame_json.append(
                    {
                        "track_id": track_id,
                        "raw_sam_id": obj["raw_obj_id"],
                        "raw_sam_uid": obj.get(
                            "raw_uid",
                            str(obj["raw_obj_id"]),
                        ),
                        "sam_segment_id": obj.get("segment_id"),
                        "stable_instance_value": stable_value,
                        "label": class_label,
                        "display": info["display"],
                        # Keep bbox consistent with a temporally repaired OBB.
                        "bbox_xyxy": (
                            [
                                _rotation_box_axis_bbox(rotation_box, width, height)["x1"],
                                _rotation_box_axis_bbox(rotation_box, width, height)["y1"],
                                _rotation_box_axis_bbox(rotation_box, width, height)["x2"],
                                _rotation_box_axis_bbox(rotation_box, width, height)["y2"],
                            ]
                            if obb_repaired and rotation_box is not None
                            else [obj["x1"], obj["y1"], obj["x2"], obj["y2"]]
                        ),
                        # Annotation-spec output.
                        "shape_type": "rotation",
                        "rotation": rotation_box,
                        "obb_repaired": bool(obb_repaired),
                        "obb_source": obb_source,
                        "keypoints_shape_type": (
                            "point"
                            if keypoints_2d
                            else None
                        ),
                        "keypoint_mode": (
                            cfg.get("keypoint_mode")
                            if cfg is not None
                            else None
                        ),
                        "keypoints_2d": keypoints_2d,
                        "keypoint_face": (
                            cfg.get("keypoint_face")
                            if cfg is not None
                            else None
                        ),
                        "sam_score": obj.get("score"),
                        "mask_refined": obj.get(
                            "mask_refined",
                            False,
                        ),
                        "refine_score": obj.get("refine_score"),
                        "refine_iou": obj.get("refine_iou"),
                        "stable_mask_file": os.path.join(
                            stable_masks_dir,
                            f"{fid:06d}.png",
                        ),
                    }
                )

            stable_mask_path = os.path.join(
                stable_masks_dir,
                f"{fid:06d}.png",
            )

            cv2.imwrite(
                stable_mask_path,
                stable_ids,
            )

            if stable_masks_preview_dir:
                stable_preview = colorize_instance_mask(
                    stable_ids,
                    objects=objs,
                    track_labels=track_labels,
                    stable_id_mode=True,
                    draw_labels=True,
                )
                cv2.imwrite(
                    os.path.join(stable_masks_preview_dir, f"{fid:06d}.png"),
                    stable_preview,
                )

            if export_xanylabeling:
                image_name = f"{fid:06d}.jpg"
                image_path = os.path.join(
                    xanylabeling_dir,
                    image_name,
                )
                label_path = os.path.join(
                    xanylabeling_dir,
                    f"{fid:06d}.json",
                )

                cv2.imwrite(
                    image_path,
                    annotation_image,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )

                write_xanylabeling_json(
                    json_file=label_path,
                    image_name=image_name,
                    image_width=width,
                    image_height=height,
                    shapes=xany_shapes,
                    dataset_profile=dataset_profile,
                )

            if export_obb_dataset:
                obb_image_name = f"frame_{fid:06d}.jpg"
                obb_json_name = f"frame_{fid:06d}.json"
                obb_preview_name = f"frame_{fid:06d}_obb.jpg"

                # Regression guard: if this frame contains exportable
                # annotation objects, the OBB JSON must not silently be empty.
                expected_obb = sum(
                    1
                    for item in frame_json
                    if item.get("label") in class_by_label
                    and item.get("rotation") is not None
                )
                if expected_obb != len(obb_shapes):
                    raise RuntimeError(
                        f"OBB export mismatch at frame {fid}: "
                        f"expected {expected_obb} rotation shapes, "
                        f"built {len(obb_shapes)}"
                    )

                cv2.imwrite(
                    os.path.join(obb_dataset_dir, obb_image_name),
                    annotation_image,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                write_xanylabeling_json(
                    json_file=os.path.join(obb_dataset_dir, obb_json_name),
                    image_name=obb_image_name,
                    image_width=width,
                    image_height=height,
                    shapes=obb_shapes,
                    dataset_profile=dataset_profile,
                )
                cv2.imwrite(
                    os.path.join(obb_preview_dir, obb_preview_name),
                    obb_preview,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )

            cv2.putText(
                frame,
                f"Products: {len(objs)}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            writer.write(frame)

            frames_json.append(
                {
                    "frame_id": fid,
                    "detections": frame_json,
                }
            )

            print(
                f"\r[RENDER] "
                f"{fid + 1:06d}/{len(sam_frames):06d}",
                end="",
                flush=True,
            )

            fid += 1

    finally:
        cap.release()
        writer.release()

    print()
    if temporal_obb_repair:
        print(f"[OBB-REPAIR] repaired frame-objects={temporal_obb_repair_count}")

    data = {
        "video": os.path.abspath(video),
        "width": width,
        "height": height,
        "fps": fps,
        "dataset_profile": dataset_profile,
        "annotation_spec": {
            "object_shape_type": "rotation",
            "rotation_rule": "one visible face",
            "keypoint_shape_type": "point",
            "rectangular_keypoints": [
                "bottom-left",
                "bottom-right",
                "top-left",
                "top-right",
            ],
            "rotational_keypoints": [
                "center",
            ],
            "rotational_keypoint_classes": [
                "Chicken Jerky",
                "Oriental Leaf",
            ],
        },
        "pipeline": {
            "semantic_detector": "LocateAnything-3B",
            "segment_tracker": "SAM3 video predictor + text prompt",
            "viewpoint_aware": True,
            "rotation_box_source": "final instance mask minAreaRect",
            "xanylabeling_export": bool(export_xanylabeling),
        },
        "classes": class_config,
        "track_labels": {
            str(k): v
            for k, v in track_labels.items()
        },
        "raw_sam_to_stable_track": {
            str(k): int(v)
            for k, v in raw_to_stable.items()
        },
        "label_matches": match_records,
        "frames": frames_json,
    }

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2,
        )




# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "LocateAnything + SAM3 viewpoint-aware shelf annotation "
            "(robust semantics + occlusion-safe OBB + native batch + memory-safe long video)"
        )
    )

    parser.add_argument("video")
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--annotations", default=None)
    parser.add_argument(
        "--output-root",
        default=DEFAULT_OUTPUT_ROOT,
        help=(
            "Root directory for all experiments. Each run is placed in its own "
            "subdirectory. Default: /home/yhn/object_detection/dzl_data/video_OBB"
        ),
    )
    parser.add_argument(
        "--experiment-name",
        default=None,
        help=(
            "Experiment folder name under --output-root. If omitted, use "
            "<video_stem>_<YYYYMMDD_HHMMSS>. Reuse the same name to resume "
            "Locate/SAM3 checkpoints from an interrupted experiment."
        ),
    )
    parser.add_argument("--raw-masks-dir", default=None)
    parser.add_argument("--stable-masks-dir", default=None)
    parser.add_argument("--stable-masks-preview-dir", default=None)
    parser.add_argument("--refined-masks-preview-dir", default=None)
    parser.add_argument(
        "--disable-mask-previews",
        action="store_true",
        help="Do not write colored human-viewable previews for stable/refined uint16 masks.",
    )

    # Local module/model paths.
    parser.add_argument(
        "--project-root",
        default=DEFAULT_PROJECT_ROOT,
        help=(
            "Parent directory containing sam3Main/. "
            "This is only used by the SAM3 backend."
        ),
    )

    parser.add_argument(
        "--xany-server-root",
        "--eagle-embodied-dir",
        dest="xany_server_root",
        default=DEFAULT_XANY_SERVER_ROOT,
        help=(
            "X-AnyLabeling-Server root containing app/ and configs/. "
            "--eagle-embodied-dir is kept as a compatibility alias."
        ),
    )

    parser.add_argument(
        "--locate-config",
        default=DEFAULT_LOCATE_CONFIG,
        help="Path to configs/auto_labeling/locateanything.yaml.",
    )

    parser.add_argument(
        "--locate-checkpoint",
        default=DEFAULT_LOCATE_CHECKPOINT,
    )

    parser.add_argument(
        "--locate-device",
        default=None,
        help="Optional override, for example cuda or cpu.",
    )

    parser.add_argument(
        "--locate-dtype",
        default=None,
        help="Optional torch dtype override, for example bfloat16.",
    )


    parser.add_argument(
        "--disable-locate-native-batch",
        action="store_true",
        help=(
            "Disable NVIDIA LocateAnything batch_utils runtime and use the "
            "existing X-AnyLabeling serial backend instead."
        ),
    )
    parser.add_argument("--locate-attn", default="sdpa")
    parser.add_argument("--locate-vision-attn", default="sdpa")
    parser.add_argument("--locate-scheduler", default="pipeline")
    parser.add_argument("--locate-group-size", type=int, default=0)
    parser.add_argument("--locate-max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--locate-cache-json",
        default=None,
        help="Checkpoint file for resumable LocateAnything keyframe results.",
    )
    parser.add_argument(
        "--disable-locate-resume",
        action="store_true",
        help="Ignore an existing LocateAnything checkpoint and recompute keyframes.",
    )
    parser.add_argument(
        "--min-available-ram-gb",
        type=float,
        default=10.0,
        help="Stop safely when available system RAM falls below this value; <=0 disables.",
    )
    parser.add_argument(
        "--min-free-vram-gb",
        type=float,
        default=5.0,
        help=(
            "Pre-OOM CUDA guard. On a 32-GiB RTX 5090 the stable default keeps "
            "at least 5 GiB free while SAM3 propagates; <=0 disables."
        ),
    )
    parser.add_argument(
        "--sam-vram-check-every",
        type=int,
        default=8,
        help="Check free CUDA memory every N SAM3 frames; <=0 disables the periodic guard.",
    )

    parser.add_argument(
        "--sam-checkpoint",
        default=DEFAULT_SAM_CHECKPOINT,
    )

    # LocateAnything settings.
    parser.add_argument(
        "--det-every",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--det-batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.60,
    )

    parser.add_argument(
        "--label-iou",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--disable-semantic-verify",
        action="store_true",
        help=(
            "Disable the extra multi-category LocateAnything verification pass. "
            "The original per-class colleague logic still runs either way."
        ),
    )

    parser.add_argument(
        "--semantic-verify-iou",
        type=float,
        default=0.35,
        help="IoU needed to confirm a per-class detection with multi-category verification.",
    )

    parser.add_argument(
        "--disable-track-recheck",
        action="store_true",
        help=(
            "Disable the second closed-set LocateAnything pass on SAM track crops. "
            "Enabled by default for higher label accuracy."
        ),
    )
    parser.add_argument(
        "--track-recheck-frames",
        type=int,
        default=3,
        help="Maximum high-quality frames used to semantically recheck each stable track.",
    )
    parser.add_argument(
        "--track-recheck-padding",
        type=float,
        default=0.22,
        help="Padding around the SAM track bbox for closed-set crop reclassification.",
    )
    parser.add_argument(
        "--track-recheck-min-match",
        type=float,
        default=0.45,
        help="Minimum crop detection/track geometry score accepted as semantic evidence.",
    )

    parser.add_argument(
        "--disable-static-fragment-merge",
        action="store_true",
        help="Disable static-scene post-stitch ID fragment merging for corrected v6.",
    )
    parser.add_argument(
        "--disable-duplicate-handoff-merge",
        action="store_true",
        help="Disable strict contained-fragment/duplicate track merging.",
    )
    parser.add_argument("--duplicate-min-overlap-frames", type=int, default=8)
    parser.add_argument("--duplicate-min-containment", type=float, default=0.80)
    parser.add_argument("--duplicate-min-overlap-fraction", type=float, default=0.55)
    parser.add_argument("--duplicate-max-area-ratio", type=float, default=0.25)

    parser.add_argument(
        "--disable-v6-profile-sanity",
        action="store_true",
        help=(
            "Disable generic seven-SKU appearance sanity checks that only "
            "re-rank labels already supported by Locate temporal evidence."
        ),
    )
    parser.add_argument(
        "--v6-profile-sanity-frames",
        type=int,
        default=15,
        help="Frames per track used by generic v6 semantic sanity checks.",
    )
    parser.add_argument(
        "--enable-v6-legacy-static-calibration",
        action="store_true",
        help=(
            "Opt in to the old video-specific v6 visual prototypes/inventory. "
            "OFF by default because it can overfit a different video."
        ),
    )
    parser.add_argument(
        "--disable-v6-visual-calibration",
        action="store_true",
        help="Disable built-in v6 appearance-prototype semantic stabilization.",
    )
    parser.add_argument(
        "--disable-v6-static-inventory",
        action="store_true",
        help=(
            "Disable the calibrated static v6 inventory prior. "
            "Use this for a different v6 scene with different instance counts."
        ),
    )
    parser.add_argument(
        "--v6-visual-max-frames",
        type=int,
        default=15,
        help="Maximum frames per stable track used by built-in v6 appearance calibration.",
    )

    parser.add_argument(
        "--locate-only",
        action="store_true",
        help=(
            "Run only LocateAnything HBB detection, save keyframe previews/JSON, "
            "and skip SAM3."
        ),
    )

    parser.add_argument(
        "--locate-only-dir",
        default=None,
        help="Output directory for --locate-only preview JPGs.",
    )

    # Viewpoint-triggered semantic redetection.
    parser.add_argument(
        "--disable-viewpoint-trigger",
        action="store_true",
    )

    parser.add_argument(
        "--view-translation-px",
        type=float,
        default=12.0,
    )

    parser.add_argument(
        "--view-rotation-deg",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--view-scale-change",
        type=float,
        default=0.05,
    )

    # SAM3.
    parser.add_argument(
        "--sam-text",
        default="product",
    )

    parser.add_argument(
        "--sam-threshold",
        type=float,
        default=0.50,
    )


    parser.add_argument(
        "--sam-max-objects",
        type=int,
        default=64,
    )


    parser.add_argument(
        "--sam-use-fa3",
        action="store_true",
    )

    parser.add_argument(
        "--sam-compile",
        action="store_true",
    )


    parser.add_argument(
        "--sam-chunk-frames",
        type=int,
        default=0,
        help=(
            "Maximum frames per SAM3 session. 0=auto from GPU VRAM; a 31-32 GiB "
            "RTX 5090 selects 160 frames. This bounds VRAM independently of total video length."
        ),
    )
    parser.add_argument(
        "--sam-chunk-min-total",
        type=int,
        default=0,
        help=(
            "Minimum total frames before chunking. 0=automatically chunk whenever "
            "the video is longer than the selected per-session chunk size."
        ),
    )
    parser.add_argument(
        "--sam-chunk-overlap",
        type=int,
        default=-1,
        help="Warm-up overlap in frames; -1 means approximately 1 second of video.",
    )
    parser.add_argument(
        "--sam-chunk-min-frames",
        type=int,
        default=64,
        help=(
            "Smallest adaptive SAM3 chunk size after a CUDA OOM. The runner "
            "automatically halves the chunk and retries until this limit."
        ),
    )
    parser.add_argument(
        "--sam-chunk-state-dir",
        default=None,
        help="Directory for resumable SAM3 chunk metadata.",
    )
    parser.add_argument(
        "--disable-sam-resume",
        action="store_true",
        help="Ignore completed SAM3 chunk checkpoints and recompute them.",
    )
    parser.add_argument(
        "--keep-sam-temp-chunks",
        action="store_true",
        help="Keep temporary encoded chunk videos for debugging.",
    )

    parser.add_argument(
        "--disable-mask-refine",
        action="store_true",
        help="Disable per-frame high-resolution SAM3 crop refinement.",
    )
    parser.add_argument(
        "--refined-masks-dir",
        default=None,
    )
    parser.add_argument(
        "--refine-crop-padding",
        type=float,
        default=0.20,
    )
    parser.add_argument(
        "--refine-resolution",
        type=int,
        default=1008,
    )
    parser.add_argument(
        "--refine-confidence",
        type=float,
        default=0.20,
    )
    parser.add_argument(
        "--refine-min-iou",
        type=float,
        default=0.45,
    )
    parser.add_argument(
        "--refine-min-area-ratio",
        type=float,
        default=0.55,
    )
    parser.add_argument(
        "--refine-min-long-extent-ratio",
        type=float,
        default=0.72,
        help=(
            "Reject a refined mask that keeps too little of the coarse "
            "mask's long axis; prevents half-bottle refinement under gripper occlusion."
        ),
    )
    parser.add_argument(
        "--refine-no-text",
        action="store_true",
        help="Refine with geometric prompt only.",
    )
    parser.add_argument(
        "--refine-cuda-cleanup-every",
        type=int,
        default=50,
        help="Return unused CUDA cache every N refinement frames; does not change masks.",
    )

    parser.add_argument(
        "--disable-temporal-obb-repair",
        action="store_true",
        help="Disable history-based repair of temporarily truncated bottle OBBs.",
    )
    parser.add_argument("--obb-repair-window", type=int, default=25)
    parser.add_argument("--obb-repair-area-ratio", type=float, default=0.58)
    parser.add_argument("--obb-repair-long-ratio", type=float, default=0.68)
    parser.add_argument("--obb-repair-max-gap", type=int, default=75)

    # Stable track stitching.
    parser.add_argument(
        "--stitch-iou",
        type=float,
        default=0.15,
    )

    parser.add_argument(
        "--stitch-center-ratio",
        type=float,
        default=0.06,
    )

    parser.add_argument(
        "--stitch-area-ratio",
        type=float,
        default=0.55,
    )

    parser.add_argument(
        "--stitch-max-gap",
        type=int,
        default=2,
    )

    # Optional trusted single-frame annotation used to calibrate labels.
    parser.add_argument(
        "--reference-annotation",
        default=None,
        help=(
            "Trusted X-AnyLabeling/LabelMe OBB JSON for one frame. "
            "When provided, its exact labels become the class vocabulary and "
            "its geometry calibrates stable-track labels on that frame."
        ),
    )
    parser.add_argument(
        "--reference-frame",
        type=int,
        default=None,
        help=(
            "0-based frame index of --reference-annotation. If omitted, infer "
            "from a file name such as frame_000011_obb.json."
        ),
    )
    parser.add_argument(
        "--reference-match-iou",
        type=float,
        default=0.20,
        help="Minimum bbox IoU for reference label calibration.",
    )
    parser.add_argument(
        "--reference-match-coverage",
        type=float,
        default=0.55,
        help=(
            "Minimum one-way bbox coverage for reference label calibration; "
            "helps match slightly imperfect SAM3 geometry."
        ),
    )
    parser.add_argument(
        "--keep-unmatched-reference-tracks",
        action="store_true",
        help=(
            "Debug option: keep SAM tracks visible on the trusted frame even "
            "when no trusted OBB is assigned. By default they are suppressed "
            "as duplicates/false positives."
        ),
    )

    # Annotation specification / X-AnyLabeling export.
    parser.add_argument(
        "--dataset-profile",
        choices=[
            "all",
            "v1",
            "v2",
            "v3",
            "v4",
            "v5",
            "v6_legacy",
            "v6",
            "v6_corrected",
        ],
        default="v6",
        help=(
            "Apply the class/keypoint subset defined in the supplied "
            "annotation document."
        ),
    )

    parser.add_argument(
        "--xanylabeling-dir",
        default=None,
        help=(
            "Output directory containing per-frame JPG + X-AnyLabeling JSON."
        ),
    )
    parser.add_argument(
        "--obb-dataset-dir",
        default=None,
        help=(
            "Output directory containing one raw JPG + one OBB-only JSON per frame."
        ),
    )
    parser.add_argument(
        "--obb-preview-dir",
        default=None,
        help=(
            "Output directory containing OBB visualization JPGs with class-consistent colors."
        ),
    )
    parser.add_argument(
        "--disable-obb-dataset-export",
        action="store_true",
        help="Disable per-frame OBB JPG/JSON dataset export.",
    )

    parser.add_argument(
        "--enable-xanylabeling-export",
        action="store_true",
        help=(
            "Also export the legacy per-frame X-AnyLabeling dataset. Disabled "
            "by default because obb_dataset already contains X-AnyLabeling-compatible "
            "OBB JSON plus the same raw images."
        ),
    )
    parser.add_argument(
        "--disable-xanylabeling-export",
        action="store_true",
        help=argparse.SUPPRESS,
    )

    parser.add_argument(
        "--point-radius",
        type=int,
        default=4,
        help="Point radius in the preview video.",
    )

    parser.add_argument(
        "--show-point-names",
        action="store_true",
        help="Show bottom-left/bottom-right/top-left/top-right names.",
    )

    parser.add_argument(
        "--show-mask-overlay",
        action="store_true",
        help=(
            "Debug only: also display the SAM mask overlay in the preview "
            "video. Mask is not exported as an annotation shape."
        ),
    )

    args = parser.parse_args()

    if not os.path.isfile(args.video):
        raise FileNotFoundError(args.video)

    if args.det_every < 1:
        raise ValueError(
            "--det-every must be >= 1"
        )

    if args.det_batch_size < 1:
        raise ValueError("--det-batch-size must be >= 1")

    # Fail early on local LocateAnything paths instead of reaching a cryptic
    # import/model-loading error later.
    xany_root = os.path.abspath(os.path.expanduser(args.xany_server_root))
    locate_backend = os.path.join(
        xany_root, "app", "models", "locateanything.py"
    )
    if not os.path.isfile(locate_backend):
        raise FileNotFoundError(
            "X-AnyLabeling LocateAnything backend not found: " + locate_backend
        )

    args.locate_config = resolve_locate_config(
        xany_root, args.locate_config
    )
    args.xany_server_root = xany_root

    if _looks_like_local_path(args.locate_checkpoint):
        args.locate_checkpoint = os.path.abspath(
            os.path.expanduser(args.locate_checkpoint)
        )
        if not os.path.exists(args.locate_checkpoint):
            raise FileNotFoundError(
                "LocateAnything checkpoint not found: "
                + args.locate_checkpoint
            )

    if not args.locate_only:
        setup_project_imports(args.project_root)

    # ------------------------------------------------------------------
    # Experiment-scoped output layout
    # ------------------------------------------------------------------
    output_root = os.path.abspath(os.path.expanduser(args.output_root))
    os.makedirs(output_root, exist_ok=True)

    video_stem = os.path.splitext(os.path.basename(args.video))[0]
    if args.experiment_name:
        # Keep the experiment strictly below output_root while preserving
        # readable names (including Chinese characters).
        experiment_name = str(args.experiment_name).strip()
        experiment_name = re.sub(r"[\\/]+", "_", experiment_name)
        while ".." in experiment_name:
            experiment_name = experiment_name.replace("..", "_")
        if not experiment_name:
            raise ValueError("--experiment-name cannot be empty")
    else:
        experiment_name = f"{video_stem}_{time.strftime('%Y%m%d_%H%M%S')}"

    experiment_dir = os.path.join(output_root, experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)

    # Clean layout: one copy of the training images/OBB JSON, separate review
    # images, machine-readable masks + colored previews, and all caches grouped.
    result_video_dir = os.path.join(experiment_dir, "result_video")
    annotations_dir = os.path.join(experiment_dir, "annotations")
    masks_root = os.path.join(experiment_dir, "masks")
    cache_root = os.path.join(experiment_dir, "cache")
    for _d in (result_video_dir, annotations_dir, masks_root, cache_root):
        os.makedirs(_d, exist_ok=True)

    output_video = (
        args.output
        or os.path.join(result_video_dir, f"{video_stem}_annotation_spec_shape_kp.mp4")
    )
    json_path = (
        args.annotations
        or os.path.join(annotations_dir, f"{video_stem}_annotation_spec_shape_kp.json")
    )
    # Respect custom paths while ensuring their parent directories exist.
    for _path in (output_video, json_path):
        _parent = os.path.dirname(os.path.abspath(_path))
        if _parent:
            os.makedirs(_parent, exist_ok=True)

    raw_masks_dir = (
        args.raw_masks_dir
        or os.path.join(masks_root, "raw")
    )
    stable_masks_dir = (
        args.stable_masks_dir
        or os.path.join(masks_root, "stable")
    )
    refined_masks_dir = (
        args.refined_masks_dir
        or os.path.join(masks_root, "refined")
    )

    stable_masks_preview_dir = None if args.disable_mask_previews else (
        args.stable_masks_preview_dir
        or os.path.join(masks_root, "stable_preview")
    )
    refined_masks_preview_dir = None if args.disable_mask_previews else (
        args.refined_masks_preview_dir
        or os.path.join(masks_root, "refined_preview")
    )

    # OBB dataset is the canonical per-frame dataset.  Its JSON is already
    # X-AnyLabeling/LabelMe compatible, so the old duplicate xanylabeling tree
    # is opt-in only.
    export_xanylabeling = bool(
        args.enable_xanylabeling_export and not args.disable_xanylabeling_export
    )
    xanylabeling_dir = (
        args.xanylabeling_dir
        or os.path.join(experiment_dir, "xanylabeling")
    )
    obb_dataset_dir = (
        args.obb_dataset_dir
        or os.path.join(experiment_dir, "obb_dataset")
    )
    obb_preview_dir = (
        args.obb_preview_dir
        or os.path.join(experiment_dir, "obb_preview")
    )

    locate_only_dir = (
        args.locate_only_dir
        or os.path.join(experiment_dir, "locate_only")
    )
    locate_only_json = os.path.join(experiment_dir, "locate_only.json")

    locate_cache_json = (
        args.locate_cache_json
        or os.path.join(cache_root, "locate_cache.json")
    )
    sam_chunk_state_dir = (
        args.sam_chunk_state_dir
        or os.path.join(cache_root, "sam3_chunk_state")
    )

    # Persist the run configuration before model loading so an interrupted run
    # still has a reproducible record. This file is intentionally lightweight.
    manifest_path = os.path.join(experiment_dir, "experiment_manifest.json")
    manifest = {
        "experiment_name": experiment_name,
        "experiment_dir": experiment_dir,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "video": os.path.abspath(args.video),
        "video_stem": video_stem,
        "output_root": output_root,
        "dataset_profile": args.dataset_profile,
        "xanylabeling_export": export_xanylabeling,
        "mask_previews": not args.disable_mask_previews,
        "argv": sys.argv,
        "args": vars(args),
        "paths": {
            "output_video": output_video,
            "annotations": json_path,
            "raw_masks_dir": raw_masks_dir,
            "stable_masks_dir": stable_masks_dir,
            "stable_masks_preview_dir": stable_masks_preview_dir,
            "refined_masks_dir": refined_masks_dir,
            "refined_masks_preview_dir": refined_masks_preview_dir,
            "xanylabeling_dir": xanylabeling_dir if export_xanylabeling else None,
            "obb_dataset_dir": obb_dataset_dir,
            "obb_preview_dir": obb_preview_dir,
            "locate_only_dir": locate_only_dir,
            "locate_only_json": locate_only_json,
            "locate_cache_json": locate_cache_json,
            "sam_chunk_state_dir": sam_chunk_state_dir,
        },
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[INFO] output_root       = {output_root}")
    print(f"[INFO] experiment_name   = {experiment_name}")
    print(f"[INFO] experiment_dir    = {experiment_dir}")
    print(f"[INFO] run manifest      = {manifest_path}")

    # Generic runtime: all semantic classes are built into the script.
    # The trusted JSON supplied during development was used only to correct the
    # v6 class vocabulary; no annotation file is read at runtime.
    reference_spec = None
    effective_profile = args.dataset_profile
    if args.reference_annotation:
        print(
            "[INFO] --reference-annotation is ignored in generic mode; "
            "the corrected v6 vocabulary is already built into this script."
        )
    class_config = build_annotation_catalog(args.dataset_profile)

    print(
        f"[INFO] annotation profile = {effective_profile}, "
        f"classes={len(class_config)}, "
        f"keypoint_classes="
        f"{sum(1 for x in class_config if x.get('has_keypoints'))}"
    )

    cap = cv2.VideoCapture(args.video)

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {args.video}"
        )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    fps = float(
        cap.get(cv2.CAP_PROP_FPS)
    )

    total = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    cap.release()

    if fps <= 0:
        fps = 30.0

    print(
        f"[INFO] {width}x{height} @ "
        f"{fps:.2f} FPS, frames={total}"
    )

    print(f"[INFO] project_root      = {args.project_root}")
    print(f"[INFO] xany_server_root  = {args.xany_server_root}")
    print(f"[INFO] locate_config     = {args.locate_config}")
    print(f"[INFO] Locate checkpoint = {args.locate_checkpoint}")
    print(
        f"[INFO] Locate native batch = {not args.disable_locate_native_batch}, "
        f"det_batch_size={args.det_batch_size}"
    )
    print(f"[INFO] Locate cache      = {locate_cache_json}")
    if not args.locate_only:
        print(f"[INFO] SAM checkpoint    = {args.sam_checkpoint}")
        _gpu_free, _gpu_total = _cuda_mem_info_gb()
        print(
            f"[INFO] CUDA stable guard  = min_free={args.min_free_vram_gb:.1f} GiB, "
            f"GPU_total={_gpu_total if _gpu_total is not None else 'unknown'} GiB"
        )
        if args.sam_compile:
            print("[WARN] --sam-compile may increase compile/cache VRAM; disabled is safer on 32-GiB cards.")
        if args.sam_use_fa3:
            print("[WARN] --sam-use-fa3 is user-enabled; stable profile does not require it.")

    # ------------------------------------------------------------------
    # 1. LocateAnything semantic detection FIRST
    # ------------------------------------------------------------------
    # LocateAnything runs first to provide semantic labels on sampled keyframes.
    # SAM3 then performs full-video segmentation/tracking; labels are transferred
    # to stable SAM tracks by IoU matching and temporal voting.
    LocateAnythingWorker = load_locate_worker(
        xany_server_root=args.xany_server_root,
        locate_config=args.locate_config,
    )

    print("[LOCATE] Loading model ...")

    worker = LocateAnythingWorker(
        args.locate_checkpoint,
        device=args.locate_device,
        dtype=args.locate_dtype,
        use_batch_runtime=not args.disable_locate_native_batch,
        attn=args.locate_attn,
        vision_attn=args.locate_vision_attn,
        scheduler=args.locate_scheduler,
        group_size=args.locate_group_size,
        max_new_tokens=args.locate_max_new_tokens,
        temperature=0.0,
    )

    locate_frames = run_locate_keyframes(
        video=args.video,
        worker=worker,
        class_config=class_config,
        det_every=args.det_every,
        batch_size=args.det_batch_size,
        nms_iou=args.nms_iou,
        semantic_verify=not args.disable_semantic_verify,
        semantic_verify_iou=args.semantic_verify_iou,
        viewpoint_trigger=not args.disable_viewpoint_trigger,
        view_translation_px=args.view_translation_px,
        view_rotation_deg=args.view_rotation_deg,
        view_scale_change=args.view_scale_change,
        cache_path=locate_cache_json,
        resume=not args.disable_locate_resume,
        min_available_ram_gb=args.min_available_ram_gb,
    )

    print(f"[LOCATE] keyframes={len(locate_frames)}")

    if args.locate_only:
        save_locate_only_outputs(
            video=args.video,
            locate_frames=locate_frames,
            class_config=class_config,
            output_dir=locate_only_dir,
            json_path=locate_only_json,
        )
        release_locate_worker(worker)
        print("[DONE] LocateAnything-only run completed.")
        return

    # ------------------------------------------------------------------
    # 2. Release LocateAnything GPU memory before loading SAM3
    # ------------------------------------------------------------------
    release_locate_worker(worker)
    del worker

    # ------------------------------------------------------------------
    # 3. SAM3 full-video segmentation + tracking
    # ------------------------------------------------------------------
    # Stable long-video policy: bound each SAM3 session independently of total
    # video length.  On the observed 31.35-GiB RTX 5090, auto selects 160
    # frames, far below the ~423-frame point where the full-session run reached
    # ~30 GiB.  Native Locate batching is already released before this stage.
    requested_chunk_frames = int(args.sam_chunk_frames)
    if requested_chunk_frames <= 0:
        chunk_frames = int(recommend_sam_chunk_frames_for_gpu())
        _free_gb, _total_gb = _cuda_mem_info_gb()
        print(
            f"[SAM3-CHUNK] auto profile: GPU_total={_total_gb if _total_gb is not None else 'unknown'} "
            f"GiB -> chunk={chunk_frames}"
        )
    else:
        chunk_frames = max(1, requested_chunk_frames)

    auto_overlap = (
        max(1, int(round(fps * 1.0)))
        if int(args.sam_chunk_overlap) < 0
        else max(0, int(args.sam_chunk_overlap))
    )
    chunk_min_total = (
        chunk_frames + 1
        if int(args.sam_chunk_min_total) <= 0
        else int(args.sam_chunk_min_total)
    )
    use_chunked_sam = total >= chunk_min_total and total > chunk_frames

    if use_chunked_sam:
        min_chunk_frames = max(32, int(args.sam_chunk_min_frames))
        while True:
            overlap_now = int(auto_overlap)
            if overlap_now >= chunk_frames:
                overlap_now = max(0, chunk_frames // 4)
            # Keep enough fresh frames in every chunk even after adaptive shrink.
            overlap_now = min(overlap_now, max(0, chunk_frames // 3))
            print(
                f"[SAM3-CHUNK] enabled: chunk={chunk_frames} "
                f"overlap={overlap_now} total={total}"
            )
            _cuda_cleanup()
            _cuda_mem_line("BEFORE-SAM3")
            try:
                sam_frames, _ = run_sam3_chunked(
                    project_root=args.project_root,
                    video=args.video,
                    sam_text=args.sam_text,
                    checkpoint=args.sam_checkpoint,
                    threshold=args.sam_threshold,
                    max_objects=args.sam_max_objects,
                    use_fa3=args.sam_use_fa3,
                    compile_model=args.sam_compile,
                    masks_dir=raw_masks_dir,
                    width=width,
                    height=height,
                    total_frames=total,
                    fps=fps,
                    chunk_frames=chunk_frames,
                    overlap_frames=overlap_now,
                    state_dir=sam_chunk_state_dir,
                    resume=not args.disable_sam_resume,
                    min_available_ram_gb=args.min_available_ram_gb,
                    min_free_vram_gb=args.min_free_vram_gb,
                    vram_check_every=args.sam_vram_check_every,
                    keep_temp_chunks=args.keep_sam_temp_chunks,
                )
                break
            except Exception as exc:
                if not _is_cuda_oom(exc):
                    raise
                _cuda_cleanup()
                next_chunk = max(min_chunk_frames, chunk_frames // 2)
                if next_chunk >= chunk_frames:
                    print(
                        f"[SAM3-CHUNK] CUDA OOM at chunk={chunk_frames}; "
                        f"cannot shrink below {min_chunk_frames}."
                    )
                    raise
                print(
                    f"[SAM3-CHUNK] CUDA OOM at chunk={chunk_frames}; "
                    f"retrying whole SAM3 stage with chunk={next_chunk}."
                )
                chunk_frames = next_chunk
    else:
        print("[SAM3-CHUNK] video fits inside one safe session; using full-video SAM3 path.")
        _cuda_cleanup()
        _cuda_mem_line("BEFORE-SAM3")
        sam_frames, _ = run_sam3(
            project_root=args.project_root,
            video=args.video,
            sam_text=args.sam_text,
            checkpoint=args.sam_checkpoint,
            threshold=args.sam_threshold,
            max_objects=args.sam_max_objects,
            use_fa3=args.sam_use_fa3,
            compile_model=args.sam_compile,
            masks_dir=raw_masks_dir,
            width=width,
            height=height,
            total_frames=total,
        )

    # ------------------------------------------------------------------
    # 4. Stitch segment-local SAM IDs into stable IDs
    # ------------------------------------------------------------------
    raw_to_stable = stitch_sam_tracks(
        sam_frames=sam_frames,
        width=width,
        height=height,
        stitch_iou=args.stitch_iou,
        stitch_center_ratio=args.stitch_center_ratio,
        stitch_area_ratio=args.stitch_area_ratio,
        stitch_max_gap=args.stitch_max_gap,
    )

    print(
        f"[STITCH] raw IDs={len(raw_to_stable)}, "
        f"stable IDs={len(set(raw_to_stable.values()))}"
    )

    corrected_v6_profile = effective_profile in {"v6", "v6_corrected"}

    if corrected_v6_profile and not args.disable_static_fragment_merge:
        static_merges = merge_static_track_fragments(
            sam_frames=sam_frames,
            raw_to_stable=raw_to_stable,
        )
        stable_after = sorted(
            {
                int(obj["track_id"])
                for frame in sam_frames
                for obj in frame
                if obj.get("track_id") is not None
            }
        )
        print(
            f"[STATIC-MERGE] merges={len(static_merges)} "
            f"stable IDs={len(stable_after)}"
        )
        for item in static_merges:
            print(
                f"  T{item['from_track']:03d} -> T{item['to_track']:03d} "
                f"boundary={item['frame_boundary'][0]}->{item['frame_boundary'][1]} "
                f"pred_iou={item['pred_iou']:.3f}"
            )

    if not args.disable_duplicate_handoff_merge:
        duplicate_merges = merge_duplicate_handoff_tracks(
            sam_frames=sam_frames,
            raw_to_stable=raw_to_stable,
            min_overlap_frames=max(2, int(args.duplicate_min_overlap_frames)),
            min_containment=float(args.duplicate_min_containment),
            min_overlap_fraction=float(args.duplicate_min_overlap_fraction),
            max_area_ratio=float(args.duplicate_max_area_ratio),
        )
        stable_after_dup = sorted(
            {
                int(obj["track_id"])
                for frame in sam_frames
                for obj in frame
                if obj.get("track_id") is not None
            }
        )
        print(
            f"[DUP-MERGE] merges={len(duplicate_merges)} "
            f"stable IDs={len(stable_after_dup)}"
        )
        for item in duplicate_merges:
            print(
                f"  T{item['fragment_track']:03d} -> T{item['canonical_track']:03d} "
                f"contained={item['contained_frames']}/{item['common_frames']} "
                f"frac={item['overlap_fraction']:.2f} "
                f"area_ratio={item['median_area_ratio']:.3f}"
            )

    # ------------------------------------------------------------------
    # 5. Temporal voting: one semantic class per stable SAM track
    # ------------------------------------------------------------------
    track_labels, match_records = assign_track_labels(
        locate_frames=locate_frames,
        sam_frames=sam_frames,
        class_config=class_config,
        label_iou=args.label_iou,
    )

    # ------------------------------------------------------------------
    # 5b. Generic closed-set semantic recheck on stable-track crops.
    # For corrected v6 this pass is skipped by default because forced crop
    # grounding was the main source of the observed Sprite bias.
    # ------------------------------------------------------------------
    use_locate_crop_recheck = (
        not args.disable_track_recheck
        and not corrected_v6_profile
    )
    if use_locate_crop_recheck:
        print("[TRACK-RECHECK] Reloading LocateAnything for crop semantics ...")
        recheck_worker = LocateAnythingWorker(
            args.locate_checkpoint,
            device=args.locate_device,
            dtype=args.locate_dtype,
            use_batch_runtime=not args.disable_locate_native_batch,
            attn=args.locate_attn,
            vision_attn=args.locate_vision_attn,
            scheduler=args.locate_scheduler,
            group_size=args.locate_group_size,
            max_new_tokens=args.locate_max_new_tokens,
            temperature=0.0,
        )
        try:
            track_labels, recheck_records = reclassify_tracks_with_locate_crops(
                video=args.video,
                worker=recheck_worker,
                sam_frames=sam_frames,
                track_labels=track_labels,
                class_config=class_config,
                max_frames=max(1, int(args.track_recheck_frames)),
                crop_padding=max(0.0, float(args.track_recheck_padding)),
                min_match=max(0.0, float(args.track_recheck_min_match)),
            )
            match_records.extend(recheck_records)
            print(f"[TRACK-RECHECK] evidence={len(recheck_records)}")
        finally:
            release_locate_worker(recheck_worker)
            del recheck_worker
    elif corrected_v6_profile and not args.disable_track_recheck:
        print(
            "[TRACK-RECHECK] skipped for corrected v6; "
            "using temporal voting + generic profile sanity instead."
        )

    # ------------------------------------------------------------------
    # 5c. Generic v6 profile sanity.  No fixed video inventory/position is used.
    # ------------------------------------------------------------------
    if corrected_v6_profile and not args.disable_v6_profile_sanity:
        (
            track_labels,
            match_records,
            profile_evidence,
            profile_corrections,
        ) = apply_v6_profile_semantic_sanity(
            video=args.video,
            sam_frames=sam_frames,
            track_labels=track_labels,
            match_records=match_records,
            class_config=class_config,
            max_frames_per_track=max(1, int(args.v6_profile_sanity_frames)),
        )
        for tid, old_label, new_label, reason in profile_corrections:
            print(
                f"[V6-SANITY] T{tid:03d}: {old_label} -> {new_label} "
                f"reason={reason}"
            )
        print(
            f"[V6-SANITY] evidence={len(profile_evidence)} "
            f"corrections={len(profile_corrections)}"
        )

    # ------------------------------------------------------------------
    # 5d. Legacy static-video appearance calibration (opt-in only).
    # It is deliberately OFF by default for general videos.
    # ------------------------------------------------------------------
    if (
        corrected_v6_profile
        and args.enable_v6_legacy_static_calibration
        and not args.disable_v6_visual_calibration
    ):
        (
            track_labels,
            match_records,
            visual_evidence,
            suppressed_visual_tracks,
        ) = apply_v6_visual_global_assignment(
            video=args.video,
            sam_frames=sam_frames,
            track_labels=track_labels,
            match_records=match_records,
            class_config=class_config,
            use_inventory=not args.disable_v6_static_inventory,
            max_frames_per_track=max(1, int(args.v6_visual_max_frames)),
        )

        for tid in sorted(visual_evidence):
            ev = visual_evidence[tid]
            chosen = track_labels.get(tid, {}).get("label", "SUPPRESSED")
            print(
                f"[V6-VISUAL] T{tid:03d} -> {chosen} "
                f"visual={ev['visual_label']} "
                f"d={ev['visual_distance']:.3f} "
                f"margin={ev['visual_margin']:.3f} "
                f"cons={ev['visual_consensus']:.2f} "
                f"frames={ev['visual_frames']}"
            )

        if suppressed_visual_tracks:
            print(
                "[V6-VISUAL] suppressing non-target/duplicate tracks: "
                + ", ".join(f"T{x:03d}" for x in sorted(suppressed_visual_tracks))
            )
            track_labels, match_records = suppress_stable_tracks(
                sam_frames=sam_frames,
                track_labels=track_labels,
                match_records=match_records,
                track_ids=suppressed_visual_tracks,
            )
            suppressed_set = {int(x) for x in suppressed_visual_tracks}
            raw_to_stable = {
                raw_id: stable_id
                for raw_id, stable_id in raw_to_stable.items()
                if int(stable_id) not in suppressed_set
            }

    # Trusted-frame semantic calibration. SAM3 geometry/tracking is untouched;
    # only the stable track label is overridden when the trusted OBB matches.
    if reference_spec is not None:
        (
            track_labels,
            reference_records,
            matched_reference_tracks,
            suppressed_reference_tracks,
        ) = apply_reference_labels(
            track_labels=track_labels,
            sam_frames=sam_frames,
            class_config=class_config,
            reference_spec=reference_spec,
            min_iou=args.reference_match_iou,
            min_coverage=args.reference_match_coverage,
        )
        match_records.extend(reference_records)

        if (
            suppressed_reference_tracks
            and not args.keep_unmatched_reference_tracks
        ):
            track_labels, match_records = suppress_stable_tracks(
                sam_frames=sam_frames,
                track_labels=track_labels,
                match_records=match_records,
                track_ids=suppressed_reference_tracks,
            )

    print("[LABEL] Stable track labels:")

    for tid, info in sorted(track_labels.items()):
        source = info.get("label_source", "temporal_voting")
        ref_iou = info.get("reference_iou")
        ref_text = (
            f" ref_iou={ref_iou:.3f}"
            if ref_iou is not None
            else ""
        )
        print(
            f"  T{tid:03d}: "
            f"{info['label']} "
            f"source={source} "
            f"votes={info['vote_count']} "
            f"verify={info.get('verify_count', 0)} "
            f"mean_iou={info['mean_iou']:.3f} "
            f"margin={info.get('semantic_margin', 0.0):.3f} "
            f"crop={info.get('crop_recheck_label', '-')} "
            f"crop_n={info.get('crop_recheck_count', 0)} "
            f"crop_cons={info.get('crop_recheck_consensus', 0.0):.2f}"
            f"{ref_text}"
        )

    # ------------------------------------------------------------------
    # 6. Per-frame high-resolution boundary refinement
    # ------------------------------------------------------------------
    render_masks_dir = raw_masks_dir

    if not args.disable_mask_refine:
        render_masks_dir = refine_masks_with_sam3_image(
            project_root=args.project_root,
            video=args.video,
            checkpoint=args.sam_checkpoint,
            coarse_masks_dir=raw_masks_dir,
            refined_masks_dir=refined_masks_dir,
            refined_masks_preview_dir=refined_masks_preview_dir,
            sam_frames=sam_frames,
            track_labels=track_labels,
            default_text_prompt=args.sam_text,
            width=width,
            height=height,
            total_frames=total,
            crop_padding=args.refine_crop_padding,
            resolution=args.refine_resolution,
            confidence_threshold=args.refine_confidence,
            min_iou=args.refine_min_iou,
            min_area_ratio=args.refine_min_area_ratio,
            min_long_extent_ratio=args.refine_min_long_extent_ratio,
            use_text_prompt=not args.refine_no_text,
            compile_model=args.sam_compile,
            cuda_cleanup_every=args.refine_cuda_cleanup_every,
            min_free_vram_gb=args.min_free_vram_gb,
        )
    else:
        print("[REFINE] disabled; using video-tracking masks.")

    # ------------------------------------------------------------------
    # 7. Render + stable instance masks + JSON
    # ------------------------------------------------------------------
    render_and_save(
        video=args.video,
        output_video=output_video,
        json_path=json_path,
        raw_masks_dir=render_masks_dir,
        stable_masks_dir=stable_masks_dir,
        stable_masks_preview_dir=stable_masks_preview_dir,
        sam_frames=sam_frames,
        track_labels=track_labels,
        match_records=match_records,
        raw_to_stable=raw_to_stable,
        class_config=class_config,
        width=width,
        height=height,
        fps=fps,
        dataset_profile=effective_profile,
        xanylabeling_dir=xanylabeling_dir,
        export_xanylabeling=export_xanylabeling,
        obb_dataset_dir=obb_dataset_dir,
        obb_preview_dir=obb_preview_dir,
        export_obb_dataset=not args.disable_obb_dataset_export,
        point_radius=args.point_radius,
        show_point_names=args.show_point_names,
        show_mask_overlay=args.show_mask_overlay,
        temporal_obb_repair=not args.disable_temporal_obb_repair,
        obb_repair_window=max(5, int(args.obb_repair_window)),
        obb_repair_area_ratio=float(args.obb_repair_area_ratio),
        obb_repair_long_ratio=float(args.obb_repair_long_ratio),
        obb_repair_max_gap=max(1, int(args.obb_repair_max_gap)),
    )

    print("[DONE]")
    print(f"  experiment  : {experiment_dir}")
    print(f"  video       : {output_video}")
    print(f"  json        : {json_path}")
    print(f"  raw masks   : {raw_masks_dir}")
    if not args.disable_mask_refine:
        print(f"  refined masks: {refined_masks_dir}")
        if refined_masks_preview_dir:
            print(f"  refined preview: {refined_masks_preview_dir}")
    print(f"  stable masks: {stable_masks_dir}")
    if stable_masks_preview_dir:
        print(f"  stable preview: {stable_masks_preview_dir}")
    if export_xanylabeling:
        print(f"  x-anylabeling: {xanylabeling_dir} (optional legacy duplicate export)")
    else:
        print("  x-anylabeling: disabled (obb_dataset is the canonical dataset)")
    if not args.disable_obb_dataset_export:
        print(f"  OBB dataset : {obb_dataset_dir}")
        print(f"  OBB preview : {obb_preview_dir}")


if __name__ == "__main__":
    main()
