"""LocateAnything loading, native batching, parsing, verification, NMS, and keyframe inference."""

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

from .config import BOX_RE, REF_OR_BOX_RE
from .geometry import bbox_iou
from .runtime import (
    _load_locate_cache,
    _looks_like_local_path,
    _save_locate_cache,
    _video_signature,
    enforce_ram_guard,
    resolve_locate_config,
)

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


def _detection_gate_config(cfg):
    metadata = cfg.get("metadata") or {}
    if not isinstance(metadata, dict):
        return {}
    gate = metadata.get("detection_gate") or {}
    return gate if isinstance(gate, dict) else {}


def _detection_gate_features(frame, box, inner_margin=0.03):
    """Cheap SKU-specific visual gate measured inside one Locate HBB.

    This is intentionally used *before* temporal voting.  A forced one-class
    Locate query can return visually related bottles/cans even when they are not
    the requested SKU.  For a single-SKU collection we can reject obviously
    incompatible proposals before they ever become semantic evidence.
    """
    h_img, w_img = frame.shape[:2]
    x1 = max(0, min(w_img - 1, int(box["x1"])))
    y1 = max(0, min(h_img - 1, int(box["y1"])))
    x2 = max(0, min(w_img, int(box["x2"])))
    y2 = max(0, min(h_img, int(box["y2"])))
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    if x2 <= x1 or y2 <= y1:
        return None

    margin = max(0.0, min(0.20, float(inner_margin)))
    mx = int(round(bw * margin))
    my = int(round(bh * margin))
    if bw > 2 * mx + 4 and bh > 2 * my + 4:
        x1 += mx
        x2 -= mx
        y1 += my
        y2 -= my

    patch = frame[y1:y2, x1:x2]
    if patch.size == 0:
        return None

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hh = hsv[:, :, 0]
    ss = hsv[:, :, 1]
    vv = hsv[:, :, 2]

    def frac(cond):
        return float(np.mean(cond)) if cond.size else 0.0

    white = frac((ss < 55) & (vv > 175))
    dark = frac(vv < 75)
    green = frac((hh >= 35) & (hh < 90) & (ss > 55) & (vv > 55))
    orange = frac((hh >= 5) & (hh < 24) & (ss > 70) & (vv > 70))
    yellow = frac((hh >= 15) & (hh < 39) & (ss > 65) & (vv > 80))
    red = frac(((hh < 10) | (hh > 170)) & (ss > 75) & (vv > 55))
    blue = frac((hh >= 90) & (hh < 135) & (ss > 55) & (vv > 55))

    # Pink/peach/purple cues are intentionally separated from generic red/orange.
    # They are optional YAML-only features used by SKUs such as the pale-pink
    # Genki Forest peach bottle. Existing SKU configs remain unchanged because
    # all corresponding thresholds and weights default to neutral values.
    pink = frac(
        ((((hh < 12) | (hh > 170)) & (ss >= 25) & (ss <= 180) & (vv > 110)))
        | (((hh >= 160) & (hh <= 179)) & (ss >= 25) & (vv > 110))
    )
    peach = frac((hh >= 2) & (hh < 20) & (ss >= 25) & (ss <= 190) & (vv > 100))
    purple = frac((hh >= 135) & (hh <= 170) & (ss > 45) & (vv > 55))

    sat_mean = float(np.mean(ss) / 255.0)
    val_mean = float(np.mean(vv) / 255.0)
    aspect = float(bw) / float(max(1, bh))
    area = float(bw * bh)
    area_fraction = area / float(max(1, w_img * h_img))

    return {
        "white": white,
        "dark": dark,
        "green": green,
        "orange": orange,
        "yellow": yellow,
        "red": red,
        "blue": blue,
        "pink": pink,
        "peach": peach,
        "purple": purple,
        "sat_mean": sat_mean,
        "val_mean": val_mean,
        "aspect": aspect,
        "area": area,
        "area_fraction": area_fraction,
    }


def _passes_detection_gate(frame, box, cfg):
    gate = _detection_gate_config(cfg)
    if not gate or not bool(gate.get("enabled", False)):
        return True, None

    feat = _detection_gate_features(
        frame,
        box,
        inner_margin=float(gate.get("inner_margin", 0.03)),
    )
    if feat is None:
        return False, None

    checks = (
        feat["green"] >= float(gate.get("min_green_fraction", 0.0)),
        feat["white"] >= float(gate.get("min_white_fraction", 0.0)),
        feat["red"] >= float(gate.get("min_red_fraction", 0.0)),
        feat["blue"] >= float(gate.get("min_blue_fraction", 0.0)),
        feat["pink"] >= float(gate.get("min_pink_fraction", 0.0)),
        feat["peach"] >= float(gate.get("min_peach_fraction", 0.0)),
        feat["purple"] >= float(gate.get("min_purple_fraction", 0.0)),
        feat["dark"] <= float(gate.get("max_dark_fraction", 1.0e9)),
        feat["green"] <= float(gate.get("max_green_fraction", 1.0e9)),
        feat["blue"] <= float(gate.get("max_blue_fraction", 1.0e9)),
        feat["purple"] <= float(gate.get("max_purple_fraction", 1.0e9)),
        feat["aspect"] >= float(gate.get("min_aspect_ratio", 0.0)),
        feat["aspect"] <= float(gate.get("max_aspect_ratio", 1.0e9)),
        feat["sat_mean"] >= float(gate.get("min_sat_mean", 0.0)),
        feat["area_fraction"] >= float(gate.get("min_area_fraction", 0.0)),
        feat["green"] - feat["orange"]
        >= float(gate.get("min_green_over_orange", -1.0)),
        feat["green"] - feat["yellow"]
        >= float(gate.get("min_green_over_yellow", -1.0)),
    )
    expected_aspect = float(gate.get("expected_aspect_ratio", 0.58))
    aspect_tol = max(0.05, float(gate.get("aspect_score_tolerance", 0.45)))
    shape_score = max(
        0.0,
        1.0 - abs(feat["aspect"] - expected_aspect) / aspect_tol,
    )
    feat["shape_score"] = shape_score

    # Backward-compatible defaults preserve the soda_green behavior.  A new
    # SKU may override score_weights in YAML, e.g. a mostly-white bottle can
    # rank white + shape more strongly than saturated green.
    default_weights = {
        "white": 0.0,
        "dark": 0.0,
        "green": 2.50,
        "orange": -1.50,
        "yellow": -0.60,
        "red": 0.0,
        "blue": 0.0,
        "pink": 0.0,
        "peach": 0.0,
        "purple": 0.0,
        "sat_mean": 0.35,
        "val_mean": 0.0,
        "shape_score": 0.35,
        "area_fraction": 0.0,
    }
    custom_weights = gate.get("score_weights") or {}
    if custom_weights and not isinstance(custom_weights, dict):
        raise ValueError("metadata.detection_gate.score_weights must be a mapping")
    weights = dict(default_weights)
    for key, value in custom_weights.items():
        if key in weights:
            weights[key] = float(value)

    feat["gate_score"] = sum(
        float(weights[key]) * float(feat.get(key, 0.0))
        for key in weights
    )
    return all(checks), feat


def _limit_single_sku_detections(dets, class_config):
    """Optionally keep only the strongest SKU-compatible proposal per frame.

    A single-SKU acquisition protocol can declare at most one target object per
    frame. Enforcing this after the visual gate prevents background products
    from accumulating temporal votes as the same single class.
    """
    if len(class_config) != 1 or not dets:
        return dets
    gate = _detection_gate_config(class_config[0])
    if not gate or not bool(gate.get("enabled", False)):
        return dets
    limit = int(gate.get("max_detections_per_frame", 0) or 0)
    if limit <= 0 or len(dets) <= limit:
        return dets

    rank_feature = str(gate.get("rank_feature", "green")).strip() or "green"

    def rank(det):
        feat = det.get("detection_gate") or {}
        return (
            float(feat.get("gate_score", -1.0e9)),
            float(feat.get(rank_feature, 0.0)),
            float(det.get("verify_iou", 0.0)),
            float(det.get("locate_score") or 0.0),
            float(feat.get("area", 0.0)),
        )

    return sorted(dets, key=rank, reverse=True)[:limit]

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

def _locate_batch_closed_set_only(
    worker,
    frames,
    class_config,
    nms_iou,
):
    """One closed-set multi-class LocateAnything query per image batch.

    This mode avoids forced single-class grounding. It is intended for dense
    retail scenes where asking each SKU separately creates false positives
    (for example a red snack bag being forced into Coca-Cola). The rest of the
    original temporal pipeline remains unchanged: SAM3 tracking, stitching,
    temporal voting, track-crop recheck, appearance sanity, mask refinement and
    OBB repair still run exactly as before.
    """
    if not frames or not class_config:
        return [[] for _ in frames]

    images = [
        Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        for frame in frames
    ]
    prompts = [cfg["prompt"] for cfg in class_config]
    results = worker.detect_batch(
        [(img, prompts) for img in images],
        verbose=False,
        generation_mode="hybrid",
    )

    out = []
    for frame, result in zip(frames, results):
        h, w = frame.shape[:2]
        dets = []
        if isinstance(result, dict):
            for item in result.get("detections", []) or []:
                cfg = _map_raw_label_to_cfg(item.get("label"), class_config)
                if cfg is None:
                    continue
                box = _box1000_to_xyxy(item.get("box_1000"), w, h)
                if box is None:
                    continue
                keep, gate_feat = _passes_detection_gate(frame, box, cfg)
                if not keep:
                    continue
                box.update(
                    label=cfg["label"],
                    display=cfg["display"],
                    prompt=cfg["prompt"],
                    priority=cfg.get("priority", 0),
                    locate_score=item.get("score"),
                    verified=True,
                    verify_iou=1.0,
                    locate_source="closed_set_multiclass",
                )
                if gate_feat is not None:
                    box["detection_gate"] = gate_feat
                dets.append(box)
        dets = deduplicate(dets, nms_iou)
        dets = _limit_single_sku_detections(dets, class_config)
        dets.sort(key=lambda x: (x["y1"], x["x1"], str(x.get("label", ""))))
        out.append(dets)
    return out


def locate_batch(
    worker,
    frames,
    class_config,
    nms_iou,
    semantic_verify=True,
    semantic_verify_iou=0.35,
):
    locate_mode = os.environ.get("VIDEO_OBB_LOCATE_MODE", "").strip().lower()
    if locate_mode in {"closed_set", "closed-set", "multiclass", "closed_set_only"}:
        return _locate_batch_closed_set_only(
            worker=worker,
            frames=frames,
            class_config=class_config,
            nms_iou=nms_iou,
        )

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
                keep, gate_feat = _passes_detection_gate(frames[i], box, cfg)
                if not keep:
                    continue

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
                if gate_feat is not None:
                    box["detection_gate"] = gate_feat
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
                keep, gate_feat = _passes_detection_gate(frames[i], box, cfg)
                if not keep:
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
                if gate_feat is not None:
                    box["detection_gate"] = gate_feat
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

    out = []
    for dets in all_dets:
        dets = deduplicate(dets, nms_iou)
        dets = _limit_single_sku_detections(dets, class_config)
        dets.sort(key=lambda x: (x["y1"], x["x1"], str(x.get("label", ""))))
        out.append(dets)
    return out


def _axis_tile_starts(length, tile, overlap):
    """Return deterministic sliding-window starts that always cover both edges."""
    length = int(length)
    tile = max(32, min(int(tile), length))
    if tile >= length:
        return [0]
    overlap = float(np.clip(overlap, 0.0, 0.80))
    stride = max(1, int(round(tile * (1.0 - overlap))))
    starts = list(range(0, max(1, length - tile + 1), stride))
    last = length - tile
    if not starts or starts[-1] != last:
        starts.append(last)
    return sorted(set(int(x) for x in starts))


def _tile_windows(width, height, tile_width, tile_height, overlap):
    xs = _axis_tile_starts(width, tile_width, overlap)
    ys = _axis_tile_starts(height, tile_height, overlap)
    out = []
    for y1 in ys:
        for x1 in xs:
            x2 = min(int(width), int(x1 + tile_width))
            y2 = min(int(height), int(y1 + tile_height))
            out.append((int(x1), int(y1), int(x2), int(y2)))
    return out


def locate_batch_with_tiling(
    worker,
    frames,
    class_config,
    nms_iou,
    semantic_verify=True,
    semantic_verify_iou=0.35,
    tile_config=None,
):
    """Run full-frame LocateAnything, then tiled Locate on missed frames.

    The target discovery authority stays with LocateAnything.  Tiling only makes
    a small/far SKU occupy a larger fraction of the model input; SAM3 is not
    involved in deciding which object is the SKU.
    """
    base = locate_batch(
        worker,
        frames,
        class_config,
        nms_iou,
        semantic_verify=semantic_verify,
        semantic_verify_iou=semantic_verify_iou,
    )

    cfg = tile_config or {}
    if not isinstance(cfg, dict) or not bool(cfg.get('enabled', False)):
        return base
    if not frames:
        return base

    on_miss_only = bool(cfg.get('on_miss_only', True))
    tile_width = max(160, int(cfg.get('tile_width', 512)))
    tile_height = max(160, int(cfg.get('tile_height', 512)))
    overlap = float(cfg.get('overlap', 0.35))
    tile_batch_size = max(1, int(cfg.get('batch_size', 4)))
    reject_clipped = bool(cfg.get('reject_clipped', True))
    edge_tol = max(1, int(cfg.get('edge_tolerance_px', 4)))

    targets = [
        i for i, dets in enumerate(base)
        if (not on_miss_only) or (len(dets) == 0)
    ]
    if not targets:
        return base

    tile_frames = []
    tile_meta = []
    for frame_idx in targets:
        frame = frames[frame_idx]
        h, w = frame.shape[:2]
        for x1, y1, x2, y2 in _tile_windows(
            w, h, tile_width, tile_height, overlap
        ):
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            tile_frames.append(crop)
            tile_meta.append((frame_idx, x1, y1, x2, y2, w, h))

    if not tile_frames:
        return base

    print(
        f"[LOCATE-TILE] frames={len(targets)} tiles={len(tile_frames)} "
        f"tile={tile_width}x{tile_height} overlap={overlap:.2f}"
    )

    mapped_by_frame = {i: [] for i in targets}
    for start in range(0, len(tile_frames), tile_batch_size):
        crops = tile_frames[start:start + tile_batch_size]
        metas = tile_meta[start:start + tile_batch_size]
        # One-class semantic verification is redundant on tiles and doubles the
        # expensive VLM work.  The SKU-specific visual gate is still applied by
        # locate_batch, and the full-frame pass already performed verification.
        crop_results = locate_batch(
            worker,
            crops,
            class_config,
            nms_iou,
            semantic_verify=False,
            semantic_verify_iou=semantic_verify_iou,
        )
        for dets, meta, crop in zip(crop_results, metas, crops):
            frame_idx, ox, oy, tx2, ty2, full_w, full_h = meta
            ch, cw = crop.shape[:2]
            for det in dets:
                # Reject proposals clipped by an *internal* tile border.  With
                # overlap another tile should contain the full object, and this
                # avoids propagating half-can boxes into SAM3.
                if reject_clipped:
                    clipped_left = det['x1'] <= edge_tol and ox > 0
                    clipped_top = det['y1'] <= edge_tol and oy > 0
                    clipped_right = det['x2'] >= cw - 1 - edge_tol and tx2 < full_w
                    clipped_bottom = det['y2'] >= ch - 1 - edge_tol and ty2 < full_h
                    if clipped_left or clipped_top or clipped_right or clipped_bottom:
                        continue

                mapped = dict(det)
                mapped['x1'] = int(np.clip(int(det['x1']) + ox, 0, full_w - 1))
                mapped['y1'] = int(np.clip(int(det['y1']) + oy, 0, full_h - 1))
                mapped['x2'] = int(np.clip(int(det['x2']) + ox, 0, full_w - 1))
                mapped['y2'] = int(np.clip(int(det['y2']) + oy, 0, full_h - 1))
                if mapped['x2'] <= mapped['x1'] or mapped['y2'] <= mapped['y1']:
                    continue
                mapped['locate_source'] = 'tile'
                mapped['tile_xyxy'] = [int(ox), int(oy), int(tx2), int(ty2)]
                mapped_by_frame[frame_idx].append(mapped)

    for frame_idx in targets:
        merged = list(base[frame_idx]) + mapped_by_frame.get(frame_idx, [])
        merged = deduplicate(merged, nms_iou)
        merged = _limit_single_sku_detections(merged, class_config)
        merged.sort(key=lambda x: (x['y1'], x['x1'], str(x.get('label', ''))))
        base[frame_idx] = merged
        if merged:
            source = merged[0].get('locate_source', 'full')
            print(
                f"[LOCATE-TILE] recovered local_frame={frame_idx} "
                f"detections={len(merged)} source={source}"
            )

    return base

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
    tile_config=None,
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
        "tile_config": tile_config if isinstance(tile_config, dict) else None,
        "classes": [
            {
                "label": x.get("label"),
                "prompt": x.get("prompt"),
                "priority": x.get("priority", 0),
                "detection_gate": (x.get("metadata") or {}).get("detection_gate"),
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
        results = locate_batch_with_tiling(
            worker,
            frames,
            class_config,
            nms_iou,
            semantic_verify=semantic_verify,
            semantic_verify_iou=semantic_verify_iou,
            tile_config=tile_config,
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

    # If the normal cadence produced too few anchors, stay within the same
    # LocateAnything stage and scan intermediate frames more densely.  This is
    # specifically for small/far SKUs: SAM3 still never becomes the detector.
    tile_cfg = tile_config if isinstance(tile_config, dict) else {}
    recovery_every = int(tile_cfg.get("recovery_det_every", 0) or 0)
    min_anchor_count = int(tile_cfg.get("min_anchor_count", 0) or 0)
    current_hits = sum(1 for dets in out.values() if dets)
    if (
        bool(tile_cfg.get("enabled", False))
        and recovery_every > 0
        and recovery_every < max(1, int(det_every))
        and min_anchor_count > 0
        and current_hits < min_anchor_count
    ):
        print(
            f"\n[LOCATE-DENSE] only {current_hits} anchor(s); "
            f"rescanning every {recovery_every} frame(s) with tiled fallback"
        )
        cap2 = cv2.VideoCapture(video)
        if not cap2.isOpened():
            raise RuntimeError(f"Cannot reopen video for dense Locate scan: {video}")
        dense_ids = []
        dense_frames = []

        def flush_dense():
            if not dense_frames:
                return
            enforce_ram_guard(min_available_ram_gb, where="Locate dense batch")
            results = locate_batch_with_tiling(
                worker,
                dense_frames,
                class_config,
                nms_iou,
                semantic_verify=semantic_verify,
                semantic_verify_iou=semantic_verify_iou,
                tile_config=tile_cfg,
            )
            for frame_id, dets in zip(dense_ids, results):
                out[frame_id] = dets
            _save_locate_cache(cache_path, signature, out)

        try:
            fid2 = 0
            while True:
                ok, frame = cap2.read()
                if not ok:
                    break
                if fid2 % recovery_every == 0 and fid2 not in out:
                    dense_ids.append(fid2)
                    dense_frames.append(frame)
                    if len(dense_frames) >= batch_size:
                        flush_dense()
                        dense_ids.clear()
                        dense_frames.clear()
                fid2 += 1
            flush_dense()
            _save_locate_cache(cache_path, signature, out)
        finally:
            cap2.release()

        current_hits = sum(1 for dets in out.values() if dets)
        print(f"[LOCATE-DENSE] anchors after recovery={current_hits}")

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
