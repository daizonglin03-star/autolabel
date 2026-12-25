"""External SKU catalog loading and validation.

This module turns a YAML file into the same ``class_config`` dictionaries used
by the original pipeline.  The rest of the detection / SAM3 / tracking / OBB
pipeline therefore does not need to know whether classes came from a built-in
legacy profile or an external SKU catalog.
"""

from __future__ import annotations

import hashlib
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml


_ALLOWED_KEYPOINT_MODES = {"none", "corners", "center"}
POSE_KEYPOINT_NAMES = ("top-left", "bottom-left", "top-right", "bottom-right")
_ALLOWED_KEYPOINT_FACES = {"fixed_face", "large_face", "small_face"}
_ALLOWED_ANNOTATION_TYPES = {"rotation"}
_ALLOWED_APPEARANCE_FEATURES = {
    "white",
    "dark",
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "pink",
    "peach",
    "purple",
    "sat_mean",
    "val_mean",
}
_ALLOWED_RULE_OPS = {">=", ">", "<=", "<", "==", "!="}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    raise ValueError(f"Expected boolean, got {type(value).__name__}: {value!r}")


def _normalize_class(raw: Dict[str, Any], index: int) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"classes[{index}] must be a mapping")

    label = str(raw.get("label", "")).strip()
    prompt = str(raw.get("prompt", "")).strip()
    if not label:
        raise ValueError(f"classes[{index}].label is required")
    if not prompt:
        raise ValueError(f"classes[{index}].prompt is required for {label!r}")

    # The local LocateAnything multi-category backend treats commas/newlines as
    # category separators.  Rejecting them here prevents subtle prompt splitting
    # bugs when users add a new SKU.
    if "," in prompt or "\n" in prompt or "\r" in prompt:
        raise ValueError(
            f"SKU {label!r} prompt contains a comma/newline. "
            "Use a single descriptive phrase without commas because the local "
            "LocateAnything backend uses commas/newlines as category separators."
        )

    display = str(raw.get("display", label)).strip() or label
    priority = int(raw.get("priority", 100))
    annotation_type = str(raw.get("annotation_type", "rotation")).strip()
    if annotation_type not in _ALLOWED_ANNOTATION_TYPES:
        raise ValueError(
            f"SKU {label!r}: annotation_type={annotation_type!r} is unsupported; "
            f"supported={sorted(_ALLOWED_ANNOTATION_TYPES)}"
        )

    # ``pose_enabled`` is the explicit per-SKU control introduced for the
    # four-corner pose upgrade.  ``has_keypoints`` / ``keypoint_mode`` remain
    # supported for backward compatibility with older catalog files.
    raw_pose_enabled = raw.get("pose_enabled")
    raw_has_keypoints = raw.get("has_keypoints")
    raw_keypoint_mode = raw.get("keypoint_mode")

    if raw_pose_enabled is not None:
        pose_enabled = _as_bool(raw_pose_enabled)
        if raw_has_keypoints is not None:
            legacy_has = _as_bool(raw_has_keypoints)
            if legacy_has != pose_enabled:
                raise ValueError(
                    f"SKU {label!r}: pose_enabled={pose_enabled} conflicts with "
                    f"has_keypoints={legacy_has}"
                )
        has_keypoints = pose_enabled
        if raw_keypoint_mode is None:
            keypoint_mode = "corners" if pose_enabled else "none"
        else:
            keypoint_mode = str(raw_keypoint_mode).strip()
            if pose_enabled and keypoint_mode != "corners":
                raise ValueError(
                    f"SKU {label!r}: pose_enabled=true requires "
                    "keypoint_mode=corners because SKU pose is defined as "
                    "four corners (top-left,bottom-left,top-right,bottom-right)"
                )
            if not pose_enabled:
                keypoint_mode = "none"
    else:
        # v1.4 policy: Pose is ON by default.  A SKU becomes OBB-only only
        # when the catalog explicitly says pose_enabled:false or an older
        # compatibility field explicitly disables keypoints.
        if raw_has_keypoints is None and raw_keypoint_mode is None:
            pose_enabled = True
            has_keypoints = True
            keypoint_mode = "corners"
        else:
            keypoint_mode = str(raw.get("keypoint_mode", "corners")).strip()
            has_keypoints = raw_has_keypoints
            if has_keypoints is None:
                has_keypoints = keypoint_mode != "none"
            has_keypoints = _as_bool(has_keypoints)
            if not has_keypoints:
                keypoint_mode = "none"
            pose_enabled = bool(has_keypoints and keypoint_mode == "corners")

    if keypoint_mode not in _ALLOWED_KEYPOINT_MODES:
        raise ValueError(
            f"SKU {label!r}: keypoint_mode={keypoint_mode!r} is unsupported; "
            f"supported={sorted(_ALLOWED_KEYPOINT_MODES)}"
        )

    keypoint_face = str(raw.get("keypoint_face", "fixed_face")).strip()
    if keypoint_face not in _ALLOWED_KEYPOINT_FACES:
        raise ValueError(
            f"SKU {label!r}: keypoint_face={keypoint_face!r} is unsupported; "
            f"supported={sorted(_ALLOWED_KEYPOINT_FACES)}"
        )

    # Backward-compatible legacy field. v1.6 keeps accepting it so older SKU
    # catalogs load unchanged, but strict-edge pose no longer moves points
    # inward. The value is preserved only for audit/compatibility.
    pose_surface_inset = float(raw.get("pose_surface_inset", 0.08))
    if not 0.0 <= pose_surface_inset <= 0.30:
        raise ValueError(
            f"SKU {label!r}: pose_surface_inset must be in [0.0, 0.30]"
        )

    # Temporal Pose filtering is motion-compensated by the track centre and
    # in-plane orientation. ``alpha`` controls residual shape update after that
    # compensation; smaller values suppress SAM edge breathing more strongly.
    pose_temporal_alpha = float(raw.get("pose_temporal_alpha", 0.20))
    if not 0.05 <= pose_temporal_alpha <= 1.0:
        raise ValueError(
            f"SKU {label!r}: pose_temporal_alpha must be in [0.05, 1.0]"
        )
    pose_temporal_max_step_ratio = float(
        raw.get("pose_temporal_max_step_ratio", 0.04)
    )
    if not 0.005 <= pose_temporal_max_step_ratio <= 0.30:
        raise ValueError(
            f"SKU {label!r}: pose_temporal_max_step_ratio must be in [0.005, 0.30]"
        )

    aliases = []
    for x in raw.get("aliases", []) or []:
        s = str(x).strip()
        if s and s not in aliases:
            aliases.append(s)
    # Keep canonical strings available to label normalization even when the user
    # forgets to repeat them under aliases.
    for s in (label, display):
        if s and s not in aliases:
            aliases.append(s)

    cfg = {
        "prompt": prompt,
        "label": label,
        "display": display,
        "priority": priority,
        "aliases": aliases,
        "annotation_type": annotation_type,
        "has_keypoints": has_keypoints,
        "keypoint_mode": keypoint_mode,
        "keypoint_face": keypoint_face,
        "pose_enabled": bool(pose_enabled),
        "pose_keypoint_names": list(POSE_KEYPOINT_NAMES) if pose_enabled else [],
        "pose_surface_inset": pose_surface_inset,
        "pose_temporal_alpha": pose_temporal_alpha,
        "pose_temporal_max_step_ratio": pose_temporal_max_step_ratio,
    }

    if "color_bgr" in raw and raw["color_bgr"] is not None:
        color = raw["color_bgr"]
        if not isinstance(color, (list, tuple)) or len(color) != 3:
            raise ValueError(f"SKU {label!r}: color_bgr must be [B, G, R]")
        color = [int(x) for x in color]
        if any(x < 0 or x > 255 for x in color):
            raise ValueError(f"SKU {label!r}: color_bgr values must be in 0..255")
        cfg["color_bgr"] = tuple(color)

    # Preserve arbitrary user metadata for downstream audit/export without
    # allowing it to affect the core algorithms.
    if isinstance(raw.get("metadata"), dict):
        cfg["metadata"] = deepcopy(raw["metadata"])

    return cfg


def _validate_condition(cond: Dict[str, Any], where: str) -> Dict[str, Any]:
    if not isinstance(cond, dict):
        raise ValueError(f"{where} must be a mapping")
    feature = str(cond.get("feature", "")).strip()
    op = str(cond.get("op", "")).strip()
    if feature not in _ALLOWED_APPEARANCE_FEATURES:
        raise ValueError(
            f"{where}.feature={feature!r} unsupported; "
            f"supported={sorted(_ALLOWED_APPEARANCE_FEATURES)}"
        )
    if op not in _ALLOWED_RULE_OPS:
        raise ValueError(
            f"{where}.op={op!r} unsupported; supported={sorted(_ALLOWED_RULE_OPS)}"
        )
    try:
        value = float(cond["value"])
    except Exception as exc:
        raise ValueError(f"{where}.value must be numeric") from exc
    return {"feature": feature, "op": op, "value": value}


def _normalize_appearance(raw: Any, labels: Iterable[str]) -> Dict[str, Any]:
    labels = set(labels)
    if raw is None:
        return {"enabled": False, "rules": [], "max_frames_per_track": 15}
    if not isinstance(raw, dict):
        raise ValueError("appearance_sanity must be a mapping")

    out: Dict[str, Any] = {
        "enabled": _as_bool(raw.get("enabled"), default=True),
        "max_frames_per_track": max(1, int(raw.get("max_frames_per_track", 15))),
        "source": str(raw.get("source", "catalog_appearance_sanity")),
        "metadata_prefix": str(raw.get("metadata_prefix", "appearance_sanity")),
        "rules": [],
    }

    for i, rule in enumerate(raw.get("rules", []) or []):
        where = f"appearance_sanity.rules[{i}]"
        if not isinstance(rule, dict):
            raise ValueError(f"{where} must be a mapping")
        target = str(rule.get("target", "")).strip()
        if target not in labels:
            raise ValueError(f"{where}.target={target!r} is not a declared class label")
        norm = {
            "target": target,
            "reason": str(rule.get("reason", target)).strip() or target,
            "require_candidate": _as_bool(rule.get("require_candidate"), default=True),
            "correction_from": [str(x) for x in (rule.get("correction_from") or [])],
            "require_candidates": [str(x) for x in (rule.get("require_candidates") or [])],
            "exclude_candidates": [str(x) for x in (rule.get("exclude_candidates") or [])],
            "all": [
                _validate_condition(c, f"{where}.all[{j}]")
                for j, c in enumerate(rule.get("all", []) or [])
            ],
            "any": [
                _validate_condition(c, f"{where}.any[{j}]")
                for j, c in enumerate(rule.get("any", []) or [])
            ],
        }
        unknown_refs = (
            set(norm["correction_from"])
            | set(norm["require_candidates"])
            | set(norm["exclude_candidates"])
        ) - labels
        if unknown_refs:
            raise ValueError(
                f"{where} references undeclared candidate labels: {sorted(unknown_refs)}"
            )
        if not norm["all"] and not norm["any"]:
            raise ValueError(f"{where} must contain at least one all/any feature condition")
        out["rules"].append(norm)
    return out




def _normalize_scene_calibration(raw: Any, labels: Iterable[str]) -> Dict[str, Any]:
    labels = set(labels)
    if raw is None:
        return {
            "enabled": False,
            "backend": "none",
            "inventory": {},
            "max_frames_per_track": 15,
            "unknown_track_penalty": 4.0,
            "suppress_unassigned": True,
        }
    if not isinstance(raw, dict):
        raise ValueError("scene_calibration must be a mapping")

    enabled = _as_bool(raw.get("enabled"), default=True)
    backend = str(raw.get("backend", "builtin_v6_prototypes")).strip()
    if backend not in {"builtin_v6_prototypes"}:
        raise ValueError(
            "scene_calibration.backend currently supports only "
            "'builtin_v6_prototypes'"
        )

    inv_raw = raw.get("inventory") or {}
    if not isinstance(inv_raw, dict):
        raise ValueError("scene_calibration.inventory must be a mapping")
    inventory = {}
    for key, value in inv_raw.items():
        label = str(key).strip()
        if label not in labels:
            raise ValueError(
                f"scene_calibration.inventory references undeclared label: {label!r}"
            )
        count = int(value)
        if count < 0:
            raise ValueError(
                f"scene_calibration.inventory[{label!r}] must be >= 0"
            )
        if count > 0:
            inventory[label] = count

    if enabled and not inventory:
        raise ValueError(
            "scene_calibration.enabled=true requires a non-empty inventory"
        )

    return {
        "enabled": enabled,
        "backend": backend,
        "inventory": inventory,
        "max_frames_per_track": max(1, int(raw.get("max_frames_per_track", 15))),
        "unknown_track_penalty": float(raw.get("unknown_track_penalty", 4.0)),
        "suppress_unassigned": _as_bool(
            raw.get("suppress_unassigned"), default=True
        ),
    }


def load_sku_config(path: str) -> Dict[str, Any]:
    """Load and validate one YAML SKU profile.

    Returns a runtime dictionary with normalized ``classes``, generic semantic
    options, source path, and SHA-256 so every experiment can be reproduced.
    """
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"SKU config not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"SKU config root must be a mapping: {path}")

    profile_name = str(data.get("profile", data.get("name", Path(path).stem))).strip()
    if not profile_name:
        profile_name = Path(path).stem

    raw_classes = data.get("classes")
    if not isinstance(raw_classes, list) or not raw_classes:
        raise ValueError("SKU config requires a non-empty classes: list")
    classes = [_normalize_class(x, i) for i, x in enumerate(raw_classes)]
    labels = [x["label"] for x in classes]
    if len(set(labels)) != len(labels):
        dup = sorted({x for x in labels if labels.count(x) > 1})
        raise ValueError(f"Duplicate SKU labels are not allowed: {dup}")

    pipeline_raw = data.get("pipeline") or {}
    if not isinstance(pipeline_raw, dict):
        raise ValueError("pipeline must be a mapping")
    pipeline = {
        # These flags only control whether existing generic stages are invoked;
        # they do not alter the implementation of those stages.
        "skip_crop_recheck": _as_bool(pipeline_raw.get("skip_crop_recheck"), default=False),
        "static_fragment_merge": _as_bool(pipeline_raw.get("static_fragment_merge"), default=False),
        "duplicate_handoff_merge": _as_bool(pipeline_raw.get("duplicate_handoff_merge"), default=True),
    }

    # v1.8 single-SKU acquisition profiles may override the SAM3 text prompt
    # and add recovery stages.  Older loaders silently discarded these keys,
    # which made a seemingly-correct YAML change have no effect at runtime.
    # Preserve and lightly validate them here.
    if "sam_text" in pipeline_raw:
        sam_text = str(pipeline_raw.get("sam_text", "")).strip()
        if not sam_text:
            raise ValueError("pipeline.sam_text must be a non-empty string")
        pipeline["sam_text"] = sam_text

    if "sam_threshold" in pipeline_raw:
        sam_threshold = float(pipeline_raw.get("sam_threshold"))
        if not (0.0 < sam_threshold <= 1.0):
            raise ValueError("pipeline.sam_threshold must be in (0, 1]")
        pipeline["sam_threshold"] = sam_threshold

    for recovery_key in (
        "single_target_color_recovery",
        "single_target_sam_recovery",
    ):
        if recovery_key not in pipeline_raw:
            continue
        recovery_cfg = pipeline_raw.get(recovery_key)
        if recovery_cfg is None:
            continue
        if not isinstance(recovery_cfg, dict):
            raise ValueError(f"pipeline.{recovery_key} must be a mapping")
        normalized_recovery = deepcopy(recovery_cfg)
        normalized_recovery["enabled"] = _as_bool(
            recovery_cfg.get("enabled"), default=False
        )
        pipeline[recovery_key] = normalized_recovery

    # Locate-driven single-SKU mode: LocateAnything owns target discovery;
    # SAM3 only receives geometry and produces masks.  Nested values are kept
    # verbatim (apart from the required boolean) so the runtime can evolve
    # without the loader silently dropping new tuning parameters.
    for cfg_key in ("locate_tiling", "locate_driven_sam"):
        if cfg_key not in pipeline_raw:
            continue
        cfg_value = pipeline_raw.get(cfg_key)
        if cfg_value is None:
            continue
        if not isinstance(cfg_value, dict):
            raise ValueError(f"pipeline.{cfg_key} must be a mapping")
        normalized = deepcopy(cfg_value)
        normalized["enabled"] = _as_bool(cfg_value.get("enabled"), default=False)
        pipeline[cfg_key] = normalized

    if "save_locate_debug" in pipeline_raw:
        pipeline["save_locate_debug"] = _as_bool(
            pipeline_raw.get("save_locate_debug"), default=False
        )

    appearance = _normalize_appearance(data.get("appearance_sanity"), labels)
    scene_calibration = _normalize_scene_calibration(
        data.get("scene_calibration"), labels
    )

    result = {
        "name": profile_name,
        "description": str(data.get("description", "")).strip(),
        "classes": classes,
        "pipeline": pipeline,
        "appearance_sanity": appearance,
        "scene_calibration": scene_calibration,
        "source_path": path,
        "source_sha256": _sha256_file(path),
        "schema_version": int(data.get("schema_version", 1)),
    }
    return result


def class_pose_enabled(cfg: Dict[str, Any]) -> bool:
    """Return whether a class exports four surface-pose anchors.

    v1.4 defaults to enabled when no pose/keypoint control is present.  This
    keeps a new SKU useful without requiring boilerplate and still lets a
    catalog explicitly opt out with ``pose_enabled: false``.
    """
    if "pose_enabled" in cfg:
        return bool(cfg.get("pose_enabled"))
    if "has_keypoints" in cfg or "keypoint_mode" in cfg:
        return bool(
            cfg.get("has_keypoints", cfg.get("keypoint_mode") != "none")
            and cfg.get("keypoint_mode", "corners") == "corners"
        )
    return True


def build_catalog_from_sku_config(profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [deepcopy(x) for x in profile["classes"]]


def bundled_v6_config_path() -> str:
    return str(
        Path(__file__).resolve().parents[1] / "configs" / "sku" / "v6.yaml"
    )
