from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import cv2
import numpy as np


CONFIG_VERSION = "transition_hole_repair_v1"

DEFAULT_CONFIG: dict[str, Any] = {
    "enabled": True,
    "connectivity": 8,
    "min_area_px": 1,
    "max_area_px": 20,
    "max_bbox_long_side_px": 10,
    "reject_if_touch_roi_border": True,
    "ring1_radius_px": 1,
    "ring2_radius_px": 2,
    "ring1_weight": 2.0,
    "ring2_weight": 1.0,
    "elongation_max": 4.0,
    "elongation_long_side_guard_px": 8,
    "ignore_ratio_max": 0.20,
    "repair_warn_ratio": 0.005,
    "repair_review_ratio": 0.01,
    "rule_t1": {
        "transition_ratio_min": 0.45,
        "structure_ratio_max": 0.10,
        "valid_nonstructure_ratio_min": 0.90,
    },
    "rule_t2": {
        "max_area_px": 16,
        "structure_ratio_max": 0.08,
        "fog_ratio_min": 0.15,
        "background_ratio_min": 0.15,
        "valid_nonstructure_ratio_min": 0.90,
        "distance_to_transition_max_px": 2,
    },
    "strict": {
        "max_area_px": 16,
        "transition_ratio_min": 0.50,
        "structure_ratio_max": 0.08,
        "fog_ratio_min": 0.20,
        "background_ratio_min": 0.20,
        "distance_to_transition_max_px": 2,
        "elongation_max": 4.0,
    },
    "relaxed": {
        "max_area_px": 24,
        "transition_ratio_min": 0.35,
        "structure_ratio_max": 0.12,
        "fog_ratio_min": 0.10,
        "background_ratio_min": 0.10,
        "distance_to_transition_max_px": 3,
        "elongation_max": 5.0,
    },
}


@dataclass(frozen=True)
class RepairComponent:
    component_id: int
    area: int
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    elongation: float
    p_transition: float
    p_fog: float
    p_background: float
    p_structure: float
    p_ignore: float
    distance_to_transition: float
    matched_rule: str
    confidence: float
    skip_reason: str
    mode: str
    applied: bool = False


def _merged_config(config: dict[str, Any] | None) -> dict[str, Any]:
    merged = DEFAULT_CONFIG.copy()
    for key, value in (config or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            nested = dict(merged[key])
            nested.update(value)
            merged[key] = nested
        else:
            merged[key] = value
    return merged


def _bool_mask(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.zeros(shape, dtype=bool)
    array = np.asarray(mask)
    if array.shape[:2] != shape:
        array = cv2.resize(array.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return array > 0


def _disk_kernel(radius: int) -> np.ndarray:
    size = max(1, int(radius) * 2 + 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    return cv2.dilate(mask.astype(np.uint8), _disk_kernel(radius), iterations=1) > 0


def _mode_params(config: dict[str, Any], mode: str) -> dict[str, float]:
    selected = str(mode or "strict").lower()
    if selected not in {"strict", "relaxed"}:
        selected = "strict"
    mode_cfg = config.get(selected, {})
    t1 = config.get("rule_t1", {})
    t2 = config.get("rule_t2", {})
    return {
        "max_area_px": float(mode_cfg.get("max_area_px", config.get("max_area_px", 20))),
        "transition_ratio_min": float(mode_cfg.get("transition_ratio_min", t1.get("transition_ratio_min", 0.45))),
        "structure_ratio_max": float(mode_cfg.get("structure_ratio_max", t1.get("structure_ratio_max", 0.10))),
        "fog_ratio_min": float(mode_cfg.get("fog_ratio_min", t2.get("fog_ratio_min", 0.15))),
        "background_ratio_min": float(mode_cfg.get("background_ratio_min", t2.get("background_ratio_min", 0.15))),
        "distance_to_transition_max_px": float(mode_cfg.get("distance_to_transition_max_px", t2.get("distance_to_transition_max_px", 2))),
        "elongation_max": float(mode_cfg.get("elongation_max", config.get("elongation_max", 4.0))),
    }


def _confidence_t1(p_transition: float, p_structure: float, p_valid: float) -> float:
    return float(0.55 * p_transition + 0.25 * (1.0 - p_structure) + 0.20 * p_valid)


def _confidence_t2(p_fog: float, p_bg: float, p_structure: float, distance: float, max_distance: float) -> float:
    distance_term = max(0.0, 1.0 - distance / max(max_distance, 1e-6))
    return float(0.30 * p_fog + 0.30 * p_bg + 0.20 * (1.0 - p_structure) + 0.20 * distance_term)


def detect_transition_holes(
    unpainted_mask: np.ndarray,
    bg_mask: np.ndarray,
    fog_mask: np.ndarray,
    transition_mask: np.ndarray,
    ignore_mask: np.ndarray,
    valid_roi_mask: np.ndarray | None = None,
    confirmed_structure_mask: np.ndarray | None = None,
    config: dict[str, Any] | None = None,
    mode: str = "strict",
) -> dict[str, Any]:
    cfg = _merged_config(config)
    selected_mode = str(mode or "strict").lower()
    if selected_mode not in {"strict", "relaxed"}:
        selected_mode = "strict"
    shape = np.asarray(unpainted_mask).shape[:2]
    valid_roi = np.ones(shape, dtype=bool) if valid_roi_mask is None else _bool_mask(valid_roi_mask, shape)
    bg = _bool_mask(bg_mask, shape)
    fog = _bool_mask(fog_mask, shape)
    transition = _bool_mask(transition_mask, shape)
    ignore = _bool_mask(ignore_mask, shape)
    unpainted = _bool_mask(unpainted_mask, shape)
    confirmed_structure = _bool_mask(confirmed_structure_mask, shape)
    candidate = unpainted & valid_roi & ~bg & ~fog & ~transition & ~ignore

    if not bool(cfg.get("enabled", True)):
        return {
            "repair_mask": np.zeros(shape, np.uint8),
            "components": [],
            "num_components": 0,
            "num_pixels": 0,
            "diagnostics": {"enabled": False, "mode": selected_mode, "config_version": CONFIG_VERSION},
        }

    connectivity = int(cfg.get("connectivity", 8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), connectivity)
    repair = np.zeros(shape, np.uint8)
    components: list[RepairComponent] = []
    accepted_t1 = accepted_t2 = skipped = 0
    min_area = int(cfg.get("min_area_px", 1))
    max_bbox_long = int(cfg.get("max_bbox_long_side_px", 10))
    reject_border = bool(cfg.get("reject_if_touch_roi_border", True))
    ring1_radius = int(cfg.get("ring1_radius_px", 1))
    ring2_radius = max(ring1_radius + 1, int(cfg.get("ring2_radius_px", 2)))
    ring1_weight = float(cfg.get("ring1_weight", 2.0))
    ring2_weight = float(cfg.get("ring2_weight", 1.0))
    ignore_ratio_max = float(cfg.get("ignore_ratio_max", 0.20))
    long_side_guard = int(cfg.get("elongation_long_side_guard_px", 8))
    params = _mode_params(cfg, selected_mode)

    if np.any(transition):
        distance_to_transition = cv2.distanceTransform((~transition).astype(np.uint8), cv2.DIST_L2, 5)
    else:
        distance_to_transition = np.full(shape, np.inf, np.float32)
    structure_support = ((confirmed_structure | candidate) & ~ignore) if np.any(confirmed_structure) else candidate.copy()

    h, w = shape
    for component_id in range(1, count):
        x, y, width, height, area = [int(v) for v in stats[component_id]]
        component = labels == component_id
        long_side = max(width, height)
        short_side = max(1, min(width, height))
        elongation = float(long_side / short_side)
        skip_reason = ""
        matched_rule = ""
        confidence = 0.0
        d_transition = float(np.min(distance_to_transition[component])) if np.any(component) else float("inf")

        if area < min_area:
            skip_reason = "too_small"
        elif area > int(params["max_area_px"]):
            skip_reason = "too_large"
        elif long_side > max_bbox_long:
            skip_reason = "bbox_too_large"
        elif reject_border and (x <= 0 or y <= 0 or x + width >= w or y + height >= h):
            skip_reason = "touch_roi_border"
        elif elongation > params["elongation_max"] and long_side >= long_side_guard:
            skip_reason = "elongated"

        ring1 = ring2 = None
        p_transition = p_fog = p_bg = p_structure = p_ignore = 0.0
        if not skip_reason:
            dilated1 = _dilate(component, ring1_radius)
            dilated2 = _dilate(component, ring2_radius)
            ring1 = dilated1 & ~component & valid_roi
            ring2 = dilated2 & ~dilated1 & valid_roi
            weighted_total = ring1_weight * float(np.count_nonzero(ring1)) + ring2_weight * float(np.count_nonzero(ring2))
            if weighted_total <= 0:
                skip_reason = "empty_context"
            else:
                support = structure_support & ~component

                def ratio(mask: np.ndarray) -> float:
                    count1 = np.count_nonzero(ring1 & mask)
                    count2 = np.count_nonzero(ring2 & mask)
                    return float((ring1_weight * count1 + ring2_weight * count2) / weighted_total)

                p_transition = ratio(transition)
                p_fog = ratio(fog)
                p_bg = ratio(bg)
                p_structure = ratio(support)
                p_ignore = ratio(ignore)
                p_valid_nonstructure = p_transition + p_fog + p_bg
                if p_ignore > ignore_ratio_max:
                    skip_reason = "high_ignore_context"
                else:
                    cond_t1 = (
                        p_transition >= params["transition_ratio_min"]
                        and p_structure <= params["structure_ratio_max"]
                        and p_valid_nonstructure >= float(cfg["rule_t1"].get("valid_nonstructure_ratio_min", 0.90))
                    )
                    t2_cfg = cfg.get("rule_t2", {})
                    cond_t2 = (
                        area <= int(t2_cfg.get("max_area_px", min(params["max_area_px"], 16)))
                        and p_structure <= float(t2_cfg.get("structure_ratio_max", params["structure_ratio_max"]))
                        and p_fog >= params["fog_ratio_min"]
                        and p_bg >= params["background_ratio_min"]
                        and p_valid_nonstructure >= float(t2_cfg.get("valid_nonstructure_ratio_min", 0.90))
                        and d_transition <= params["distance_to_transition_max_px"]
                    )
                    if cond_t1:
                        matched_rule = "T1"
                        confidence = _confidence_t1(p_transition, p_structure, p_valid_nonstructure)
                    elif cond_t2:
                        matched_rule = "T2"
                        confidence = _confidence_t2(
                            p_fog, p_bg, p_structure, d_transition, params["distance_to_transition_max_px"]
                        )
                    else:
                        skip_reason = "rule_miss"

        applied = bool(matched_rule)
        if applied:
            repair[component] = 255
            if matched_rule == "T1":
                accepted_t1 += 1
            else:
                accepted_t2 += 1
        else:
            skipped += 1
        components.append(
            RepairComponent(
                component_id=component_id,
                area=area,
                bbox_x=x,
                bbox_y=y,
                bbox_w=width,
                bbox_h=height,
                elongation=elongation,
                p_transition=p_transition,
                p_fog=p_fog,
                p_background=p_bg,
                p_structure=p_structure,
                p_ignore=p_ignore,
                distance_to_transition=d_transition,
                matched_rule=matched_rule,
                confidence=confidence,
                skip_reason=skip_reason,
                mode=selected_mode,
                applied=False,
            )
        )

    num_pixels = int(np.count_nonzero(repair))
    valid_pixels = int(np.count_nonzero(valid_roi & ~ignore))
    ratio = float(num_pixels / max(valid_pixels, 1))
    warning = ""
    if ratio > float(cfg.get("repair_review_ratio", 0.01)):
        warning = "review_required"
    elif ratio > float(cfg.get("repair_warn_ratio", 0.005)):
        warning = "warning"
    return {
        "repair_mask": repair,
        "components": [asdict(component) for component in components],
        "num_components": int(accepted_t1 + accepted_t2),
        "num_pixels": num_pixels,
        "diagnostics": {
            "enabled": True,
            "mode": selected_mode,
            "config_version": CONFIG_VERSION,
            "candidate_components": int(count - 1),
            "accepted_t1": int(accepted_t1),
            "accepted_t2": int(accepted_t2),
            "skipped": int(skipped),
            "valid_pixels": valid_pixels,
            "repair_ratio": ratio,
            "warning": warning,
        },
    }


def apply_transition_hole_repair(transition_mask: np.ndarray, repair_mask: np.ndarray) -> np.ndarray:
    output = np.asarray(transition_mask).copy()
    repair = _bool_mask(repair_mask, output.shape[:2])
    output[repair] = 255
    return output.astype(np.uint8, copy=False)
