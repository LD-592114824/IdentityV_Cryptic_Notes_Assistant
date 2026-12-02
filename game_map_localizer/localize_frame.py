from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
import cv2
import json
import math
from multiprocessing import shared_memory
import numpy as np
import os
import time
import traceback
import threading
from pathlib import Path
from typing import Callable

if __package__:
    from .src.color_segmenter import SegmentationResult
else:
    from src.color_segmenter import SegmentationResult
if __package__:
    from .src.color_segmenter import (
        build_edge_only_icon_ignore_mask,
        fast_player_marker_ignore_mask,
        fast_teammate_player_marker_ignore_mask,
        fast_monster_chest_ignore_mask,
        fast_yellow_door_ignore_mask,
        filter_sparse_room_corridor,
        known_background_from_dark_rim,
        segment_map,
        semantic_component_counts,
    )
else:
    from src.color_segmenter import (
        build_edge_only_icon_ignore_mask,
        fast_player_marker_ignore_mask,
        fast_teammate_player_marker_ignore_mask,
        fast_monster_chest_ignore_mask,
        fast_yellow_door_ignore_mask,
        filter_sparse_room_corridor,
        known_background_from_dark_rim,
        segment_map,
        semantic_component_counts,
    )
if __package__:
    from .src.coordinate_mapper import map_roi_point_to_template
else:
    from src.coordinate_mapper import map_roi_point_to_template
if __package__:
    from .src.icon_detector import detect_player_icon, preload_opencv_dnn
else:
    from src.icon_detector import detect_player_icon, preload_opencv_dnn
if __package__:
    from .src.ignore_regions import build_static_ignore_mask
else:
    from src.ignore_regions import build_static_ignore_mask
if __package__:
    from .src.masked_matcher import LocalizationResult, _scale_mask, match_single_frame, match_single_frame_affine
else:
    from src.masked_matcher import LocalizationResult, _scale_mask, match_single_frame, match_single_frame_affine
if __package__:
    from .src.per_layout_scales import fixed_scale_for_map
else:
    from src.per_layout_scales import fixed_scale_for_map
if __package__:
    from .src.roi_extractor import component_content_bbox, extract_map_roi
else:
    from src.roi_extractor import component_content_bbox, extract_map_roi
if __package__:
    from .src.temporal_alignment import frame_time, reference_translation, score_rejection_reason, temporal_candidate, simple_rejection_reason
else:
    from src.temporal_alignment import frame_time, reference_translation, score_rejection_reason, temporal_candidate, simple_rejection_reason


_TEMPORAL_ALIGNMENT_STATE: dict[str, dict[str, object]] = {}


def _temporal_state_for_key(map_id, continuity_key):
    state = _TEMPORAL_ALIGNMENT_STATE.get(str(map_id))
    if state is None or state.get("continuity_key") != continuity_key:
        _TEMPORAL_ALIGNMENT_STATE.clear()
        return None
    return state


def _temporal_structure_canvas(
    edge_mask: np.ndarray,
    *,
    bbox: tuple[int, int, int, int],
    canvas_shape: tuple[int, int],
) -> np.ndarray:
    """Place a cropped structure mask back into fixed ROI coordinates."""
    canvas = np.zeros(canvas_shape, dtype=np.uint8)
    x, y, width, height = (int(value) for value in bbox)
    if width <= 0 or height <= 0:
        return canvas
    height = min(height, edge_mask.shape[0], canvas.shape[0] - max(0, y))
    width = min(width, edge_mask.shape[1], canvas.shape[1] - max(0, x))
    if height <= 0 or width <= 0:
        return canvas
    x0 = max(0, x)
    y0 = max(0, y)
    sx = x0 - x
    sy = y0 - y
    canvas[y0 : y0 + height, x0 : x0 + width] = edge_mask[sy : sy + height, sx : sx + width]
    return canvas


def _estimate_temporal_translation(
    previous_edge: np.ndarray,
    current_edge: np.ndarray,
    *,
    max_shift_px: float,
) -> tuple[float, float, float] | None:
    """Estimate current-minus-previous structure movement with phase correlation."""
    if previous_edge.shape != current_edge.shape or previous_edge.size == 0:
        return None
    previous = (previous_edge > 0).astype(np.float32)
    current = (current_edge > 0).astype(np.float32)
    if cv2.countNonZero(previous.astype(np.uint8)) < 40 or cv2.countNonZero(current.astype(np.uint8)) < 40:
        return None
    height, width = previous.shape[:2]
    factor = max(0.20, min(1.0, 512.0 / max(height, width)))
    small_size = (max(32, int(round(width * factor))), max(32, int(round(height * factor))))
    previous_small = cv2.resize(previous, small_size, interpolation=cv2.INTER_AREA)
    current_small = cv2.resize(current, small_size, interpolation=cv2.INTER_AREA)
    try:
        shift, response = cv2.phaseCorrelate(previous_small, current_small)
    except cv2.error:
        return None
    dx = float(shift[0]) / factor
    dy = float(shift[1]) / factor
    limit = max(1.0, float(max_shift_px))
    if not np.isfinite([dx, dy, response]).all() or abs(dx) > limit or abs(dy) > limit:
        return None
    return dx, dy, float(response)


def _temporal_alignment_candidate(
    *, state, current_edge, map_id, fixed_scale, cfg,
    observation_origin=(0, 0), template_offset=(0, 0), source_roi_size=None,
):
    return temporal_candidate(
        state=state, current_edge=current_edge, map_id=map_id,
        fixed_scale=fixed_scale, cfg=cfg, observation_origin=observation_origin,
        template_offset=template_offset,
        estimate=(_estimate_temporal_translation_fast if cfg.get('temporal_alignment_fast_prediction', False)
                  else _estimate_temporal_translation), source_roi_size=source_roi_size,
    )


def _estimate_temporal_translation_fast(previous_edge, current_edge, *, max_shift_px):
    """Predict translation on uint8 edges reduced to 256px before float conversion.

    This only proposes a local search window; normal CV scores and border checks
    still decide whether the resulting alignment is trustworthy.
    """
    if previous_edge.shape != current_edge.shape or not previous_edge.size:
        return None
    if cv2.countNonZero(previous_edge) < 40 or cv2.countNonZero(current_edge) < 40:
        return None
    height, width = current_edge.shape[:2]
    factor = min(1.0, 256.0 / max(height, width))
    size = (max(32, round(width * factor)), max(32, round(height * factor)))
    previous = cv2.resize(previous_edge, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    current = cv2.resize(current_edge, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    try:
        shift, response = cv2.phaseCorrelate(previous, current)
    except cv2.error:
        return None
    dx, dy = float(shift[0]) * width / size[0], float(shift[1]) * height / size[1]
    limit = max(1.0, float(max_shift_px))
    if not np.isfinite([dx, dy, response]).all() or abs(dx) > limit or abs(dy) > limit:
        return None
    return dx, dy, float(response)


if __package__:
    from .src.template_preprocessor import load_processed_template
else:
    from src.template_preprocessor import load_processed_template
if __package__:
    from .src.template_preprocessor import ProcessedTemplate
else:
    from src.template_preprocessor import ProcessedTemplate
if __package__:
    from .src.utils import ensure_dir, imread_unicode, load_yaml, project_root, resolve_path, save_json, timestamp
else:
    from src.utils import ensure_dir, imread_unicode, load_yaml, project_root, resolve_path, save_json, timestamp
if __package__:
    from .src.visualization import save_debug_images
else:
    from src.visualization import save_debug_images


_PROCESSED_TEMPLATE_CACHE: dict[tuple[str, str], ProcessedTemplate] = {}
_PROCESSED_TEMPLATE_CACHE_LOCK = threading.Lock()
_OPENCV_THREAD_COUNT: int | None = None


def _resolve_opencv_thread_count(cfg: dict, logical_cpus: int | None = None) -> int:
    cpu_count = max(1, int(logical_cpus if logical_cpus is not None else (os.cpu_count() or 1)))
    raw = cfg.get("opencv_threads", "auto")
    if str(raw).strip().lower() == "auto":
        try:
            maximum = int(cfg.get("opencv_threads_max", 4))
        except (TypeError, ValueError):
            maximum = 4
        requested = min(max(1, maximum), max(1, cpu_count // 2))
    else:
        try:
            requested = int(raw)
        except (TypeError, ValueError):
            requested = min(4, max(1, cpu_count // 2))
    return max(1, min(64, requested))


def _configure_opencv_threads(cfg: dict) -> int:
    """Set one process-wide OpenCV budget for parallel channel matching."""
    global _OPENCV_THREAD_COUNT
    requested = _resolve_opencv_thread_count(cfg)
    if _OPENCV_THREAD_COUNT != requested:
        cv2.setNumThreads(requested)
        _OPENCV_THREAD_COUNT = requested
    return requested


def _load_cached_processed_template(template_dir: Path, map_id: str) -> ProcessedTemplate:
    """Keep immutable processed templates resident in the persistent worker."""
    key = (str(template_dir.resolve()), str(map_id))
    with _PROCESSED_TEMPLATE_CACHE_LOCK:
        cached = _PROCESSED_TEMPLATE_CACHE.get(key)
    if cached is not None:
        return cached
    loaded = load_processed_template(template_dir, map_id)
    with _PROCESSED_TEMPLATE_CACHE_LOCK:
        return _PROCESSED_TEMPLATE_CACHE.setdefault(key, loaded)


def _lightweight_roi_pre_crop_bbox(
    roi: np.ndarray,
    cfg: dict,
    ignore_mask: np.ndarray | None,
) -> tuple[int, int, int, int]:
    prep = cfg.get("preprocess", {})
    full_bbox = (0, 0, roi.shape[1], roi.shape[0])
    if roi.size == 0:
        return full_bbox
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    canny1 = int(prep.get("lightweight_roi_pre_crop_canny1", 30))
    canny2 = int(prep.get("lightweight_roi_pre_crop_canny2", 80))
    mask = cv2.Canny(blur, canny1, canny2)
    if ignore_mask is not None and ignore_mask.shape[:2] == mask.shape[:2]:
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(ignore_mask))
    dilate_kernel = max(1, int(prep.get("lightweight_roi_pre_crop_dilate_kernel", 7))) | 1
    if dilate_kernel > 1:
        mask = cv2.dilate(
            mask,
            cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_kernel, dilate_kernel)),
            iterations=1,
        )
    open_kernel = max(1, int(prep.get("lightweight_roi_pre_crop_open_kernel", 3))) | 1
    if open_kernel > 1:
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel)),
            iterations=1,
        )
    close_kernel = max(1, int(prep.get("lightweight_roi_pre_crop_close_kernel", 7))) | 1
    if close_kernel > 1:
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (close_kernel, close_kernel)),
            iterations=1,
        )
    padding = int(prep.get("lightweight_roi_pre_crop_padding", max(80, int(prep.get("crop_padding", 48)))))
    min_area = int(prep.get("lightweight_roi_pre_crop_min_area", 20))
    keep_area_ratio = float(
        prep.get("lightweight_roi_pre_crop_keep_area_ratio", 0.02)
    )
    bbox = component_content_bbox(
        mask,
        padding=padding,
        min_area=min_area,
        keep_area_ratio=keep_area_ratio,
        max_components=int(prep.get("lightweight_roi_pre_crop_max_components", 16)),
    )
    _x, _y, width, height = bbox
    min_ratio = float(prep.get("lightweight_roi_pre_crop_min_area_ratio", 0.04))
    if (width * height) < (roi.shape[0] * roi.shape[1] * min_ratio):
        return full_bbox
    return bbox


def _crop_segmentation(segmentation: SegmentationResult, bbox: tuple[int, int, int, int]) -> SegmentationResult:
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        raise ValueError(f"观测地图 bbox 为空: bbox={bbox}")
    region = np.s_[y : y + h, x : x + w]
    if segmentation.map_mask[region].size == 0:
        raise ValueError(
            f"观测地图裁剪为空: bbox={bbox}, map_mask_shape={segmentation.map_mask.shape}"
        )
    debug = None
    if segmentation.v6_debug:
        debug = {
            key: value[region] if isinstance(value, np.ndarray) and value.ndim >= 2 else value
            for key, value in segmentation.v6_debug.items()
        }
    return SegmentationResult(
        corridor_mask=segmentation.corridor_mask[region],
        room_mask=segmentation.room_mask[region],
        map_mask=segmentation.map_mask[region],
        edge_mask=segmentation.edge_mask[region],
        stair_mask=segmentation.stair_mask[region],
        visible_mask=segmentation.visible_mask[region],
        valid_mask=segmentation.valid_mask[region] if segmentation.valid_mask is not None else None,
        unknown_mask=segmentation.unknown_mask[region] if segmentation.unknown_mask is not None else None,
        ignore_mask=segmentation.ignore_mask[region] if segmentation.ignore_mask is not None else None,
        known_background_mask=(
            segmentation.known_background_mask[region]
            if segmentation.known_background_mask is not None
            else None
        ),
        bg_full_mask=(segmentation.bg_full_mask[region] if segmentation.bg_full_mask is not None else None),
        bg_confidence_map=(segmentation.bg_confidence_map[region] if segmentation.bg_confidence_map is not None else None),
        v6_debug=debug,
    )


def _resize_segmentation(segmentation: SegmentationResult, factor: float) -> SegmentationResult:
    def resize(mask: np.ndarray | None) -> np.ndarray | None:
        if mask is None:
            return None
        height = max(1, int(round(mask.shape[0] * factor)))
        width = max(1, int(round(mask.shape[1] * factor)))
        return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

    return replace(
        segmentation,
        corridor_mask=resize(segmentation.corridor_mask),
        room_mask=resize(segmentation.room_mask),
        map_mask=resize(segmentation.map_mask),
        edge_mask=resize(segmentation.edge_mask),
        stair_mask=resize(segmentation.stair_mask),
        visible_mask=resize(segmentation.visible_mask),
        valid_mask=resize(segmentation.valid_mask),
        unknown_mask=resize(segmentation.unknown_mask),
        ignore_mask=resize(segmentation.ignore_mask),
        known_background_mask=resize(segmentation.known_background_mask),
        bg_full_mask=resize(segmentation.bg_full_mask),
        bg_confidence_map=resize(segmentation.bg_confidence_map),
        v6_debug=(
            {key: resize(value) if isinstance(value, np.ndarray) and value.ndim >= 2 else value
             for key, value in segmentation.v6_debug.items()}
            if segmentation.v6_debug else None
        ),
    )


def _structure_constraint_anchor(
    observation_bbox: tuple[int, int, int, int],
    cfg: dict,
    *,
    source_roi_size: tuple[int, int] | None = None,
    roi_pre_crop_bbox: tuple[int, int, int, int] | None = None,
) -> tuple[float, float] | None:
    needs_viewport_center = (
        cfg.get("allowed_player_template_points")
        or cfg.get("allowed_player_template_regions")
        or bool(cfg.get("template_structure_response_windows_enabled", False))
    )
    if not needs_viewport_center:
        return None
    _x, _y, width, height = observation_bbox
    return (float(width) / 2.0, float(height) / 2.0)


def _apply_sparse_structure_constraint(cfg: dict, component_counts: dict[str, int]) -> dict:
    """Keep a requested transition constraint only for sparse observations."""
    constraints_requested = bool(cfg.get("allowed_player_template_points") or cfg.get("allowed_player_template_regions"))
    maximum_value = cfg.get("allowed_player_constraint_semantic_component_max")
    if maximum_value is None:
        return {"requested": False, "applied": constraints_requested}

    maximum = max(0, int(maximum_value))
    total = int(component_counts.get("total_components", 0))
    applied = constraints_requested and total <= maximum
    if applied:
        constrained_top_k = cfg.get("allowed_player_constraint_top_k")
        if constrained_top_k is not None:
            cfg["top_k"] = max(int(cfg.get("top_k", 1)), int(constrained_top_k))
    else:
        cfg.pop("allowed_player_template_points", None)
        cfg.pop("allowed_player_template_radius", None)
        cfg.pop("allowed_player_template_radii", None)
        cfg.pop("allowed_player_template_regions", None)
    return {
        "requested": True,
        "applied": applied,
        "maximum_components": maximum,
        "total_components": total,
    }


def _apply_sparse_geometric_review_gate(cfg: dict, component_counts: dict[str, int]) -> dict[str, object]:
    """Enable geometric review only for observations with sparse structure."""
    requested = bool(cfg.get("geometric_review_enabled", False))
    sparse_only = bool(cfg.get("geometric_review_sparse_semantic_only_enabled", True))
    maximum = max(0, int(cfg.get("geometric_review_sparse_semantic_component_max", 1)))
    total = int(component_counts.get("total_components", 0))
    applied = requested and (not sparse_only or total <= maximum)
    if sparse_only and not applied:
        cfg["geometric_review_enabled"] = False
    return {
        "enabled": requested,
        "sparse_only": sparse_only,
        "maximum_components": maximum,
        "total_components": total,
        "review_applied": applied,
        "review_gate": "total_connected_color_components<=maximum" if sparse_only else "disabled",
    }


def _resize_processed_template(template: ProcessedTemplate, factor: float) -> ProcessedTemplate:
    height = max(1, int(round(template.image.shape[0] * factor)))
    width = max(1, int(round(template.image.shape[1] * factor)))

    def resize(mask: np.ndarray, interpolation: int = cv2.INTER_NEAREST) -> np.ndarray:
        return cv2.resize(mask, (width, height), interpolation=interpolation)

    return replace(
        template,
        image=resize(template.image, cv2.INTER_AREA),
        corridor_mask=resize(template.corridor_mask),
        room_mask=resize(template.room_mask),
        map_mask=resize(template.map_mask),
        edge_mask=resize(template.edge_mask),
        stair_mask=resize(template.stair_mask),
        distance_transform=resize(template.distance_transform, cv2.INTER_LINEAR),
        crop_offset=(int(round(template.crop_offset[0] * factor)), int(round(template.crop_offset[1] * factor))),
    )


def _adaptive_scale_refine_config(cfg: dict, coarse_scale: float | None) -> dict | None:
    """Build the fine scale-search pass around a successful coarse result."""
    if not bool(cfg.get("adaptive_scale_refine_enabled", False)) or cfg.get("fixed_scale") is not None:
        return None
    if coarse_scale is None or not (float(coarse_scale) > 0):
        return None
    relative_radius = max(0.0, float(cfg.get("adaptive_scale_refine_relative_radius", 0.025)))
    fine_step = max(1e-4, float(cfg.get("adaptive_scale_refine_step", 0.004)))
    coarse_min = float(cfg.get("scale_min", coarse_scale))
    coarse_max = float(cfg.get("scale_max", coarse_scale))
    fine_min = max(coarse_min, float(coarse_scale) * (1.0 - relative_radius))
    fine_max = min(coarse_max, float(coarse_scale) * (1.0 + relative_radius))
    if fine_max < fine_min:
        return None
    refined = dict(cfg)
    refined["scale_min"] = fine_min
    refined["scale_max"] = fine_max
    refined["scale_step"] = fine_step
    refined["adaptive_scale_refine_enabled"] = False
    return refined


def _debug_images_enabled(cfg: dict) -> bool:
    """Normal user runs write only result.json; image diagnostics are opt-in."""
    return bool(cfg.get("save_debug_images", False)) or bool(cfg.get("save_full_debug_images", False))


def _known_background_evidence_requested(cfg: dict) -> bool:
    """Known-BG masks are optional because CV matching uses structure masks."""
    return (
        bool(cfg.get("known_background_evidence_enabled", False))
        or bool(cfg.get("semantic_bg_candidate_filter_enabled", False))
        or _debug_images_enabled(cfg)
    )


def _clear_known_background_evidence(
    segmentation: SegmentationResult,
    ignore_mask: np.ndarray | None,
) -> SegmentationResult:
    zeros = np.zeros_like(segmentation.map_mask)
    if ignore_mask is not None and ignore_mask.shape[:2] == segmentation.map_mask.shape[:2]:
        effective_ignore = ignore_mask
    elif segmentation.ignore_mask is not None and segmentation.ignore_mask.shape[:2] == segmentation.map_mask.shape[:2]:
        effective_ignore = segmentation.ignore_mask
    else:
        effective_ignore = zeros
    valid = segmentation.map_mask.copy()
    unknown = cv2.bitwise_not(cv2.bitwise_or(valid, effective_ignore))
    return replace(
        segmentation,
        known_background_mask=zeros,
        valid_mask=valid,
        unknown_mask=unknown,
        bg_full_mask=None,
        bg_confidence_map=None,
    )


def _synchronize_corridor_cleanup(
    segmentation: SegmentationResult,
    filtered_corridor: np.ndarray,
) -> tuple[SegmentationResult, dict[str, int]]:
    """Remove rejected corridor evidence after the observation crop is frozen.

    Keep independently observed rooms and edges. Rejected mixed-color pixels
    are unknown, not reliable negative background for geometric review.
    """
    rejected = cv2.bitwise_and(
        segmentation.corridor_mask, cv2.bitwise_not(filtered_corridor)
    )
    rejected = cv2.bitwise_and(rejected, cv2.bitwise_not(segmentation.room_mask))
    keep = cv2.bitwise_not(rejected)
    cleaned_map = cv2.bitwise_and(segmentation.map_mask, keep)
    stats = {
        "map_removed_pixels": cv2.countNonZero(segmentation.map_mask) - cv2.countNonZero(cleaned_map),
        "cleanup_unknown_pixels": cv2.countNonZero(rejected),
    }
    changes = {"corridor_mask": filtered_corridor, "map_mask": cleaned_map}
    for name in ("valid_mask", "known_background_mask", "bg_full_mask"):
        mask = getattr(segmentation, name)
        if mask is not None:
            changes[name] = cv2.bitwise_and(mask, keep)
    if segmentation.unknown_mask is not None:
        unknown = cv2.bitwise_or(segmentation.unknown_mask, rejected)
        if segmentation.ignore_mask is not None:
            unknown = cv2.bitwise_and(unknown, cv2.bitwise_not(segmentation.ignore_mask))
        changes["unknown_mask"] = unknown
    if segmentation.bg_confidence_map is not None:
        confidence = segmentation.bg_confidence_map.copy()
        confidence[rejected > 0] = 0
        changes["bg_confidence_map"] = confidence
    return replace(segmentation, **changes), stats


def _early_structure_overlay_enabled(cfg: dict) -> bool:
    """Allow cached fixed-scale structure previews before player detection."""
    return (
        bool(cfg.get("early_structure_overlay_enabled", False))
        and cfg.get("fixed_scale") is not None
        and (
            not (cfg.get("allowed_player_template_points") or cfg.get("allowed_player_template_regions"))
            or bool(cfg.get("early_structure_overlay_ignore_player_priors", False))
        )
    )


def _best_score(result: LocalizationResult) -> float:
    if not result.top_k_candidates:
        return 0.0
    return float(result.top_k_candidates[0].score)


def _filter_candidates_by_known_background(
    result: LocalizationResult,
    template: ProcessedTemplate,
    observation: SegmentationResult,
    *,
    conflict_threshold: int = 0,
    candidate_border_padding: int = 0,
    output_count: int = 8,
    conflict_ratio_threshold: float = 0.12,
    min_conflict_pixels: int = 48,
    largest_component_ratio_threshold: float = 0.08,
    largest_component_min_pixels: int = 24,
) -> tuple[LocalizationResult, dict[str, object]]:
    """Hard-remove candidates whose template structure falls on known BG."""
    # Candidate hard rejection uses the final corrected known-background
    # evidence. Raw model diagnostics are kept only for the viewer.
    known = (
        observation.v6_debug.get("BG_hard")
        if observation.v6_debug and isinstance(observation.v6_debug.get("BG_hard"), np.ndarray)
        else observation.known_background_mask
    )
    if known is None or cv2.countNonZero(known) == 0:
        return result, {"applied": True, "removed": 0, "conflicts": [], "candidates": []}
    kept: list = []
    conflicts: list[dict[str, object]] = []
    template_mask = template.map_mask
    audit: list[dict[str, object]] = []
    source_candidates = result.debug_candidates or result.top_k_candidates
    for candidate in source_candidates:
        scale = float(candidate.scale)
        # Matcher response coordinates index the original template canvas;
        # only the observation patch is resized by scale.
        scaled_observation = _scale_mask(known, scale)
        # The observation is scaled before response matching. Compare the
        # scaled observation BG against the template slice at candidate's
        # template-canvas location (including the matcher padding).
        x = int(candidate.top_left[0]) + int(candidate_border_padding)
        y = int(candidate.top_left[1]) + int(candidate_border_padding)
        tx0, ty0 = max(0, x), max(0, y)
        ox0, oy0 = max(0, -x), max(0, -y)
        width = min(scaled_observation.shape[1] - ox0, template_mask.shape[1] - tx0)
        height = min(scaled_observation.shape[0] - oy0, template_mask.shape[0] - ty0)
        conflict = 0
        structure_pixels = 0
        largest_component = 0
        if width > 0 and height > 0:
            structure = template_mask[ty0:ty0 + height, tx0:tx0 + width] > 0
            bg = scaled_observation[oy0:oy0 + height, ox0:ox0 + width] > 0
            conflict_mask = structure & bg
            structure_pixels = int(np.count_nonzero(structure))
            conflict = int(np.count_nonzero(conflict_mask))
            if conflict:
                _count, _labels, stats, _ = cv2.connectedComponentsWithStats(conflict_mask.astype(np.uint8), 8)
                largest_component = int(max(stats[1:, cv2.CC_STAT_AREA], default=0))
        ratio = float(conflict / max(1, structure_pixels))
        largest_ratio = float(largest_component / max(1, structure_pixels))
        rejected = ((conflict >= int(min_conflict_pixels) and ratio >= float(conflict_ratio_threshold))
                    or (largest_component >= int(largest_component_min_pixels)
                        and largest_ratio >= float(largest_component_ratio_threshold)))
        audit_item = {"top_left": list(candidate.top_left), "scale": float(candidate.scale),
                      "template_structure_pixels": structure_pixels, "conflict_pixels": conflict,
                      "conflict_ratio": ratio, "largest_conflict_component": largest_component,
                      "largest_component_ratio": largest_ratio, "rejected": rejected,
                      "reject_reason": ("ratio_threshold" if rejected and conflict >= int(min_conflict_pixels) and ratio >= float(conflict_ratio_threshold)
                                        else "largest_component_threshold" if rejected else None)}
        audit.append(audit_item)
        if rejected:
            conflicts.append(audit_item)
        else:
            kept.append(candidate)
    kept.sort(key=lambda item: item.score, reverse=True)
    unique_kept = []
    for candidate in kept:
        if any(
            abs(candidate.scale - old.scale) < 1e-6
            and abs(candidate.top_left[0] - old.top_left[0]) + abs(candidate.top_left[1] - old.top_left[1]) < 24
            for old in unique_kept
        ):
            continue
        unique_kept.append(candidate)
        if len(unique_kept) >= max(1, int(output_count)):
            break
    kept = unique_kept
    if not kept:
        fallback_candidates = sorted(source_candidates, key=lambda item: item.score, reverse=True)
        if not fallback_candidates:
            filtered = LocalizationResult(result.map_id, None, None, 0.0, True, [], result.player_roi,
                                           None, None, result.observation_shape,
                                           match_diagnostics=result.match_diagnostics,
                                           debug_candidates=result.debug_candidates)
            fallback = None
            fallback_confidence = 0.0
        else:
            fallback = fallback_candidates[0]
            second = fallback_candidates[1].score if len(fallback_candidates) > 1 else 0.0
            fallback_confidence = float(max(0.0, fallback.score - second))
            filtered = replace(result, best_position=fallback.top_left, best_scale=fallback.scale,
                               confidence=fallback_confidence, low_confidence=fallback_confidence < 0.08,
                               top_k_candidates=[fallback])
    else:
        fallback = None
        fallback_confidence = 0.0
        best = kept[0]
        second = kept[1].score if len(kept) > 1 else 0.0
        confidence = float(max(0.0, best.score - second))
        filtered = replace(result, best_position=best.top_left, best_scale=best.scale,
                            confidence=confidence, low_confidence=confidence < 0.08,
                            top_k_candidates=kept)
    review = {"applied": True, "removed": len(conflicts), "conflicts": conflicts, "candidates": audit,
              "ratio_threshold": float(conflict_ratio_threshold), "min_conflict_pixels": int(min_conflict_pixels),
              "largest_component_ratio_threshold": float(largest_component_ratio_threshold),
              "largest_component_min_pixels": int(largest_component_min_pixels)}
    if fallback is not None:
        review.update(
            {
                "fallback_to_first_candidate": True,
                "fallback_reason": "all_candidates_rejected_by_bg",
                "fallback_top_left": list(fallback.top_left),
                "fallback_scale": float(fallback.scale),
                "fallback_score": float(fallback.score),
                "fallback_confidence": fallback_confidence,
            }
        )
    else:
        review["fallback_to_first_candidate"] = False
    return filtered, review


def _fast_coarse_config(cfg: dict) -> dict:
    coarse = dict(cfg)
    coarse["top_k"] = max(1, int(cfg.get("adaptive_scale_coarse_fast_top_k", 4)))
    coarse["candidate_pool_size"] = max(
        coarse["top_k"],
        int(cfg.get("adaptive_scale_coarse_fast_candidate_pool_size", 16)),
    )
    coarse["geometric_review_enabled"] = False
    return coarse


def _fast_fine_config(cfg: dict, *, preserve_geometric_review: bool = False) -> dict:
    fine = dict(cfg)
    if cfg.get("fixed_scale") is not None and bool(cfg.get("semantic_cv_fast_fixed_scale_mode", False)):
        # A known scale has no scale shortlist to review.  Keep one best
        # structural candidate and avoid allocating/iterating a large pool.
        fine["top_k"] = 1
        fine["candidate_pool_size"] = 4
        fine["candidate_border_padding"] = 0
    else:
        fine["top_k"] = max(4, int(cfg.get("adaptive_scale_fine_fast_top_k", 8)))
        fine["candidate_pool_size"] = max(
            fine["top_k"],
            int(cfg.get("adaptive_scale_fine_fast_candidate_pool_size", 16)),
        )
    if not preserve_geometric_review:
        fine["geometric_review_enabled"] = False
    return fine


def _scale_hypotheses(result: LocalizationResult, maximum: int) -> list[float]:
    hypotheses: list[float] = []
    for candidate in result.top_k_candidates:
        value = float(candidate.scale)
        if value > 0 and not any(abs(value - old) < 1e-7 for old in hypotheses):
            hypotheses.append(value)
        if len(hypotheses) >= max(1, int(maximum)):
            break
    if not hypotheses and result.best_scale is not None and float(result.best_scale) > 0:
        hypotheses.append(float(result.best_scale))
    return hypotheses


def _shortlist_preview_is_stable(result: LocalizationResult, cfg: dict) -> bool:
    if not bool(cfg.get("early_shortlist_overlay_enabled", False)):
        return False
    candidates = result.top_k_candidates[: max(2, int(cfg.get("early_shortlist_overlay_consensus_count", 4)))]
    if len(candidates) < 2 or _best_score(result) < float(cfg.get("early_shortlist_overlay_min_score", 0.30)):
        return False
    positions = np.asarray([candidate.top_left for candidate in candidates], dtype=np.float64)
    scales = np.asarray([candidate.scale for candidate in candidates], dtype=np.float64)
    position_span = np.ptp(positions, axis=0)
    maximum_position_span = float(cfg.get("early_shortlist_overlay_max_position_span_px", 6.0))
    relative_scale_span = float(np.ptp(scales) / max(1e-6, float(np.median(scales))))
    maximum_scale_span = float(cfg.get("early_shortlist_overlay_max_relative_scale_span", 0.04))
    return bool(np.max(position_span) <= maximum_position_span and relative_scale_span <= maximum_scale_span)


def _adaptive_fallback_reason(result: LocalizationResult, cfg: dict) -> str | None:
    if not bool(cfg.get("adaptive_scale_wide_fallback_enabled", False)):
        return None
    if result.best_position is None or result.best_scale is None:
        return "no_location"
    minimum_score = float(cfg.get("adaptive_scale_wide_fallback_min_score", 0.30))
    if _best_score(result) < minimum_score:
        return "low_score"
    step = max(1e-4, float(cfg.get("scale_step", 0.03)))
    boundary_steps = max(0.0, float(cfg.get("adaptive_scale_wide_fallback_boundary_steps", 0.75)))
    margin = step * boundary_steps
    scale = float(result.best_scale)
    if scale <= float(cfg.get("scale_min", scale)) + margin:
        return "lower_boundary"
    if scale >= float(cfg.get("scale_max", scale)) - margin:
        return "upper_boundary"
    return None


def _run_scale_search(
    *,
    template,
    observation: SegmentationResult,
    cfg: dict,
    player_roi: tuple[float, float] | None,
    parallel_coarse_result: LocalizationResult | None = None,
    parallel_coarse_ms: float | None = None,
    shortlist_callback: Callable[[LocalizationResult], None] | None = None,
) -> tuple[LocalizationResult, dict, dict, dict[str, float]]:
    """Run adaptive matching with a fast scale shortlist and conservative fallbacks."""
    stage_timings: dict[str, float] = {}
    adaptive_requested = (
        bool(cfg.get("adaptive_scale_coarse_fast_mode_enabled", False))
        and cfg.get("fixed_scale") is None
        and bool(cfg.get("adaptive_scale_refine_enabled", False))
    )
    fixed_fast_requested = (
        cfg.get("fixed_scale") is not None
        and bool(cfg.get("semantic_cv_fast_fixed_scale_mode", False))
    )
    coarse_cfg = (
        _fast_fine_config(cfg, preserve_geometric_review=True)
        if fixed_fast_requested
        else (_fast_coarse_config(cfg) if adaptive_requested else cfg)
    )
    can_reuse_parallel = (
        parallel_coarse_result is not None
        and parallel_coarse_result.best_scale is not None
        and bool(cfg.get("adaptive_scale_parallel_structure_coarse_enabled", False))
        and adaptive_requested
    )
    if can_reuse_parallel:
        coarse_result = parallel_coarse_result
        stage_timings["coarse_match_ms"] = float(parallel_coarse_ms or 0.0)
        coarse_source = "parallel_structure"
    else:
        started = time.perf_counter()
        coarse_result = match_single_frame(
            template=template,
            observation=observation,
            cfg=coarse_cfg,
            player_roi=player_roi,
        )
        stage_timings["coarse_match_ms"] = (time.perf_counter() - started) * 1000.0
        coarse_source = "constrained"

    diagnostics = {
        "mode": "fixed" if cfg.get("fixed_scale") is not None else "coarse",
        "coarse_scale_min": cfg.get("scale_min"),
        "coarse_scale_max": cfg.get("scale_max"),
        "coarse_scale_step": cfg.get("scale_step"),
        "coarse_best_scale": coarse_result.best_scale,
        "coarse_source": coarse_source,
        "fine_search_performed": False,
        "fast_mode": "adaptive_coarse" if adaptive_requested else None,
        "fast_fallback_performed": False,
    }
    result = coarse_result
    result_cfg = coarse_cfg
    fine_cfg = _adaptive_scale_refine_config(cfg, coarse_result.best_scale)
    if fine_cfg is not None:
        diagnostics.update(
            {
                "fine_search_performed": True,
                "fine_scale_min": fine_cfg["scale_min"],
                "fine_scale_max": fine_cfg["scale_max"],
                "fine_scale_step": fine_cfg["scale_step"],
            }
        )
        if bool(cfg.get("adaptive_scale_staged_fine_enabled", False)):
            fast_fine_cfg = _fast_fine_config(fine_cfg)
            started = time.perf_counter()
            fast_fine_result = match_single_frame(
                template=template,
                observation=observation,
                cfg=fast_fine_cfg,
                player_roi=player_roi,
            )
            stage_timings["fine_scale_shortlist_ms"] = (time.perf_counter() - started) * 1000.0
            if shortlist_callback is not None and _shortlist_preview_is_stable(fast_fine_result, cfg):
                shortlist_callback(fast_fine_result)
                diagnostics["shortlist_preview_published"] = True
            else:
                diagnostics["shortlist_preview_published"] = False
            hypotheses = _scale_hypotheses(
                fast_fine_result,
                int(cfg.get("adaptive_scale_fine_review_max_scales", 4)),
            )
            diagnostics["fine_scale_hypotheses"] = hypotheses
            final_cfg = dict(fine_cfg)
            final_cfg["scale_values"] = hypotheses
            final_cfg["adaptive_scale_refine_enabled"] = False
            review_total = max(
                int(final_cfg.get("top_k", 8)),
                int(cfg.get("adaptive_scale_fine_review_total_candidates", 48)),
            )
            final_cfg["candidate_pool_size"] = max(
                int(final_cfg.get("top_k", 8)),
                int(math.ceil(review_total / max(1, len(hypotheses)))),
            )
            diagnostics["fine_review_total_candidates"] = review_total
            diagnostics["fine_review_candidates_per_scale"] = final_cfg["candidate_pool_size"]
            started = time.perf_counter()
            staged_result = match_single_frame(
                template=template,
                observation=observation,
                cfg=final_cfg,
                player_roi=player_roi,
            )
            stage_timings["fine_final_review_ms"] = (time.perf_counter() - started) * 1000.0
            staged_minimum = float(cfg.get("adaptive_scale_staged_min_score", 0.30))
            staged_invalid = (
                staged_result.best_position is None
                or staged_result.best_scale is None
                or _best_score(staged_result) < staged_minimum
            )
            if staged_invalid and bool(cfg.get("adaptive_scale_staged_full_fallback_enabled", True)):
                started = time.perf_counter()
                staged_result = match_single_frame(
                    template=template,
                    observation=observation,
                    cfg=fine_cfg,
                    player_roi=player_roi,
                )
                stage_timings["fine_full_fallback_ms"] = (time.perf_counter() - started) * 1000.0
                diagnostics["staged_full_fallback_performed"] = True
                result_cfg = fine_cfg
            else:
                diagnostics["staged_full_fallback_performed"] = False
                result_cfg = final_cfg
            result = staged_result
        else:
            started = time.perf_counter()
            result = match_single_frame(
                template=template,
                observation=observation,
                cfg=fine_cfg,
                player_roi=player_roi,
            )
            stage_timings["fine_match_ms"] = (time.perf_counter() - started) * 1000.0
            result_cfg = fine_cfg
        diagnostics["fine_best_scale"] = result.best_scale

    fallback_reason = _adaptive_fallback_reason(result, cfg)
    if fallback_reason is not None:
        initial_best_scale = result.best_scale
        initial_best_score = _best_score(result)
        fallback_cfg = dict(cfg)
        fallback_cfg["scale_min"] = float(cfg.get("adaptive_scale_fallback_scale_min", cfg.get("scale_min", 0.6)))
        fallback_cfg["scale_max"] = float(cfg.get("adaptive_scale_fallback_scale_max", cfg.get("scale_max", 1.0)))
        fallback_cfg["scale_step"] = float(cfg.get("adaptive_scale_fallback_scale_step", cfg.get("scale_step", 0.03)))
        fallback_cfg["adaptive_scale_wide_fallback_enabled"] = False
        started = time.perf_counter()
        result, result_cfg, fallback_diagnostics, fallback_timings = _run_scale_search(
            template=template,
            observation=observation,
            cfg=fallback_cfg,
            player_roi=player_roi,
        )
        stage_timings["wide_fallback_ms"] = (time.perf_counter() - started) * 1000.0
        for key, value in fallback_timings.items():
            stage_timings[f"wide_{key}"] = value
        fallback_diagnostics["fast_fallback_performed"] = True
        fallback_diagnostics["fast_fallback_reason"] = fallback_reason
        fallback_diagnostics["initial_fast_window"] = {
            "scale_min": cfg.get("scale_min"),
            "scale_max": cfg.get("scale_max"),
            "best_scale": initial_best_scale,
            "best_score": initial_best_score,
        }
        diagnostics = fallback_diagnostics
    return result, result_cfg, diagnostics, stage_timings


def _map_detected_players(
    player_detection,
    result,
    obs_bbox: tuple[int, int, int, int],
    template,
    *,
    affine_matrix: np.ndarray | None = None,
    roi_pre_crop_bbox: tuple[int, int, int, int] | None = None,
) -> list[dict]:
    ox, oy, ow, oh = obs_bbox
    players: list[dict] = []
    for player_id, marker in player_detection.markers.items():
        if marker.center is None:
            continue
        px, py = marker.center
        if not (ox <= px < ox + ow and oy <= py < oy + oh):
            continue
        item = {
            "player_id": str(player_id),
            "roi_original": [float(px), float(py)],
            "color_bgr": [int(channel) for channel in marker.color_bgr],
            "score": float(marker.candidates[0][4]) if marker.candidates else None,
            "roi": None,
            "template": None,
            "template_crop": None,
        }
        if affine_matrix is not None and roi_pre_crop_bbox is not None:
            source_point = (
                float(px + roi_pre_crop_bbox[0]),
                float(py + roi_pre_crop_bbox[1]),
            )
            mapped = cv2.transform(
                np.asarray([[source_point]], dtype=np.float32),
                np.asarray(affine_matrix, dtype=np.float32),
            )[0, 0]
            item["roi"] = [source_point[0], source_point[1]]
            item["template"] = [float(mapped[0]), float(mapped[1])]
            item["template_crop"] = [
                float(mapped[0] - template.crop_offset[0]),
                float(mapped[1] - template.crop_offset[1]),
            ]
        elif result.best_position is not None and result.best_scale is not None:
            roi_point = (float(px - ox), float(py - oy))
            item["roi"] = [roi_point[0], roi_point[1]]
            crop_point = map_roi_point_to_template(
                roi_point,
                top_left=result.best_position,
                scale=result.best_scale,
                template_crop_offset=(0, 0),
            )
            full_point = map_roi_point_to_template(
                roi_point,
                top_left=result.best_position,
                scale=result.best_scale,
                template_crop_offset=template.crop_offset,
            )
            item["template_crop"] = [crop_point[0], crop_point[1]]
            item["template"] = [full_point[0], full_point[1]]
        players.append(item)
    return players


def _configured_roi_to_template_affine(
    cfg: dict,
    source_roi_size: tuple[int, int],
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]] | None:
    """Read and size-normalize a GUI-provided full-ROI affine mapping."""
    if not bool(cfg.get("roi_to_template_affine_runtime_enabled", False)):
        return None
    raw_matrix = cfg.get("roi_to_template_affine")
    if raw_matrix is None:
        return None
    try:
        matrix = np.asarray(raw_matrix, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        return None
    source_width, source_height = (int(source_roi_size[0]), int(source_roi_size[1]))
    if source_width <= 0 or source_height <= 0:
        return None
    calibration_size = cfg.get("roi_to_template_affine_source_size")
    try:
        calibration_width = int(calibration_size[0])
        calibration_height = int(calibration_size[1])
    except (TypeError, ValueError, IndexError):
        calibration_width, calibration_height = source_width, source_height
    if calibration_width <= 0 or calibration_height <= 0:
        return None
    if (calibration_width, calibration_height) != (source_width, source_height):
        source_to_calibration = np.float32(
            [
                [calibration_width / float(source_width), 0.0, 0.0],
                [0.0, calibration_height / float(source_height), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        matrix_3x3 = np.vstack((matrix, np.float32([0.0, 0.0, 1.0])))
        matrix = (matrix_3x3 @ source_to_calibration)[:2].astype(np.float32)
    return matrix, (source_width, source_height), (calibration_width, calibration_height)


def _cropped_observation_affine(
    full_roi_to_template: np.ndarray,
    observation_origin: tuple[float, float],
    template_crop_offset: tuple[float, float],
) -> np.ndarray:
    """Compose full-ROI, observation-crop and processed-template offsets."""
    matrix = np.asarray(full_roi_to_template, dtype=np.float32)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise ValueError("invalid full ROI-to-template affine")
    ox, oy = (float(value) for value in observation_origin)
    tx, ty = (float(value) for value in template_crop_offset)
    full_to_processed = np.float32([[1.0, 0.0, -tx], [0.0, 1.0, -ty], [0.0, 0.0, 1.0]])
    local_to_full = np.float32([[1.0, 0.0, ox], [0.0, 1.0, oy], [0.0, 0.0, 1.0]])
    full_matrix = np.vstack((matrix, np.float32([0.0, 0.0, 1.0])))
    return (full_to_processed @ full_matrix @ local_to_full)[:2].astype(np.float32)


def _prepare_match_geometry(segmentation, roi, shared_hsv, static_ignore_mask,
                            roi_pre_crop_bbox, source_roi_size, cfg, timings, need_temporal_edge):
    """Map-independent masks and geometry for a single captured observation."""
    padding = int(cfg.get("preprocess", {}).get("crop_padding", 16))
    min_area = int(cfg.get("preprocess", {}).get("min_map_area", 300))
    obs_bbox = component_content_bbox(segmentation.map_mask, padding=padding, min_area=min_area)
    ox, oy, ow, oh = obs_bbox
    temporal_canvas_bbox = (
        int(roi_pre_crop_bbox[0] + obs_bbox[0]),
        int(roi_pre_crop_bbox[1] + obs_bbox[1]),
        int(obs_bbox[2]),
        int(obs_bbox[3]),
    )
    current_temporal_edge = None
    if need_temporal_edge:
        current_temporal_edge = _temporal_structure_canvas(
            segmentation.edge_mask[oy:oy + oh, ox:ox + ow],
            bbox=temporal_canvas_bbox,
            canvas_shape=(int(source_roi_size[1]), int(source_roi_size[0])),
        )
    known_background_evidence_requested = _known_background_evidence_requested(cfg)
    if known_background_evidence_requested:
        fallback_started = time.perf_counter()
        fallback_background = known_background_from_dark_rim(
            roi,
            segmentation.map_mask,
            segmentation.ignore_mask if segmentation.ignore_mask is not None else static_ignore_mask,
            cfg.get("colors", {}),
            cfg.get("preprocess", {}),
        )
        timings["known_background_fallback_ms"] = (time.perf_counter() - fallback_started) * 1000.0
        corrected_valid = cv2.bitwise_or(segmentation.map_mask, fallback_background)
        corrected_unknown = cv2.bitwise_not(
            cv2.bitwise_or(
                corrected_valid,
                segmentation.ignore_mask if segmentation.ignore_mask is not None else static_ignore_mask,
            )
        )
        segmentation = replace(
            segmentation,
            known_background_mask=fallback_background,
            valid_mask=corrected_valid,
            unknown_mask=corrected_unknown,
        )
    else:
        segmentation = _clear_known_background_evidence(
            segmentation,
            segmentation.ignore_mask if segmentation.ignore_mask is not None else static_ignore_mask,
        )
    match_segmentation = _crop_segmentation(segmentation, obs_bbox)
    # Freeze the observation geometry, refine corridor evidence once, then
    # decide sparse priors from the masks actually sent to CV matching.
    sparse_corridor_started = time.perf_counter()
    filtered_corridor, sparse_corridor_review = filter_sparse_room_corridor(
        match_segmentation.corridor_mask,
        match_segmentation.room_mask,
        roi[oy : oy + oh, ox : ox + ow],
        cfg.get("preprocess", {}),
        hsv=shared_hsv[oy : oy + oh, ox : ox + ow] if shared_hsv is not None else None,
        ignore_mask=match_segmentation.ignore_mask,
    )
    if sparse_corridor_review["applied"]:
        match_segmentation, cleanup_stats = _synchronize_corridor_cleanup(
            match_segmentation, filtered_corridor
        )
        sparse_corridor_review.update(cleanup_stats)
    timings["sparse_room_corridor_ms"] = (time.perf_counter() - sparse_corridor_started) * 1000.0
    return obs_bbox, temporal_canvas_bbox, current_temporal_edge, match_segmentation, sparse_corridor_review


def _anchor_search_border_padding(template_shape, observation_shape, scale, window, minimum):
    """Fit the existing anchor window in the search canvas, never widen it.

    ROI margins may extend beyond a tightly cropped clean template. Padding
    is search-only and its offset is removed by the existing matcher. Bucket
    sizes keep its template cache reusable as the ROI moves between captures.
    """
    height, width = template_shape[:2]
    # The matcher uses float32 scale hypotheses and round-to-nearest sizes.
    scale = float(np.float32(scale))
    ph, pw = (max(1, round(n * scale)) for n in observation_shape[:2])
    cx, cy = (round(float(v)) for v in window["predicted_top_left"])
    radius = max(1, int(window["radius_px"]))
    minimum = max(0, int(minimum))
    # An invalid/off-map anchor cannot justify an arbitrarily large allocation.
    if cx + radius + pw <= 0 or cy + radius + ph <= 0 or cx - radius >= width or cy - radius >= height:
        return minimum
    required = max(minimum, radius - cx, radius - cy,
                   cx + radius + pw - width, cy + radius + ph - height)
    return minimum if required <= minimum else int(math.ceil(required / 64) * 64)


def localize_image(
    config_path: str,
    image_path: str,
    map_id: str,
    *,
    config_data: dict | None = None,
    image_data: np.ndarray | None = None,
    write_result: bool = True,
    emit_console: bool = True,
    progress_callback: Callable[[dict], None] | None = None,
    template_data: ProcessedTemplate | None = None,
    observation_callback: Callable | None = None,
    cancel_callback: Callable | None = None,
    detect_players: bool = True,
    observation_cache=None,
    observation_frame_key: tuple[str, tuple[int, ...], str] | None = None,
    translation_anchor: dict | None = None,
) -> dict:
    def checkpoint():
        if cancel_callback is not None:
            cancel_callback()
    checkpoint()
    started_at = time.perf_counter()
    timings: dict[str, float] = {}
    root = project_root()
    cfg = dict(config_data) if config_data is not None else load_yaml(resolve_path(root, config_path))
    _configure_opencv_threads(cfg)
    cfg.pop("temporal_alignment_window", None)
    cfg.pop("translation_search_window", None)
    temporal_state = None
    temporal_diagnostics: dict[str, object] = {
        "temporal_alignment_attempted": False,
        "temporal_alignment_used": False,
        "temporal_alignment_fallback": False,
    }
    scale_path = str(cfg.get("per_layout_scale_path", "")).strip()
    if scale_path:
        fixed_scale = fixed_scale_for_map(resolve_path(root, scale_path), map_id)
        if fixed_scale is None:
            cfg.pop("fixed_scale", None)
        else:
            cfg["fixed_scale"] = fixed_scale
    screenshot = image_data if image_data is not None else imread_unicode(resolve_path(root, image_path))
    if screenshot is None:
        raise RuntimeError(f"无法读取截图: {image_path}")
    shared_anchor = (translation_anchor is not None and getattr(observation_cache, "shared_anchor", False)
                     and not cfg.get("temporal_alignment_enabled", True))
    if shared_anchor and cfg.get("map_roi") is None:
        roi = screenshot
        roi_rect = (0, 0, roi.shape[1], roi.shape[0])
    else:
        roi, roi_rect = extract_map_roi(screenshot, cfg)
    source_roi_size = (int(roi.shape[1]), int(roi.shape[0]))
    template_path = resolve_path(root, cfg["processed_template_dir"]) / str(map_id)
    template_identity = tuple(
        (name, (template_path / name).stat().st_mtime_ns, (template_path / name).stat().st_size)
        for name in ("meta.json", "image.png", "edge_mask.png") if (template_path / name).exists()
    )
    continuity_key = (str(map_id), str(cfg.get("temporal_alignment_session_key", "")),
                      str(template_path.resolve()), template_identity,
                      cfg.get("fixed_scale"), source_roi_size, cfg.get("temporal_alignment_strategy", "phase"))
    temporal_state = _temporal_state_for_key(map_id, continuity_key)
    affine_mapping = _configured_roi_to_template_affine(cfg, source_roi_size)
    verified_local_result = None
    if affine_mapping is not None:
        # A calibrated transform is a complete placement decision.  Stale
        # scale settings must not start a search or a scale fallback here.
        cfg.pop("fixed_scale", None)
        cfg.pop("scale_values", None)
        cfg["adaptive_scale_refine_enabled"] = False
        cfg["adaptive_scale_wide_fallback_enabled"] = False
    original_roi_rect = roi_rect
    padding = int(cfg.get("preprocess", {}).get("crop_padding", 16))
    min_area = int(cfg.get("preprocess", {}).get("min_map_area", 300))
    roi_pre_crop_bbox = (0, 0, roi.shape[1], roi.shape[0])
    lightweight_pre_crop_bbox = (0, 0, roi.shape[1], roi.shape[0])
    template = None
    early_result: LocalizationResult | None = None
    early_bbox: tuple[int, int, int, int] | None = None
    early_preview_factor = 1.0
    parallel_coarse_result: LocalizationResult | None = None
    parallel_coarse_ms: float | None = None
    def detect_player_timed():
        step_started = time.perf_counter()
        detected = detect_player_icon(roi, cfg)
        timings["player_detection_ms"] = (time.perf_counter() - step_started) * 1000.0
        return detected

    # Route alignment is deliberately structure-only. Player YOLO runs only
    # after the final affine overlay has been published.
    early_structure_mode = False
    # In-memory fixed-scale callers have no template I/O or parallel scale
    # search. Avoid starting/joining an otherwise idle thread for every map.
    inline_template = template_data is not None and cfg.get("fixed_scale") is not None
    with (nullcontext(None) if inline_template else
          ThreadPoolExecutor(max_workers=2, thread_name_prefix="localizer-preprocess")) as executor:
        template_dir = resolve_path(root, cfg["processed_template_dir"])
        if inline_template:
            template_future = Future()
            template_future.set_result(template_data)
        else:
            template_future = executor.submit(
                (lambda: template_data) if template_data is not None
                else (lambda: _load_cached_processed_template(template_dir, map_id)))
        # One immutable input/config key per catalog-search frame; default
        # standalone callers do not use the optional cache.
        observation_cache_key = None
        if observation_cache is not None:
            if observation_frame_key is None:
                observation_cache_key = observation_cache.fingerprint(screenshot, cfg)
            else:
                # Caller owns this immutable frame for the duration of one search.
                # Only the small effective config needs checking for each template.
                observation_cfg = cfg
                if translation_anchor is not None and observation_cache.shared_anchor:
                    # Segmentation is in capture pixels. Scaled observation masks
                    # have their own scale-aware cache in the translation matcher.
                    observation_cfg = {k: v for k, v in cfg.items() if k != 'fixed_scale'}
                observation_cache_key = (observation_frame_key, json.dumps(observation_cfg, sort_keys=True, default=str))
        cached_observation = (observation_cache.get(observation_cache_key)
                              if observation_cache is not None else None)
        timings["observation_preprocess_cache_hit"] = float(cached_observation is not None)
        if cached_observation is not None:
            (roi, static_ignore_mask, shared_hsv, segmentation, roi_pre_crop_bbox, lightweight_pre_crop_bbox, player_marker_ignore, yellow_door_ignore, monster_chest_ignore, teammate_player_marker_ignore, edge_only_icon_ignore, teammate_ignore_review) = cached_observation
            checkpoint()
        else:
            static_ignore_mask = build_static_ignore_mask(roi.shape, cfg)
            # Remove player markers and yellow-door annotations before semantic
            # masks are built. Static screen exclusions remain independent.
            shared_features_enabled = bool(cfg.get("shared_preprocess_features_enabled", True))
            shared_features_started = time.perf_counter()
            shared_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV) if shared_features_enabled else None
            timings["shared_preprocess_features_ms"] = (time.perf_counter() - shared_features_started) * 1000.0
            icon_ignore_started = time.perf_counter()
            player_marker_ignore = fast_player_marker_ignore_mask(roi, cfg, hsv=shared_hsv)
            yellow_door_ignore = fast_yellow_door_ignore_mask(roi, cfg, hsv=shared_hsv)
            gold_seed_candidates = []
            monster_chest_ignore = fast_monster_chest_ignore_mask(
                roi, cfg, hsv=shared_hsv, gold_seed_candidates=gold_seed_candidates
            )
            timings["icon_ignore_masks_ms"] = (time.perf_counter() - icon_ignore_started) * 1000.0
            semantic_annotation_ignore = cv2.bitwise_or(
                cv2.bitwise_or(player_marker_ignore, yellow_door_ignore),
                monster_chest_ignore,
            )
            base_ignore_mask = cv2.bitwise_or(static_ignore_mask, semantic_annotation_ignore)
            lightweight_pre_crop_enabled = bool(
                cfg.get("preprocess", {}).get("lightweight_roi_pre_crop_enabled", True)
            )
            timings["lightweight_roi_pre_crop_enabled"] = 1.0 if lightweight_pre_crop_enabled else 0.0
            if lightweight_pre_crop_enabled:
                lightweight_started = time.perf_counter()
                lightweight_pre_crop_bbox = _lightweight_roi_pre_crop_bbox(roi, cfg, base_ignore_mask)
                timings["lightweight_roi_pre_crop_ms"] = (time.perf_counter() - lightweight_started) * 1000.0
                lx, ly, lw, lh = lightweight_pre_crop_bbox
                timings["lightweight_roi_pre_crop_area_ratio"] = (lw * lh) / max(1.0, float(roi.shape[1] * roi.shape[0]))
                if (lx, ly, lw, lh) != (0, 0, roi.shape[1], roi.shape[0]):
                    gold_seed_candidates = [(x-lx,y-ly,w,h) for x,y,w,h in gold_seed_candidates
                                            if x>=lx and y>=ly and x+w<=lx+lw and y+h<=ly+lh]
                    roi = roi[ly : ly + lh, lx : lx + lw].copy()
                    static_ignore_mask = static_ignore_mask[ly : ly + lh, lx : lx + lw].copy()
                    player_marker_ignore = player_marker_ignore[ly : ly + lh, lx : lx + lw].copy()
                    yellow_door_ignore = yellow_door_ignore[ly : ly + lh, lx : lx + lw].copy()
                    monster_chest_ignore = monster_chest_ignore[ly : ly + lh, lx : lx + lw].copy()
                    semantic_annotation_ignore = semantic_annotation_ignore[ly : ly + lh, lx : lx + lw].copy()
                    base_ignore_mask = base_ignore_mask[ly : ly + lh, lx : lx + lw].copy()
                    if shared_hsv is not None:
                        shared_hsv = shared_hsv[ly : ly + lh, lx : lx + lw]
                    roi_pre_crop_bbox = lightweight_pre_crop_bbox
            segmentation_started = time.perf_counter()
            expansion_started = time.perf_counter()
            edge_only_icon_ignore = build_edge_only_icon_ignore_mask(
                roi, cfg, hsv=shared_hsv, player_marker_mask=player_marker_ignore,
                chest_icon_mask=monster_chest_ignore,
                gold_seed_candidates=gold_seed_candidates,
            )
            timings["edge_icon_local_expansion_ms"] = (time.perf_counter()-expansion_started)*1000.0
            segmentation = segment_map(
                roi,
                cfg,
                ignore_mask=base_ignore_mask,
                semantic_fill_mask=semantic_annotation_ignore,
                infer_known_background=False,
                structure_only=early_structure_mode,
                include_stairs=float(cfg.get("stair_weight", 0.0)) > 0.0,
                exclude_unknown_edges=True,
                hsv=shared_hsv,
                icon_ignore_mask=semantic_annotation_ignore if shared_features_enabled else None,
                edge_only_ignore_mask=edge_only_icon_ignore,
            )
            checkpoint()
            # This is the established main-program ROI preprocessing crop: static
            # UI exclusions and semantic map evidence determine the visible map
            # content before every downstream inference stage.
            pre_crop_padding = int(cfg.get("preprocess", {}).get("roi_pre_crop_padding", 16))
            pre_crop_min_area = int(cfg.get("preprocess", {}).get("roi_pre_crop_min_area", min_area))
            pre_crop_keep_area_ratio = float(cfg.get("preprocess", {}).get("roi_pre_crop_keep_area_ratio", 0.08))
            roi_pre_crop_bbox = component_content_bbox(
                segmentation.map_mask,
                padding=pre_crop_padding,
                min_area=pre_crop_min_area,
                keep_area_ratio=pre_crop_keep_area_ratio,
            )
            semantic_pre_crop_bbox = roi_pre_crop_bbox
            px, py, pw, ph = semantic_pre_crop_bbox
            resegment_after_pre_crop = bool(
                cfg.get("preprocess", {}).get("roi_pre_crop_resegment_enabled", False)
            )
            if (px, py, pw, ph) != (0, 0, roi.shape[1], roi.shape[0]):
                roi = roi[py : py + ph, px : px + pw].copy()
                static_ignore_mask = static_ignore_mask[py : py + ph, px : px + pw].copy()
                player_marker_ignore = player_marker_ignore[py : py + ph, px : px + pw].copy()
                yellow_door_ignore = yellow_door_ignore[py : py + ph, px : px + pw].copy()
                monster_chest_ignore = monster_chest_ignore[py : py + ph, px : px + pw].copy()
                semantic_annotation_ignore = semantic_annotation_ignore[py : py + ph, px : px + pw].copy()
                base_ignore_mask = base_ignore_mask[py : py + ph, px : px + pw].copy()
                edge_only_icon_ignore = edge_only_icon_ignore[py : py + ph, px : px + pw].copy()
                if shared_hsv is not None:
                    shared_hsv = shared_hsv[py : py + ph, px : px + pw]
                if resegment_after_pre_crop:
                    segmentation = segment_map(
                        roi,
                        cfg,
                        ignore_mask=base_ignore_mask,
                        semantic_fill_mask=semantic_annotation_ignore,
                        infer_known_background=False,
                        structure_only=early_structure_mode,
                        include_stairs=float(cfg.get("stair_weight", 0.0)) > 0.0,
                        exclude_unknown_edges=True,
                        hsv=shared_hsv,
                        icon_ignore_mask=semantic_annotation_ignore if shared_features_enabled else None,
                        edge_only_ignore_mask=edge_only_icon_ignore,
                    )
                else:
                    segmentation = _crop_segmentation(segmentation, semantic_pre_crop_bbox)
                roi_pre_crop_bbox = (
                    int(lightweight_pre_crop_bbox[0] + px),
                    int(lightweight_pre_crop_bbox[1] + py),
                    int(pw),
                    int(ph),
                )
            else:
                roi_pre_crop_bbox = lightweight_pre_crop_bbox
            timings["roi_pre_crop_resegment_enabled"] = 1.0 if resegment_after_pre_crop else 0.0
            teammate_player_marker_ignore = np.zeros(roi.shape[:2], dtype=np.uint8)
            teammate_ignore_review = {
                "enabled": bool(cfg.get("preprocess", {}).get("sparse_teammate_player_marker_ignore_enabled", True)),
                "maximum_components": int(cfg.get("preprocess", {}).get("sparse_teammate_player_marker_ignore_max_components", 1)),
                "method": "learned_cv",
                "applied": False,
                "detected_player_ids": [],
                "mask_pixels": 0,
            }
            if teammate_ignore_review["enabled"]:
                teammate_counts = semantic_component_counts(segmentation, min_area=60)
                teammate_ignore_review.update(teammate_counts)
                if int(teammate_counts.get("total_components", 0)) <= int(teammate_ignore_review["maximum_components"]):
                    teammate_started = time.perf_counter()
                    teammate_player_marker_ignore, detected_teammate_ids = fast_teammate_player_marker_ignore_mask(
                        roi,
                        cfg,
                        hsv=shared_hsv,
                    )
                    timings["sparse_teammate_player_marker_cv_ms"] = (time.perf_counter() - teammate_started) * 1000.0
                    teammate_ignore_review["detected_player_ids"] = detected_teammate_ids
                    teammate_ignore_review["mask_pixels"] = int(cv2.countNonZero(teammate_player_marker_ignore))
                    if cv2.countNonZero(teammate_player_marker_ignore) > 0:
                        teammate_ignore_review["applied"] = True
                        edge_only_icon_ignore = cv2.bitwise_or(edge_only_icon_ignore,
                            build_edge_only_icon_ignore_mask(roi, cfg, hsv=shared_hsv,
                                player_marker_mask=teammate_player_marker_ignore,
                                chest_icon_mask=np.zeros(roi.shape[:2], np.uint8),
                                gold_seed_candidates=()))
                        semantic_annotation_ignore = cv2.bitwise_or(
                            semantic_annotation_ignore,
                            teammate_player_marker_ignore,
                        )
                        base_ignore_mask = cv2.bitwise_or(static_ignore_mask, semantic_annotation_ignore)
                        segmentation = segment_map(
                            roi,
                            cfg,
                            ignore_mask=base_ignore_mask,
                            semantic_fill_mask=semantic_annotation_ignore,
                            infer_known_background=False,
                            structure_only=early_structure_mode,
                            include_stairs=float(cfg.get("stair_weight", 0.0)) > 0.0,
                            exclude_unknown_edges=True,
                            hsv=shared_hsv,
                            icon_ignore_mask=semantic_annotation_ignore if shared_features_enabled else None,
                            edge_only_ignore_mask=edge_only_icon_ignore,
                        )
            checkpoint()
            timings["segmentation_ms"] = (time.perf_counter() - segmentation_started) * 1000.0

            if observation_cache is not None:
                observation_cache.put(observation_cache_key, (roi, static_ignore_mask, shared_hsv, segmentation, roi_pre_crop_bbox, lightweight_pre_crop_bbox, player_marker_ignore, yellow_door_ignore, monster_chest_ignore, teammate_player_marker_ignore, edge_only_icon_ignore, teammate_ignore_review))
        if early_structure_mode:
            early_started = time.perf_counter()
            # The structure preview shares the full-resolution segmentation
            # used by the final path.  Downsampling here would require a
            # second coordinate rebasing step and reintroduce alignment drift.
            preview_factor = 1.0
            early_preview_factor = preview_factor
            early_segmentation = segmentation
            early_bbox = component_content_bbox(
                early_segmentation.map_mask,
                padding=padding,
                min_area=min_area,
            )
            early_segmentation = _crop_segmentation(early_segmentation, early_bbox)
            template = template_future.result()
            early_cfg = _fast_fine_config(cfg)
            early_cfg["fixed_scale"] = float(cfg["fixed_scale"])
            early_result = match_single_frame(
                template=template,
                observation=early_segmentation,
                cfg=early_cfg,
                player_roi=None,
            )
            if early_result.best_position is not None and early_result.best_scale is not None:
                early_payload = early_result.to_dict()
                early_payload["scale_search"] = {
                    "mode": "fixed_early_structure",
                    "coarse_best_scale": early_result.best_scale,
                    "fine_search_performed": False,
                    "fast_mode": "structure_before_player",
                    "fast_fallback_performed": False,
                }
                early_payload["players"] = []
                early_payload["roi_rect"] = list(original_roi_rect)
                early_payload["observation_bbox"] = [
                    int(roi_pre_crop_bbox[0] + early_bbox[0]),
                    int(roi_pre_crop_bbox[1] + early_bbox[1]),
                    int(early_bbox[2]),
                    int(early_bbox[3]),
                ]
                early_payload["observation_bbox_local"] = [int(value) for value in early_bbox]
                early_payload["player_roi_original"] = None
                early_payload["debug_paths"] = {}
                early_payload["result_phase"] = "structure"
                early_payload["timings"] = {
                    "preview_scale": preview_factor,
                    "early_structure_total_ms": round((time.perf_counter() - started_at) * 1000.0, 3),
                }
                progress_callback(early_payload)
            timings["early_structure_publish_ms"] = (time.perf_counter() - early_started) * 1000.0
            timings["player_detection_deferred_ms"] = (time.perf_counter() - started_at) * 1000.0
        parallel_coarse_future = None
        parallel_coarse_requested = (
            bool(cfg.get("adaptive_scale_parallel_structure_coarse_enabled", False))
            and cfg.get("fixed_scale") is None
            and bool(cfg.get("adaptive_scale_refine_enabled", False))
        )
        if parallel_coarse_requested:
            parallel_bbox = component_content_bbox(segmentation.map_mask, padding=padding, min_area=min_area)
            parallel_segmentation = _crop_segmentation(segmentation, parallel_bbox)
            template = template_future.result()
            parallel_cfg = _fast_coarse_config(cfg)
            parallel_cfg.pop("allowed_player_template_points", None)
            parallel_cfg.pop("allowed_player_template_radius", None)
            parallel_cfg.pop("allowed_player_template_radii", None)
            parallel_cfg.pop("allowed_player_template_regions", None)

            def run_parallel_coarse() -> tuple[LocalizationResult, float]:
                step_started = time.perf_counter()
                found = match_single_frame(
                    template=template,
                    observation=parallel_segmentation,
                    cfg=parallel_cfg,
                    player_roi=None,
                )
                return found, (time.perf_counter() - step_started) * 1000.0

            parallel_coarse_future = executor.submit(run_parallel_coarse)
        if parallel_coarse_future is not None:
            try:
                parallel_coarse_result, parallel_coarse_ms = parallel_coarse_future.result()
                timings["parallel_structure_coarse_ms"] = float(parallel_coarse_ms)
            except Exception:
                parallel_coarse_result = None
                parallel_coarse_ms = None
                timings["parallel_structure_coarse_failed"] = 1.0
    timings["parallel_preprocess_wall_ms"] = (time.perf_counter() - started_at) * 1000.0
    # Keep the complete ignore mask used by semantic segmentation (static UI
    # plus player, door, exit, monster and chest glyphs). Replacing it with
    # static_ignore_mask here would make saved debug masks lose icon ignores.
    ignore_mask = segmentation.ignore_mask if segmentation.ignore_mask is not None else static_ignore_mask
    simple_temporal = cfg.get("temporal_alignment_strategy", "phase") == "simple"
    geometry = observation_cache.geometry if shared_anchor else None
    if geometry is None:
        geometry = _prepare_match_geometry(segmentation, roi, shared_hsv, static_ignore_mask,
            roi_pre_crop_bbox, source_roi_size, cfg, timings, not simple_temporal and not shared_anchor)
        if shared_anchor:
            # Candidate-specific scoring reads the same final masks. Protect them
            # from accidental writes by a later matcher or observation callback.
            _, _, _, prepared_masks, _ = geometry
            for mask in vars(prepared_masks).values():
                if isinstance(mask, np.ndarray):
                    mask.setflags(write=False)
            observation_cache.geometry = geometry
    obs_bbox, temporal_canvas_bbox, current_temporal_edge, match_segmentation, sparse_corridor_review = geometry
    ox, oy, ow, oh = obs_bbox
    if sparse_corridor_review["applied"]:
        early_result = None
        parallel_coarse_result = None
    template = template_future.result()
    temporal_started = time.perf_counter()
    temporal_prediction = _temporal_alignment_candidate(
        state=temporal_state,
        current_edge=current_temporal_edge,
        map_id=str(map_id),
        fixed_scale=float(cfg["fixed_scale"]) if cfg.get("fixed_scale") is not None else None,
        cfg=cfg,
        observation_origin=temporal_canvas_bbox[:2],
        template_offset=template.crop_offset,
        source_roi_size=source_roi_size,
    )
    timings["temporal_alignment_estimation_ms"] = (time.perf_counter() - temporal_started) * 1000.0
    if temporal_prediction is not None:
        temporal_window, temporal_candidate_diagnostics = temporal_prediction
        cfg["temporal_alignment_window"] = temporal_window
        temporal_diagnostics.update(temporal_candidate_diagnostics)
        temporal_diagnostics["temporal_alignment_used"] = True

    checkpoint()
    if observation_callback is not None:
        observation_callback(match_segmentation, (
            roi_pre_crop_bbox[0]+ox, roi_pre_crop_bbox[1]+oy, ow, oh))
    anchor_boundary = None
    if translation_anchor is not None:
        # Anchor coordinates are in the uncropped source ROI/template. Install
        # the search-only constraint AFTER preprocessing/cache lookup so each
        # candidate template still shares exactly the same observation masks.
        anchor_scale = float(cfg["fixed_scale"])
        source = translation_anchor["roi_point"]
        target = translation_anchor["template_point"]
        predicted = [float(target[i]) + anchor_scale *
                     (temporal_canvas_bbox[i] - float(source[i])) - template.crop_offset[i]
                     for i in range(2)]
        radius = float(translation_anchor["radius_px"])
        if not np.isfinite([*predicted, radius, anchor_scale]).all() or radius < 1 or anchor_scale <= 0:
            raise ValueError("Invalid translation anchor")
        cfg["translation_search_window"] = dict(predicted_top_left=predicted, radius_px=radius)
        if translation_anchor.get("preserve_window_at_template_boundary", False):
            previous_padding = max(0, int(cfg.get("candidate_border_padding", 0)))
            cfg["candidate_border_padding"] = _anchor_search_border_padding(
                template.map_mask.shape, match_segmentation.map_mask.shape,
                anchor_scale, cfg["translation_search_window"], previous_padding)
            anchor_boundary = dict(original_padding_px=previous_padding,
                effective_padding_px=cfg["candidate_border_padding"], radius_px=radius)
        if observation_cache is not None:
            cfg["_translation_mask_cache"] = observation_cache.match_mask_cache
        cfg["low_resolution_coarse_enabled"] = False
        cfg["low_resolution_full_match_enabled"] = False
        # A global coarse/early result cannot bypass the explicit window.
        early_result = None
        parallel_coarse_result = None
    semantic_structure_started = time.perf_counter()
    geometric_review_requested = bool(cfg.get("geometric_review_enabled", False))
    geometric_review_sparse_only = bool(cfg.get("geometric_review_sparse_semantic_only_enabled", True))
    semantic_component_review: dict[str, object] = {
        "enabled": geometric_review_requested,
        "sparse_only": geometric_review_sparse_only,
        "count_stage": "after_corridor_cleanup",
        "corridor_cleanup_applied": bool(sparse_corridor_review["applied"]),
    }
    def counts_for_area(area):
        if not shared_anchor:
            return semantic_component_counts(match_segmentation, min_area=area)
        counts = observation_cache.component_counts
        if area not in counts:
            counts[area] = semantic_component_counts(match_segmentation, min_area=area)
        return counts[area]

    sparse_constraint_requested = cfg.get("allowed_player_constraint_semantic_component_max") is not None
    component_counts = None
    if (geometric_review_requested and geometric_review_sparse_only) or sparse_constraint_requested:
        component_counts = counts_for_area(int(cfg.get("geometric_review_semantic_component_min_area", 60)))
        semantic_component_review.update(component_counts)
    if geometric_review_requested and geometric_review_sparse_only:
        assert component_counts is not None
        semantic_component_review.update(_apply_sparse_geometric_review_gate(cfg, component_counts))
    else:
        semantic_component_review["review_applied"] = geometric_review_requested
    if sparse_constraint_requested:
        assert component_counts is not None
        constraint_state = _apply_sparse_structure_constraint(cfg, component_counts)
        semantic_component_review["structure_constraint_requested"] = constraint_state["requested"]
        semantic_component_review["structure_constraint_applied"] = constraint_state["applied"]
        semantic_component_review["structure_constraint_maximum_components"] = constraint_state["maximum_components"]
    timings["semantic_structure_constraint_ms"] = (time.perf_counter() - semantic_structure_started) * 1000.0
    match_player_center = _structure_constraint_anchor(
        obs_bbox,
        cfg,
        source_roi_size=source_roi_size,
        roi_pre_crop_bbox=roi_pre_crop_bbox,
    )
    if match_player_center is not None:
        # The map viewport is player-centered. Keep transition binding usable
        # without running player recognition before structural alignment.
        semantic_component_review["structure_constraint_anchor"] = list(match_player_center)
    if template is None:
        template = template_future.result()

    def publish_shortlist_preview(preview_result: LocalizationResult) -> None:
        if progress_callback is None:
            return
        preview_payload = preview_result.to_dict()
        preview_payload["scale_search"] = {
            "mode": "adaptive_shortlist",
            "fine_best_scale": preview_result.best_scale,
            "fine_search_performed": True,
        }
        preview_payload["players"] = []
        preview_payload["roi_rect"] = list(original_roi_rect)
        preview_payload["observation_bbox"] = [
            int(roi_pre_crop_bbox[0] + obs_bbox[0]),
            int(roi_pre_crop_bbox[1] + obs_bbox[1]),
            int(obs_bbox[2]),
            int(obs_bbox[3]),
        ]
        preview_payload["observation_bbox_local"] = [int(value) for value in obs_bbox]
        preview_payload["player_roi_original"] = None
        preview_payload["debug_paths"] = {}
        preview_payload["result_phase"] = "shortlist"
        preview_payload["sparse_room_corridor_review"] = sparse_corridor_review
        preview_payload["timings"] = {
            key: round(value, 3) for key, value in timings.items()
        }
        preview_payload["timings"]["shortlist_total_ms"] = round(
            (time.perf_counter() - started_at) * 1000.0,
            3,
        )
        progress_callback(preview_payload)

    # A fixed-scale structure result is already a complete geometric answer.
    # Player detection is only needed to add markers; rerunning the structural
    # search after YOLO needlessly delayed the overlay and could not improve
    # the map-to-template transform.  Rebase the result if player masking
    # changed the content bbox slightly, and retain the old search as fallback.
    reuse_structure = (
        bool(cfg.get("reuse_early_structure_match_for_fixed_scale", True))
        and cfg.get("fixed_scale") is not None
        and early_result is not None
        and early_bbox is not None
        and early_preview_factor >= 0.999
        and early_result.best_position is not None
        and early_result.best_scale is not None
        and _best_score(early_result) >= float(cfg.get("early_structure_reuse_min_score", 0.30))
        and not bool(cfg.get("geometric_review_enabled", False))
    )
    if affine_mapping is not None:
        full_affine, effective_source_size, calibration_source_size = affine_mapping
        observation_origin = (
            float(roi_pre_crop_bbox[0] + obs_bbox[0]),
            float(roi_pre_crop_bbox[1] + obs_bbox[1]),
        )
        affine_for_match = _cropped_observation_affine(
            full_affine,
            observation_origin,
            template.crop_offset,
        )
        result = match_single_frame_affine(
            template=template,
            observation=match_segmentation,
            cfg=cfg,
            affine_matrix=affine_for_match,
            player_roi=match_player_center,
        )
        match_cfg = cfg
        scale_search = {
            "mode": "affine",
            "mapping_mode": "affine",
            "scale_search_performed": False,
            "scale_search_bypassed": True,
            "affine_source_size": [int(value) for value in effective_source_size],
            "affine_calibration_source_size": [int(value) for value in calibration_source_size],
            "affine_matrix": np.asarray(full_affine, dtype=np.float32).tolist(),
        }
        scale_timings = {
            "coarse_match_ms": 0.0,
            "fine_match_ms": 0.0,
            "scale_search_ms": 0.0,
        }
    elif reuse_structure:
        ex, ey, _, _ = early_bbox
        best_x, best_y = early_result.best_position
        scale = float(early_result.best_scale)
        # Template position is expressed relative to the observation crop.
        # Moving that crop origin therefore moves the template origin by the
        # same amount multiplied by the fixed scale.
        rebased_position = (
            float(best_x) + scale * float(obs_bbox[0] - ex),
            float(best_y) + scale * float(obs_bbox[1] - ey),
        )
        result = replace(early_result, best_position=rebased_position)
        match_cfg = cfg
        scale_search = {
            "mode": "fixed_structure_reused",
            "coarse_best_scale": result.best_scale,
            "fine_search_performed": False,
            "fast_mode": "structure_before_player",
            "fast_fallback_performed": False,
        }
        scale_timings = {
            "coarse_match_ms": 0.0,
            "fine_match_ms": 0.0,
            "scale_search_ms": 0.0,
        }
        timings["structure_match_reused"] = 1.0
    else:
        local_cfg = dict(cfg)
        using_local = temporal_prediction is not None
        if using_local:
            # Native-resolution correlation in the small response window.
            local_cfg["low_resolution_coarse_enabled"] = False
            local_cfg["low_resolution_full_match_enabled"] = False
        match_started = time.perf_counter()
        result, match_cfg, scale_search, scale_timings = _run_scale_search(
            template=template, observation=match_segmentation, cfg=local_cfg,
            player_roi=match_player_center,
            parallel_coarse_result=parallel_coarse_result,
            parallel_coarse_ms=parallel_coarse_ms,
            shortlist_callback=None if using_local else (publish_shortlist_preview if progress_callback is not None else None),
        )
        if using_local:
            timings["temporal_local_match_ms"] = (time.perf_counter() - match_started) * 1000.0
            verify_started = time.perf_counter()
            if simple_temporal:
                quality = {"verification": "existing_match_scores_only"}
                reason = simple_rejection_reason(result, cfg, temporal_prediction[0])
            else:
                quality = {"verification": "existing_cv_scores_only"}
                reason = score_rejection_reason(result, cfg, temporal_prediction[0])
            temporal_diagnostics["temporal_alignment_local_quality"] = quality
            temporal_diagnostics["temporal_alignment_local_margin_known"] = len(result.top_k_candidates) >= 2
            temporal_diagnostics["temporal_alignment_local_score"] = _best_score(result)
            timings["temporal_local_verification_ms"] = (time.perf_counter() - verify_started) * 1000.0
            if reason is not None:
                fallback_cfg = dict(cfg)
                fallback_cfg.pop("temporal_alignment_window", None)
                fallback_cfg["temporal_alignment_enabled"] = False
                fallback_started = time.perf_counter()
                result, match_cfg, scale_search, fallback_timings = _run_scale_search(
                    template=template, observation=match_segmentation, cfg=fallback_cfg,
                    player_roi=match_player_center,
                    parallel_coarse_result=parallel_coarse_result,
                    parallel_coarse_ms=parallel_coarse_ms,
                    shortlist_callback=publish_shortlist_preview if progress_callback is not None else None,
                )
                timings["temporal_full_fallback_ms"] = (time.perf_counter() - fallback_started) * 1000.0
                scale_timings = {**{f"local_{k}": v for k, v in scale_timings.items()}, **fallback_timings}
                temporal_diagnostics["temporal_alignment_fallback"] = True
                temporal_diagnostics["temporal_alignment_fallback_reason"] = reason
            else:
                temporal_diagnostics["temporal_alignment_accepted"] = True
                # The raw margin stays unknown for a unique local peak.
                # Acceptance follows the selected strategy's explicit gate.
                result = replace(result, low_confidence=False)
                verified_local_result = result
        timings["temporal_search_total_ms"] = (time.perf_counter() - match_started) * 1000.0
    timings.update(scale_timings)
    timings.update({key: value for key, value in temporal_diagnostics.items() if isinstance(value, (int, float))})
    if geometric_review_requested and geometric_review_sparse_only:
        semantic_component_review["review_applied"] = bool(result.geometric_review_applied)
        semantic_component_review["stage1_margin"] = result.geometric_review_stage1_margin
        semantic_component_review["minimum_stage1_margin_to_skip"] = float(
            cfg.get("geometric_review_skip_if_stage1_margin_at_least", 0.0)
        )
    semantic_bg_filter_started = time.perf_counter()
    semantic_bg_filter = {"applied": False, "removed": 0, "conflicts": []}
    if bool(cfg.get("semantic_bg_candidate_filter_enabled", False)):
        semantic_max = int(cfg.get("semantic_bg_filter_component_max", 2))
        review_counts = counts_for_area(60)
        semantic_total = int(review_counts.get("total_components", 0))
        if semantic_total <= semantic_max:
            result, semantic_bg_filter = _filter_candidates_by_known_background(
                result,
                template,
                match_segmentation,
                conflict_threshold=int(cfg.get("semantic_bg_conflict_pixel_threshold", 0)),
                candidate_border_padding=int(cfg.get("candidate_border_padding", 0)),
                output_count=int(cfg.get("top_k", 8)),
                conflict_ratio_threshold=float(cfg.get("semantic_bg_conflict_ratio_threshold", 0.12)),
                min_conflict_pixels=int(cfg.get("semantic_bg_conflict_min_pixels", 48)),
                largest_component_ratio_threshold=float(cfg.get("semantic_bg_largest_component_ratio_threshold", 0.08)),
                largest_component_min_pixels=int(cfg.get("semantic_bg_largest_component_min_pixels", 24)),
            )
            semantic_bg_filter["component_count"] = semantic_total
            semantic_bg_filter["component_max"] = semantic_max
        else:
            semantic_bg_filter = {"applied": False, "removed": 0, "conflicts": [],
                                  "component_count": semantic_total, "component_max": semantic_max}
    timings["semantic_bg_candidate_filter_ms"] = (time.perf_counter() - semantic_bg_filter_started) * 1000.0
    save_debug = _debug_images_enabled(cfg)
    output_base = resolve_path(root, cfg.get("output_dir", "outputs"))
    if save_debug or write_result:
        output_base = ensure_dir(output_base)
    if bool(cfg.get("output_dir_direct", False)):
        out_dir = output_base
    else:
        out_dir = output_base / f"{timestamp()}_{map_id}"
        if save_debug or write_result:
            out_dir = ensure_dir(out_dir)
    payload = result.to_dict()
    payload["edge_source"] = "hsv_v_canny"
    payload["template_edge_source"] = "hsv_v_canny"
    payload["scale_search"] = scale_search
    payload["mapping_mode"] = "affine" if affine_mapping is not None else "scale"
    payload["scale_search_bypassed"] = bool(affine_mapping is not None)
    if affine_mapping is not None:
        full_affine, effective_source_size, calibration_source_size = affine_mapping
        payload["roi_to_template_affine"] = np.asarray(full_affine, dtype=np.float32).tolist()
        payload["overlay_roi_to_template_affine"] = np.asarray(full_affine, dtype=np.float32).tolist()
        payload["roi_to_template_affine_source_size"] = [int(value) for value in effective_source_size]
        payload["roi_to_template_affine_calibration_source_size"] = [int(value) for value in calibration_source_size]
        payload["roi_to_template_affine_key"] = cfg.get("roi_to_template_affine_key")
        payload["roi_to_template_affine_processed_template_matrix"] = np.asarray(
            _cropped_observation_affine(
                full_affine,
                (float(roi_pre_crop_bbox[0] + obs_bbox[0]), float(roi_pre_crop_bbox[1] + obs_bbox[1])),
                template.crop_offset,
            ),
            dtype=np.float32,
        ).tolist()
    payload["semantic_component_review"] = semantic_component_review
    payload["sparse_room_corridor_review"] = sparse_corridor_review
    payload["sparse_teammate_player_marker_ignore"] = teammate_ignore_review
    payload["semantic_bg_candidate_filter"] = semantic_bg_filter
    payload["players"] = []
    payload["roi_rect"] = list(original_roi_rect)
    payload["observation_bbox"] = [
        int(roi_pre_crop_bbox[0] + obs_bbox[0]),
        int(roi_pre_crop_bbox[1] + obs_bbox[1]),
        int(obs_bbox[2]),
        int(obs_bbox[3]),
    ]
    payload["observation_bbox_local"] = [int(v) for v in obs_bbox]
    payload["player_roi_original"] = None
    payload["roi_pre_crop_bbox"] = [int(value) for value in roi_pre_crop_bbox]
    payload["lightweight_roi_pre_crop_bbox"] = [int(value) for value in lightweight_pre_crop_bbox]
    if bool(cfg.get("temporal_alignment_enabled", True)) and affine_mapping is None:
        if result is verified_local_result:
            anchor_reason = None
        elif simple_temporal:
            anchor_reason = simple_rejection_reason(result, cfg)
        else:
            anchor_reason = score_rejection_reason(
                result, cfg, minimum_score=float(cfg.get("temporal_alignment_state_min_score", .45)),
            )
        temporal_diagnostics["temporal_alignment_anchor_rejection"] = anchor_reason
        if anchor_reason is None and result.best_scale is not None:
            _TEMPORAL_ALIGNMENT_STATE[str(map_id)] = {
                "map_id": str(map_id), "continuity_key": continuity_key,
                "edge_canvas": current_temporal_edge.copy() if current_temporal_edge is not None else None,
                "reference_translation": reference_translation(result.best_position, float(result.best_scale), temporal_canvas_bbox[:2], template.crop_offset),
                "best_scale": float(result.best_scale), "score": float(_best_score(result)),
                "timestamp": frame_time(cfg),
                "source_roi_size": [int(source_roi_size[0]), int(source_roi_size[1])],
            }
        else:
            # Never propagate a failed result or keep reviving an older anchor.
            _TEMPORAL_ALIGNMENT_STATE.clear()
    payload["temporal_alignment"] = dict(temporal_diagnostics)
    if anchor_boundary is not None:
        payload["anchor_search_boundary"] = anchor_boundary
    timings["alignment_before_player_detection_ms"] = (time.perf_counter() - started_at) * 1000.0
    if progress_callback is not None:
        aligned_payload = dict(payload)
        aligned_payload["debug_paths"] = {}
        aligned_payload["result_phase"] = "aligned"
        aligned_payload["timings"] = {
            key: round(value, 3) for key, value in timings.items()
        }
        progress_callback(aligned_payload)
        timings["aligned_publish_ms"] = (time.perf_counter() - started_at) * 1000.0 - timings[
            "alignment_before_player_detection_ms"
        ]

    timings["player_detection_started_after_alignment_ms"] = (time.perf_counter() - started_at) * 1000.0
    checkpoint()
    if detect_players:
        player = detect_player_timed()
    else:
        if __package__:
            from .src.icon_detector import PlayerDetection
        else:
            from src.icon_detector import PlayerDetection
        player = PlayerDetection(None, np.zeros(roi.shape[:2], np.uint8), [], {})
    mapped_players = _map_detected_players(
        player,
        result,
        obs_bbox,
        template,
        affine_matrix=affine_mapping[0] if affine_mapping is not None else None,
        roi_pre_crop_bbox=roi_pre_crop_bbox if affine_mapping is not None else None,
    )
    for item in mapped_players:
        point = item.get("roi_original")
        if isinstance(point, list) and len(point) >= 2:
            item["roi_original"] = [
                float(point[0] + roi_pre_crop_bbox[0]),
                float(point[1] + roi_pre_crop_bbox[1]),
            ]
    payload["players"] = mapped_players
    if affine_mapping is not None and mapped_players:
        first_template = mapped_players[0].get("template")
        first_template_crop = mapped_players[0].get("template_crop")
        if isinstance(first_template, list) and len(first_template) >= 2:
            payload["player_position_in_template"] = [
                float(first_template[0]),
                float(first_template[1]),
            ]
        if isinstance(first_template_crop, list) and len(first_template_crop) >= 2:
            payload["player_position_in_template_crop"] = [
                float(first_template_crop[0]),
                float(first_template_crop[1]),
            ]
    payload["player_roi_original"] = (
        [
            float(player.center[0] + roi_pre_crop_bbox[0]),
            float(player.center[1] + roi_pre_crop_bbox[1]),
        ]
        if player.center is not None
        else None
    )
    debug_paths: dict[str, str] = {}
    match_roi = roi[oy : oy + oh, ox : ox + ow]
    match_ignore_mask = ignore_mask[oy : oy + oh, ox : ox + ow]
    match_player_marker_ignore = player_marker_ignore[oy : oy + oh, ox : ox + ow]
    match_teammate_player_marker_ignore = teammate_player_marker_ignore[oy : oy + oh, ox : ox + ow]
    match_yellow_door_ignore = yellow_door_ignore[oy : oy + oh, ox : ox + ow]
    match_monster_chest_ignore = monster_chest_ignore[oy : oy + oh, ox : ox + ow]
    if save_debug:
        debug_started = time.perf_counter()
        debug_paths = save_debug_images(
            out_dir,
            roi=match_roi,
            original_roi=roi,
            segmentation=match_segmentation,
            ignore_mask=match_ignore_mask,
            player_detection=player,
            template_image=template.image,
            result=result,
            full=bool(cfg.get("save_full_debug_images", False)),
            player_marker_ignore_mask=match_player_marker_ignore,
            teammate_player_marker_ignore_mask=match_teammate_player_marker_ignore,
            yellow_door_ignore_mask=match_yellow_door_ignore,
            monster_chest_ignore_mask=match_monster_chest_ignore,
            edge_only_icon_ignore_mask=edge_only_icon_ignore[oy:oy+oh, ox:ox+ow],
            candidate_rejections=(
                semantic_bg_filter.get("conflicts", [])
                if isinstance(semantic_bg_filter, dict) else []
            ),
            candidate_background_mask=match_segmentation.known_background_mask,
            candidate_template_mask=template.map_mask,
            candidate_border_padding=int(cfg.get("candidate_border_padding", 0)),
            mask_offset=(ox, oy),
        )
        timings["debug_images_ms"] = (time.perf_counter() - debug_started) * 1000.0
    payload["edge_source"] = "hsv_v_canny"
    payload["template_edge_source"] = "hsv_v_canny"
    payload["debug_paths"] = debug_paths
    timings["total_before_result_write_ms"] = (time.perf_counter() - started_at) * 1000.0
    payload["timings"] = {key: round(value, 3) for key, value in timings.items()}
    if write_result:
        save_json(out_dir / "result.json", payload)
    if emit_console:
        print(f"saved: {out_dir}")
        print(payload)
    return payload


def run_worker() -> int:
    root = project_root()
    while True:
        try:
            raw_line = input()
        except EOFError:
            return 0
        try:
            request = json.loads(raw_line)
            operation = str(request.get("operation", "localize"))
            if operation == "shutdown":
                print(json.dumps({"ok": True, "shutdown": True}, ensure_ascii=False), flush=True)
                return 0
            if operation == "warmup":
                config_path = resolve_path(root, str(request.get("config", "config.yaml")))
                preload_opencv_dnn(load_yaml(config_path))
                print(json.dumps({"ok": True, "warmed": True}, ensure_ascii=False), flush=True)
                continue
            if operation != "localize":
                raise ValueError(f"unsupported operation: {operation}")

            def publish_progress(progress_result: dict) -> None:
                phase = str(progress_result.get("result_phase", "structure")).strip() or "structure"
                print(
                    json.dumps(
                        {"ok": True, "phase": phase, "result": progress_result},
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                if phase == "aligned" and bool(request.get("wait_for_alignment_visible_ack", False)):
                    acknowledgement = json.loads(input())
                    if str(acknowledgement.get("operation", "")) != "alignment_visible":
                        raise ValueError("expected alignment_visible acknowledgement before player detection")

            config_data = request.get("config_data")
            image_spec = request.get("image_shared_memory")
            image_memory = None
            try:
                image_data = None
                if isinstance(image_spec, dict):
                    shape = tuple(int(value) for value in image_spec["shape"])
                    dtype = np.dtype(str(image_spec["dtype"]))
                    expected_nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
                    if expected_nbytes != int(image_spec["nbytes"]):
                        raise ValueError("shared image byte size does not match shape and dtype")
                    image_memory = shared_memory.SharedMemory(name=str(image_spec["name"]))
                    if image_memory.size < expected_nbytes:
                        raise ValueError("shared image memory is smaller than requested image")
                    image_data = np.ndarray(shape, dtype=dtype, buffer=image_memory.buf)
                result = localize_image(
                    str(request.get("config", "config.yaml")),
                    str(request.get("image", "")),
                    str(request["map_id"]),
                    config_data=config_data if isinstance(config_data, dict) else None,
                    image_data=image_data,
                    write_result=bool(request.get("write_result", True)),
                    emit_console=False,
                    progress_callback=publish_progress,
                )
            finally:
                if image_memory is not None:
                    image_memory.close()
            print(json.dumps({"ok": True, "phase": "complete", "result": result}, ensure_ascii=False), flush=True)
        except Exception as exc:
            print(
                json.dumps({"ok": False, "error": str(exc), "traceback": traceback.format_exc()}, ensure_ascii=False),
                flush=True,
            )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="对单张游戏地图截图进行定位。")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--image")
    parser.add_argument("--map-id")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        return run_worker()
    if not args.image or not args.map_id:
        parser.error("--image and --map-id are required unless --worker is used")
    localize_image(args.config, args.image, args.map_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
