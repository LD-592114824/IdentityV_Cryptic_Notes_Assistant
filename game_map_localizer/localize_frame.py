from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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

from src.color_segmenter import SegmentationResult
from src.color_segmenter import add_known_background_evidence, segment_map, semantic_component_counts
from src.coordinate_mapper import map_roi_point_to_template
from src.icon_detector import detect_player_icon, preload_opencv_dnn
from src.ignore_regions import build_static_ignore_mask
from src.masked_matcher import LocalizationResult, match_single_frame
from src.per_layout_scales import fixed_scale_for_map
from src.roi_extractor import component_content_bbox, extract_map_roi
from src.template_preprocessor import load_processed_template
from src.template_preprocessor import ProcessedTemplate
from src.utils import ensure_dir, imread_unicode, load_yaml, project_root, resolve_path, save_json, timestamp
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


def _crop_segmentation(segmentation: SegmentationResult, bbox: tuple[int, int, int, int]) -> SegmentationResult:
    x, y, w, h = bbox
    region = np.s_[y : y + h, x : x + w]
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
    )


def _structure_constraint_anchor(
    observation_bbox: tuple[int, int, int, int],
    cfg: dict,
) -> tuple[float, float] | None:
    if not cfg.get("allowed_player_template_points"):
        return None
    _x, _y, width, height = observation_bbox
    return (float(width) / 2.0, float(height) / 2.0)


def _apply_sparse_structure_constraint(cfg: dict, component_counts: dict[str, int]) -> dict:
    """Keep a requested transition constraint only for sparse observations."""
    maximum_value = cfg.get("allowed_player_constraint_semantic_component_max")
    if maximum_value is None:
        return {"requested": False, "applied": bool(cfg.get("allowed_player_template_points"))}

    maximum = max(0, int(maximum_value))
    total = int(component_counts.get("total_components", 0))
    applied = bool(cfg.get("allowed_player_template_points")) and total <= maximum
    if applied:
        constrained_top_k = cfg.get("allowed_player_constraint_top_k")
        if constrained_top_k is not None:
            cfg["top_k"] = max(int(cfg.get("top_k", 1)), int(constrained_top_k))
    else:
        cfg.pop("allowed_player_template_points", None)
        cfg.pop("allowed_player_template_radius", None)
    return {
        "requested": True,
        "applied": applied,
        "maximum_components": maximum,
        "total_components": total,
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


def _early_structure_overlay_enabled(cfg: dict) -> bool:
    """Allow cached fixed-scale structure previews before player detection."""
    return (
        bool(cfg.get("early_structure_overlay_enabled", False))
        and cfg.get("fixed_scale") is not None
        and (
            not cfg.get("allowed_player_template_points")
            or bool(cfg.get("early_structure_overlay_ignore_player_priors", False))
        )
    )


def _best_score(result: LocalizationResult) -> float:
    if not result.top_k_candidates:
        return 0.0
    return float(result.top_k_candidates[0].score)


def _fast_coarse_config(cfg: dict) -> dict:
    coarse = dict(cfg)
    coarse["top_k"] = max(1, int(cfg.get("adaptive_scale_coarse_fast_top_k", 4)))
    coarse["candidate_pool_size"] = max(
        coarse["top_k"],
        int(cfg.get("adaptive_scale_coarse_fast_candidate_pool_size", 16)),
    )
    coarse["geometric_review_enabled"] = False
    return coarse


def _fast_fine_config(cfg: dict) -> dict:
    fine = dict(cfg)
    if cfg.get("fixed_scale") is not None and bool(cfg.get("semantic_cv_fast_fixed_scale_mode", False)):
        # A known scale has no scale shortlist to review.  Keep one best
        # structural candidate and avoid allocating/iterating a large pool.
        fine["top_k"] = 1
        fine["candidate_pool_size"] = 4
        fine["candidate_border_padding"] = 0
        fine["geometric_review_enabled"] = False
    else:
        fine["top_k"] = max(4, int(cfg.get("adaptive_scale_fine_fast_top_k", 8)))
        fine["candidate_pool_size"] = max(
            fine["top_k"],
            int(cfg.get("adaptive_scale_fine_fast_candidate_pool_size", 16)),
        )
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
    coarse_cfg = _fast_fine_config(cfg) if fixed_fast_requested else (_fast_coarse_config(cfg) if adaptive_requested else cfg)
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


def _map_detected_players(player_detection, result, obs_bbox: tuple[int, int, int, int], template) -> list[dict]:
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
        if result.best_position is not None and result.best_scale is not None:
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
) -> dict:
    started_at = time.perf_counter()
    timings: dict[str, float] = {}
    root = project_root()
    cfg = dict(config_data) if config_data is not None else load_yaml(resolve_path(root, config_path))
    _configure_opencv_threads(cfg)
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
    roi, roi_rect = extract_map_roi(screenshot, cfg)
    static_ignore_mask = build_static_ignore_mask(roi.shape, cfg)
    padding = int(cfg.get("preprocess", {}).get("crop_padding", 16))
    min_area = int(cfg.get("preprocess", {}).get("min_map_area", 300))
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
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="localizer-preprocess") as executor:
        template_dir = resolve_path(root, cfg["processed_template_dir"])
        template_future = executor.submit(_load_cached_processed_template, template_dir, map_id)
        # Dynamic icon/player masks are intentionally excluded from both the
        # early and final structure paths. Static screen exclusions remain
        # active and are independent of game state.
        base_ignore_mask = static_ignore_mask
        segmentation_started = time.perf_counter()
        segmentation = segment_map(
            roi,
            cfg,
            ignore_mask=base_ignore_mask,
            infer_known_background=False,
            structure_only=early_structure_mode,
            include_stairs=float(cfg.get("stair_weight", 0.0)) > 0.0,
        )
        timings["segmentation_ms"] = (time.perf_counter() - segmentation_started) * 1000.0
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
                early_payload["roi_rect"] = list(roi_rect)
                early_payload["observation_bbox"] = [int(value) for value in early_bbox]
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
    ignore_mask = static_ignore_mask
    obs_bbox = component_content_bbox(segmentation.map_mask, padding=padding, min_area=min_area)
    ox, oy, ow, oh = obs_bbox
    match_segmentation = _crop_segmentation(segmentation, obs_bbox)
    semantic_component_review = {
        "enabled": bool(cfg.get("geometric_review_enabled", False)),
        "sparse_only": bool(cfg.get("geometric_review_sparse_semantic_only_enabled", False)),
    }
    sparse_review_requested = semantic_component_review["enabled"] and semantic_component_review["sparse_only"]
    sparse_constraint_requested = cfg.get("allowed_player_constraint_semantic_component_max") is not None
    component_counts = None
    if sparse_review_requested or sparse_constraint_requested:
        component_counts = semantic_component_counts(
            match_segmentation,
            min_area=int(cfg.get("geometric_review_semantic_component_min_area", 60)),
        )
        semantic_component_review.update(component_counts)
    if sparse_review_requested:
        assert component_counts is not None
        maximum = max(0, int(cfg.get("geometric_review_sparse_semantic_component_max", 2)))
        review_applied = component_counts["total_components"] <= maximum
        semantic_component_review["maximum_components"] = maximum
        semantic_component_review["review_applied"] = review_applied
        if review_applied:
            evidence_started = time.perf_counter()
            segmentation = add_known_background_evidence(roi, segmentation, cfg)
            match_segmentation = _crop_segmentation(segmentation, obs_bbox)
            timings["geometric_evidence_ms"] = (time.perf_counter() - evidence_started) * 1000.0
        else:
            cfg["geometric_review_enabled"] = False
    else:
        semantic_component_review["review_applied"] = semantic_component_review["enabled"]
    if sparse_constraint_requested:
        assert component_counts is not None
        constraint_state = _apply_sparse_structure_constraint(cfg, component_counts)
        semantic_component_review["structure_constraint_requested"] = constraint_state["requested"]
        semantic_component_review["structure_constraint_applied"] = constraint_state["applied"]
        semantic_component_review["structure_constraint_maximum_components"] = constraint_state["maximum_components"]
    match_player_center = _structure_constraint_anchor(obs_bbox, cfg)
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
        preview_payload["roi_rect"] = list(roi_rect)
        preview_payload["observation_bbox"] = [int(value) for value in obs_bbox]
        preview_payload["player_roi_original"] = None
        preview_payload["debug_paths"] = {}
        preview_payload["result_phase"] = "shortlist"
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
    )
    if reuse_structure:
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
        result, match_cfg, scale_search, scale_timings = _run_scale_search(
            template=template,
            observation=match_segmentation,
            cfg=cfg,
            player_roi=match_player_center,
            parallel_coarse_result=parallel_coarse_result,
            parallel_coarse_ms=parallel_coarse_ms,
            shortlist_callback=publish_shortlist_preview if progress_callback is not None else None,
        )
    timings.update(scale_timings)
    if semantic_component_review["enabled"] and semantic_component_review["sparse_only"]:
        semantic_component_review["review_applied"] = bool(result.geometric_review_applied)
        semantic_component_review["stage1_margin"] = result.geometric_review_stage1_margin
        semantic_component_review["minimum_stage1_margin_to_skip"] = float(
            cfg.get("geometric_review_skip_if_stage1_margin_at_least", 0.0)
        )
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
    payload["scale_search"] = scale_search
    payload["semantic_component_review"] = semantic_component_review
    payload["players"] = []
    payload["roi_rect"] = list(roi_rect)
    payload["observation_bbox"] = [int(v) for v in obs_bbox]
    payload["player_roi_original"] = None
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
    player = detect_player_timed()
    mapped_players = _map_detected_players(player, result, obs_bbox, template)
    payload["players"] = mapped_players
    payload["player_roi_original"] = list(player.center) if player.center is not None else None
    debug_paths: dict[str, str] = {}
    if save_debug:
        debug_started = time.perf_counter()
        match_roi = roi[oy : oy + oh, ox : ox + ow]
        match_ignore_mask = ignore_mask[oy : oy + oh, ox : ox + ow]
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
        )
        timings["debug_images_ms"] = (time.perf_counter() - debug_started) * 1000.0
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
