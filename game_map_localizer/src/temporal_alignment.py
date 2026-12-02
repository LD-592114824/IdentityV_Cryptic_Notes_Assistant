"""Reference-ROI temporal prediction and CV-score-only local acceptance."""
from __future__ import annotations

import time
from typing import Callable

import numpy as np



def reference_translation(position, scale, observation_origin, template_offset):
    return [float(template_offset[i]) + float(position[i]) - scale * float(observation_origin[i]) for i in range(2)]


def frame_time(cfg):
    value = float(cfg.get("temporal_alignment_frame_time", time.monotonic()))
    return value if np.isfinite(value) else time.monotonic()


def temporal_candidate(*, state, current_edge, map_id, fixed_scale, cfg,
                       observation_origin, template_offset, estimate: Callable, source_roi_size=None):
    if not cfg.get("temporal_alignment_enabled", True) or not state or fixed_scale is None:
        return None
    size = list(source_roi_size) if source_roi_size is not None else [current_edge.shape[1], current_edge.shape[0]]
    if state.get("map_id") != map_id or state.get("source_roi_size") != size:
        return None
    origin = state.get("reference_translation")
    if origin is None or len(origin) != 2 or not np.isfinite(origin).all():
        return None
    if abs(float(state["best_scale"]) - fixed_scale) > float(cfg.get("temporal_alignment_max_scale_delta", .015)):
        return None
    age = frame_time(cfg) - float(state.get("timestamp", -np.inf))
    if not 0 <= age <= float(cfg.get("temporal_alignment_max_age_seconds", 60)):
        return None
    if cfg.get("temporal_alignment_strategy", "phase") == "simple":
        predicted = [origin[i] - float(template_offset[i]) + fixed_scale * float(observation_origin[i]) for i in range(2)]
        radius = max(4, int(cfg.get("temporal_alignment_simple_radius_px", 120)))
        return dict(predicted_top_left=predicted, radius_px=radius), dict(
            temporal_alignment_attempted=True, temporal_alignment_prediction_mode="fixed_previous",
            temporal_alignment_predicted_top_left=predicted, temporal_alignment_radius_px=radius,
            temporal_alignment_history_age_seconds=age)
    previous_edge = state.get("edge_canvas")
    # Predict camera motion over the reference canvas; 30/60px is the search
    # uncertainty around that prediction, not a cap on actual camera movement.
    shift_limit = min(float(cfg.get("temporal_alignment_max_shift_px", 600)), .45 * min(current_edge.shape))
    shift = estimate(previous_edge, current_edge, max_shift_px=shift_limit) if isinstance(previous_edge, np.ndarray) else None
    reliable = shift is not None and shift[2] >= float(cfg.get("temporal_alignment_min_phase_response", .08))
    dx, dy = shift[:2] if reliable else (0., 0.)
    predicted_t = [origin[0] - fixed_scale * dx, origin[1] - fixed_scale * dy]
    predicted = [predicted_t[i] - float(template_offset[i]) + fixed_scale * float(observation_origin[i]) for i in range(2)]
    radius = max(2, int(cfg.get("temporal_alignment_search_radius_px" if reliable else "temporal_alignment_weak_search_radius_px", 30 if reliable else 60)))
    window = dict(predicted_top_left=predicted, radius_px=radius)
    diagnostics = dict(temporal_alignment_attempted=True, temporal_alignment_dx=float(dx), temporal_alignment_dy=float(dy),
                       temporal_alignment_phase_response=float(shift[2]) if shift else None,
                       temporal_alignment_prediction_mode="phase" if reliable else "previous_transform",
                       temporal_alignment_predicted_top_left=predicted, temporal_alignment_radius_px=radius,
                       temporal_alignment_history_age_seconds=age)
    return window, diagnostics


def simple_rejection_reason(result, cfg, window=None):
    """Cheap score/ambiguity/border gate; no extra image comparisons."""
    if result.best_position is None or not result.top_k_candidates:
        return "no_candidate"
    score = float(result.top_k_candidates[0].score)
    if score < .75:
        return "low_score"
    if len(result.top_k_candidates) >= 2:
        if result.confidence < float(cfg.get("temporal_alignment_min_confidence", .08)):
            return "ambiguous_candidates"
    if window is not None:
        if any(abs(float(result.best_position[i])-window['predicted_top_left'][i]) >= window['radius_px']-3 for i in range(2)):
            return "window_border"
    return None


def score_rejection_reason(result, cfg, window=None, *, minimum_score=None):
    """Use existing CV scores and the search boundary; never rescore images."""
    if result.best_position is None or result.best_scale is None or not result.top_k_candidates:
        return "no_candidate"
    score = float(result.top_k_candidates[0].score)
    if not np.isfinite([score, result.best_scale, *result.best_position, result.confidence]).all():
        return "invalid_candidate"
    threshold = float(cfg.get("temporal_alignment_min_score", .45)) if minimum_score is None else float(minimum_score)
    if score < threshold:
        return "low_score"
    if len(result.top_k_candidates) >= 2:
        if result.confidence < float(cfg.get("temporal_alignment_min_confidence", .08)):
            return "ambiguous_candidates"
    elif score < float(cfg.get("temporal_alignment_single_candidate_min_score", .70)):
        # The raw margin of a unique local peak remains unknown, not score-0.
        return "single_candidate_low_score"
    if window is not None:
        radius = float(window["radius_px"])
        center = window["predicted_top_left"]
        margin = float(cfg.get("temporal_alignment_border_margin_px", 3))
        if any(abs(float(result.best_position[i])-center[i]) >= radius-margin for i in range(2)):
            return "window_border"
    return None
