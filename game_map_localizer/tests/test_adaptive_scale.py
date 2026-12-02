import cv2
import numpy as np
import pytest

from localize_frame import (
    _adaptive_fallback_reason,
    _adaptive_scale_refine_config,
    _configured_roi_to_template_affine,
    _cropped_observation_affine,
    _debug_images_enabled,
    _early_structure_overlay_enabled,
    _scale_hypotheses,
    _shortlist_preview_is_stable,
)
from src.masked_matcher import LocalizationResult, MatchCandidate


def _candidate(scale: float, score: float = 0.8, top_left: tuple[int, int] = (10, 20)) -> MatchCandidate:
    return MatchCandidate(
        top_left=top_left,
        scale=scale,
        score=score,
        corridor_score=score,
        room_score=score,
        edge_score=score,
        stair_score=0.0,
    )


def _result(*candidates: MatchCandidate) -> LocalizationResult:
    best = candidates[0] if candidates else None
    return LocalizationResult(
        map_id="map_01_1st",
        best_position=best.top_left if best else None,
        best_scale=best.scale if best else None,
        confidence=0.2,
        low_confidence=False,
        top_k_candidates=list(candidates),
        player_roi=None,
        player_position_in_template=None,
    )


def test_adaptive_scale_refine_config_builds_fine_window() -> None:
    cfg = {
        "scale_min": 0.70,
        "scale_max": 1.05,
        "scale_step": 0.02,
        "adaptive_scale_refine_enabled": True,
        "adaptive_scale_refine_relative_radius": 0.025,
        "adaptive_scale_refine_step": 0.002,
    }
    refined = _adaptive_scale_refine_config(cfg, 0.84)
    assert refined is not None
    assert abs(refined["scale_min"] - 0.819) < 1e-9
    assert abs(refined["scale_max"] - 0.861) < 1e-9
    assert refined["scale_step"] == 0.002
    assert refined["adaptive_scale_refine_enabled"] is False


def test_adaptive_scale_refine_is_disabled_for_cached_fixed_scale() -> None:
    cfg = {
        "fixed_scale": 0.8347,
        "adaptive_scale_refine_enabled": True,
    }
    assert _adaptive_scale_refine_config(cfg, 0.8347) is None


def test_debug_images_are_opt_in_for_normal_user_runs() -> None:
    assert _debug_images_enabled({}) is False
    assert _debug_images_enabled({"save_debug_images": True}) is True
    assert _debug_images_enabled({"save_full_debug_images": True}) is True


def test_early_structure_overlay_only_runs_for_unconstrained_fixed_scale() -> None:
    assert _early_structure_overlay_enabled(
        {"early_structure_overlay_enabled": True, "fixed_scale": 0.83}
    ) is True
    assert _early_structure_overlay_enabled(
        {"early_structure_overlay_enabled": True, "fixed_scale": 0.83, "allowed_player_template_points": [[1, 2]]}
    ) is False
    assert _early_structure_overlay_enabled(
        {"early_structure_overlay_enabled": True, "scale_min": 0.7, "scale_max": 0.9}
    ) is False


def test_early_structure_overlay_can_ignore_player_priors_for_known_scale() -> None:
    assert _early_structure_overlay_enabled(
        {
            "early_structure_overlay_enabled": True,
            "fixed_scale": 0.625,
            "allowed_player_template_points": [[100.0, 200.0]],
            "early_structure_overlay_ignore_player_priors": True,
        }
    ) is True


def test_scale_hypotheses_preserve_rank_and_remove_duplicates() -> None:
    result = _result(_candidate(0.82), _candidate(0.82), _candidate(0.84), _candidate(0.86))
    assert _scale_hypotheses(result, 2) == [0.82, 0.84]


def test_roi_affine_is_rescaled_from_current_roi_to_calibration_size() -> None:
    mapping = _configured_roi_to_template_affine(
        {
            "roi_to_template_affine_runtime_enabled": True,
            "roi_to_template_affine": [[2.0, 0.0, 10.0], [0.0, 3.0, 20.0]],
            "roi_to_template_affine_source_size": [200, 300],
        },
        (100, 150),
    )
    assert mapping is not None
    matrix, effective_size, calibration_size = mapping

    assert effective_size == (100, 150)
    assert calibration_size == (200, 300)
    actual = cv2.transform(np.float32([[[4.0, 5.0]]]), matrix)[0, 0]
    assert actual == pytest.approx((26.0, 50.0))


def test_roi_affine_is_disabled_by_default_for_scale_only_runtime() -> None:
    mapping = _configured_roi_to_template_affine(
        {
            "roi_to_template_affine": [[2.0, 0.0, 10.0], [0.0, 3.0, 20.0]],
            "roi_to_template_affine_source_size": [200, 300],
        },
        (100, 150),
    )
    assert mapping is None


def test_cropped_observation_affine_applies_observation_and_template_offsets() -> None:
    matrix = _cropped_observation_affine(
        np.float32([[1.5, 0.0, 30.0], [0.0, 2.0, 40.0]]),
        (10.0, 20.0),
        (5.0, 7.0),
    )

    mapped = cv2.transform(np.float32([[[2.0, 3.0]]]), matrix)[0, 0]
    assert mapped == pytest.approx((43.0, 79.0))


def test_adaptive_wide_fallback_triggers_at_fast_window_boundary() -> None:
    cfg = {
        "adaptive_scale_wide_fallback_enabled": True,
        "adaptive_scale_wide_fallback_min_score": 0.30,
        "adaptive_scale_wide_fallback_boundary_steps": 0.75,
        "scale_min": 0.80,
        "scale_max": 0.90,
        "scale_step": 0.03,
    }
    assert _adaptive_fallback_reason(_result(_candidate(0.81)), cfg) == "lower_boundary"
    assert _adaptive_fallback_reason(_result(_candidate(0.85)), cfg) is None


def test_adaptive_wide_fallback_triggers_for_missing_or_weak_result() -> None:
    cfg = {
        "adaptive_scale_wide_fallback_enabled": True,
        "adaptive_scale_wide_fallback_min_score": 0.30,
        "scale_min": 0.80,
        "scale_max": 0.90,
        "scale_step": 0.03,
    }
    assert _adaptive_fallback_reason(_result(), cfg) == "no_location"
    assert _adaptive_fallback_reason(_result(_candidate(0.85, 0.20)), cfg) == "low_score"


def test_shortlist_preview_requires_spatial_and_scale_consensus() -> None:
    cfg = {
        "early_shortlist_overlay_enabled": True,
        "early_shortlist_overlay_min_score": 0.30,
        "early_shortlist_overlay_consensus_count": 4,
        "early_shortlist_overlay_max_position_span_px": 6.0,
        "early_shortlist_overlay_max_relative_scale_span": 0.04,
    }
    stable = _result(
        _candidate(0.82, top_left=(100, 200)),
        _candidate(0.84, top_left=(102, 201)),
        _candidate(0.83, top_left=(104, 203)),
        _candidate(0.81, top_left=(101, 202)),
    )
    unstable = _result(
        _candidate(0.82, top_left=(100, 200)),
        _candidate(0.84, top_left=(130, 240)),
        _candidate(0.83, top_left=(104, 203)),
        _candidate(0.81, top_left=(101, 202)),
    )
    assert _shortlist_preview_is_stable(stable, cfg) is True
    assert _shortlist_preview_is_stable(unstable, cfg) is False
