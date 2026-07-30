from __future__ import annotations

from copy import deepcopy

import numpy as np

from src.color_segmenter import SegmentationResult
from src.masked_matcher import match_single_frame
from src.realtime_tracker import RealtimeTrackerSession

from test_localize_array import _template


def _payload(
    position=(20, 30),
    scale=0.7,
    *,
    score=0.8,
    gap=0.2,
    visible=500,
    bbox=(1, 2, 100, 80),
) -> dict:
    return {
        "best_position": position,
        "best_scale": scale,
        "match_score": score,
        "confidence": gap,
        "visible_pixels": visible,
        "observation_bbox": list(bbox),
        "template_crop_offset": [3, 4],
    }


def _config() -> dict:
    return {
        "fixed_scale": 0.67,
        "scale_min": 0.5,
        "scale_max": 0.9,
        "scale_step": 0.1,
        "realtime_tracking": {
            "min_visible_pixels": 20,
            "min_score": 0.4,
            "min_score_gap": 0.05,
            "position_radius": 25,
            "scale_radius": 0.04,
            "scale_step": 0.02,
            "max_position_jump": 80,
            "max_scale_jump_ratio": 0.2,
        },
    }


def test_first_frame_is_global_then_confident_frame_uses_local_hint() -> None:
    calls = []

    def fake(cfg, frame, map_id, **kwargs):
        calls.append(kwargs)
        return _payload(position=(20 + len(calls), 30), scale=0.7)

    session = RealtimeTrackerSession(_config(), "map_01_1st", template=_template(), localize_fn=fake)

    first = session.track(np.zeros((10, 10, 3), dtype=np.uint8))
    second = session.track(np.zeros((10, 10, 3), dtype=np.uint8))

    assert first.status == "acquired"
    assert second.status == "tracked"
    assert calls[0]["search_window"] is None
    assert min(calls[0]["scale_candidates"]) == 0.5
    assert max(calls[0]["scale_candidates"]) == 0.9
    assert calls[1]["search_window"] == (-4, 5, 51, 51)
    np.testing.assert_allclose(calls[1]["scale_candidates"], [0.66, 0.68, 0.70, 0.72, 0.74])


def test_first_frame_uses_full_template_anchor_instead_of_global_search() -> None:
    calls = []

    def fake(cfg, frame, map_id, **kwargs):
        calls.append(kwargs)
        return {
            **_payload(position=(20, 30), scale=0.7),
            "search_anchor_position": [20, 30],
        }

    session = RealtimeTrackerSession(
        _config(),
        "map_01_1st",
        template=_template(),
        localize_fn=fake,
    )
    result = session.track(
        np.zeros((10, 10, 3), dtype=np.uint8),
        search_mode="micro",
        hint_override={
            "position": [20, 30],
            "scale": 0.7,
            "position_radius": 50,
            "scale_radius": 0.03,
            "scale_step": 0.01,
            "template_from_screen": [[0.7, 0.0, -10], [0.0, 0.7, -20]],
            "screen_origin": [800, 240],
        },
    )

    assert result.status == "acquired"
    assert calls[0]["search_window"] is None
    assert calls[0]["search_anchor"]["screen_origin"] == [800, 240]
    np.testing.assert_allclose(
        calls[0]["scale_candidates"],
        [0.67, 0.68, 0.69, 0.70, 0.71, 0.72, 0.73],
    )


def test_locked_scale_uses_one_candidate_for_global_and_local_search() -> None:
    calls = []

    def fake(cfg, frame, map_id, **kwargs):
        calls.append(kwargs)
        return _payload(position=(20, 30), scale=0.7)

    session = RealtimeTrackerSession(
        _config(),
        "map_01_1st",
        template=_template(),
        localize_fn=fake,
    )

    first = session.track(
        np.zeros((10, 10, 3), dtype=np.uint8),
        search_mode="global",
        hint_override={"locked_scale": 0.7},
    )
    second = session.track(
        np.zeros((10, 10, 3), dtype=np.uint8),
        search_mode="micro",
        hint_override={"locked_scale": 0.7},
    )

    assert first.status == "acquired"
    assert second.status == "tracked"
    assert calls[0]["scale_candidates"] == [0.7]
    assert calls[0]["search_window"] is None
    assert calls[1]["scale_candidates"] == [0.7]
    assert calls[1]["search_window"] == (-5, 5, 51, 51)


def test_small_motion_tracks_and_large_jump_requests_global_reacquire() -> None:
    values = iter([_payload(), _payload(position=(25, 35)), _payload(position=(300, 350))])
    session = RealtimeTrackerSession(
        _config(),
        "map_01_1st",
        template=_template(),
        localize_fn=lambda *_args, **_kwargs: next(values),
    )

    assert session.track(np.zeros((1, 1, 3), dtype=np.uint8)).status == "acquired"
    assert session.track(np.zeros((1, 1, 3), dtype=np.uint8)).status == "tracked"
    rejected = session.track(np.zeros((1, 1, 3), dtype=np.uint8))

    assert rejected.status == "lost"
    assert rejected.position is None
    assert session.last_result.position == (25.0, 35.0)
    assert session.needs_global


def test_low_quality_does_not_replace_last_confident_result() -> None:
    values = iter([_payload(), _payload(position=(22, 31), score=0.2)])
    session = RealtimeTrackerSession(
        _config(),
        "map_01_1st",
        template=_template(),
        localize_fn=lambda *_args, **_kwargs: next(values),
    )

    good = session.track(np.zeros((1, 1, 3), dtype=np.uint8))
    bad = session.track(np.zeros((1, 1, 3), dtype=np.uint8))

    assert bad.status == "lost"
    assert session.last_result == good


def test_insufficient_structure_is_not_visible() -> None:
    session = RealtimeTrackerSession(
        _config(),
        "map_01_1st",
        template=_template(),
        localize_fn=lambda *_args, **_kwargs: _payload(visible=5),
    )

    result = session.track(np.zeros((1, 1, 3), dtype=np.uint8))

    assert result.status == "not_visible"
    assert result.visible_pixels == 5


def test_reset_for_new_map_clears_tracking_state() -> None:
    session = RealtimeTrackerSession(
        _config(),
        "map_01_1st",
        template=_template(),
        localize_fn=lambda *_args, **_kwargs: _payload(),
    )
    session.track(np.zeros((1, 1, 3), dtype=np.uint8))

    session.reset("map_02_1st", template=_template("map_02_1st"))

    assert session.map_id == "map_02_1st"
    assert session.last_result is None
    assert session.needs_global


def test_session_does_not_mutate_fixed_scale_or_caller_config() -> None:
    config = _config()
    original = deepcopy(config)
    session = RealtimeTrackerSession(
        config,
        "map_01_1st",
        template=_template(),
        localize_fn=lambda *_args, **_kwargs: _payload(),
    )
    session.track(np.zeros((1, 1, 3), dtype=np.uint8))

    assert config == original
    assert session.config.get("fixed_scale") is None


def test_matcher_accepts_explicit_scales_and_spatial_window(monkeypatch) -> None:
    response = np.zeros((10, 10), dtype=np.float32)
    response[5, 5] = 0.85
    scales_seen = []

    def fake_seed(_template, observation, scale, **_kwargs):
        scales_seen.append(scale)
        return response.copy(), {
            "corridor": response.copy(),
            "room": response.copy(),
            "stairs": None,
            "scaled_map": observation.map_mask,
            "_origin": (10, 10),
        }

    monkeypatch.setattr("src.masked_matcher._candidate_seed_response", fake_seed)
    monkeypatch.setattr("src.masked_matcher.chamfer_score", lambda *_args: 0.5)
    mask = np.full((4, 4), 255, dtype=np.uint8)
    zeros = np.zeros_like(mask)
    observation = SegmentationResult(mask, mask, mask, zeros, zeros, zeros, mask)

    result = match_single_frame(
        template=_template(),
        observation=observation,
        cfg={"top_k": 2, "confidence_threshold": 0.0},
        player_roi=None,
        scale_candidates=[0.8, 1.0],
        search_window=(10, 10, 10, 10),
    )

    np.testing.assert_allclose(scales_seen, [0.8, 1.0])
    assert result.best_position == (15, 15)
