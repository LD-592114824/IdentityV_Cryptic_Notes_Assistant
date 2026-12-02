import cv2
import numpy as np
import pytest

from src.color_segmenter import SegmentationResult, semantic_component_counts
from src.masked_matcher import (
    ResponseBlock,
    SparseResponse,
    _candidate_seed_response,
    _chamfer_response,
    _configured_scales,
    _has_matchable_component,
    _pad_template_for_matching,
    _allowed_response_windows,
    _safe_match,
    _safe_match_in_windows,
    _scale_mask,
    _scale_masks,
    _score_at_response,
    _restrict_response_to_player_points,
    _structure_response_windows,
    _structure_support_mask,
    _top_locations,
    match_single_frame,
    match_single_frame_affine,
)
from src.template_preprocessor import ProcessedTemplate
from localize_frame import (
    _apply_sparse_structure_constraint,
    _apply_sparse_geometric_review_gate,
    _crop_segmentation,
    _fast_fine_config,
    _structure_constraint_anchor,
)


def _expected_chamfer_score(template_distance: np.ndarray, unknown_edge: np.ndarray, top_left: tuple[int, int], scale: float) -> float:
    scaled = cv2.resize(
        unknown_edge,
        (max(1, int(round(unknown_edge.shape[1] * scale))), max(1, int(round(unknown_edge.shape[0] * scale)))),
        interpolation=cv2.INTER_NEAREST,
    )
    x, y = top_left
    h, w = scaled.shape[:2]
    th, tw = template_distance.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(tw, x + w), min(th, y + h)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    sx1, sy1 = x1 - x, y1 - y
    sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)
    edge_roi = scaled[sy1:sy2, sx1:sx2] > 0
    if int(edge_roi.sum()) < 20:
        return 0.0
    distances = template_distance[y1:y2, x1:x2][edge_roi]
    mean_dist = float(np.mean(np.clip(distances, 0.0, 30.0)))
    return float(np.exp(-mean_dist / 8.0))


def test_dense_chamfer_response_matches_pointwise_score() -> None:
    template_edge = np.zeros((48, 56), dtype=np.uint8)
    cv2.rectangle(template_edge, (18, 14), (30, 26), 255, 2)
    template_distance = cv2.distanceTransform(cv2.bitwise_not(template_edge), cv2.DIST_L2, 3)

    observation_edge = np.zeros((16, 18), dtype=np.uint8)
    cv2.rectangle(observation_edge, (2, 2), (14, 13), 255, 2)
    scale = 1.0
    response = _chamfer_response(template_distance, observation_edge, scale)

    assert response is not None
    for top_left in ((0, 0), (16, 12), (25, 20)):
        expected = _expected_chamfer_score(template_distance, observation_edge, top_left, scale)
        actual = float(response[top_left[1], top_left[0]])
        assert np.isclose(actual, expected, atol=1e-5)


def test_binary_semantic_match_preserves_masked_correlation_dense_and_windowed() -> None:
    rng = np.random.default_rng(42)
    template = (rng.random((80, 100)) > 0.72).astype(np.uint8) * 255
    patch = (rng.random((15, 19)) > 0.60).astype(np.uint8) * 255
    template_float = template.astype(np.float32) / 255.0

    reference = _safe_match(
        template,
        patch,
        patch,
        template_float=template_float,
    )
    optimized = _safe_match(
        template,
        patch,
        patch,
        template_float=template_float,
        binary_semantic=True,
    )

    assert reference is not None
    assert optimized is not None
    assert np.allclose(reference, optimized, atol=2e-5)
    assert np.argmax(reference) == np.argmax(optimized)

    windows = [(3, 4, 25, 20), (50, 10, 70, 25)]
    reference_windowed = _safe_match_in_windows(
        template,
        patch,
        windows,
        patch,
        template_float=template_float,
        sparse=False,
    )
    optimized_windowed = _safe_match_in_windows(
        template,
        patch,
        windows,
        patch,
        template_float=template_float,
        sparse=False,
        binary_semantic=True,
    )

    assert reference_windowed is not None
    assert optimized_windowed is not None
    assert np.allclose(reference_windowed, optimized_windowed, atol=2e-5)


def test_batched_mask_scaling_matches_individual_resizes() -> None:
    masks = []
    for offset in range(3):
        mask = np.zeros((37, 53), dtype=np.uint8)
        mask[3 + offset : 19 + offset, 7 + offset : 31 + offset] = 255
        masks.append(mask)

    batched = _scale_masks(masks, 0.673)

    assert len(batched) == len(masks)
    for source, actual in zip(masks, batched):
        assert np.array_equal(actual, _scale_mask(source, 0.673))


def test_mask_scaling_rejects_empty_input_before_opencv_resize() -> None:
    with pytest.raises(ValueError, match="空匹配掩膜"):
        _scale_mask(np.zeros((0, 24), dtype=np.uint8), 0.673)


def test_batched_mask_scaling_rejects_empty_input_before_opencv_resize() -> None:
    with pytest.raises(ValueError, match="批量缩放空匹配掩膜"):
        _scale_masks([np.zeros((12, 18), dtype=np.uint8), np.zeros((0, 18), dtype=np.uint8)], 0.673)


def test_allowed_response_windows_use_per_point_radii() -> None:
    windows = _allowed_response_windows(
        (100, 100),
        player_roi=(0.0, 0.0),
        scale=1.0,
        allowed_points=[(10.0, 10.0), (30.0, 30.0)],
        radius=8.0,
        allowed_radii=[2.0, 5.0],
    )

    assert windows == [(8, 8, 12, 12), (25, 25, 35, 35)]


def test_allowed_response_windows_include_rectangular_regions() -> None:
    windows = _allowed_response_windows(
        (100, 100),
        player_roi=(5.0, 10.0),
        scale=1.0,
        allowed_points=[],
        radius=8.0,
        allowed_regions=[(25.0, 40.0, 20.0, 10.0), (70.0, 75.0, 12.0, 18.0)],
    )

    assert windows == [(10, 25, 30, 35), (59, 56, 71, 74)]


def test_restrict_response_uses_per_point_radii() -> None:
    response = np.ones((40, 40), dtype=np.float32)
    small = _restrict_response_to_player_points(
        response,
        player_roi=(0.0, 0.0),
        scale=1.0,
        allowed_points=[(10.0, 10.0), (30.0, 30.0)],
        radius=2.0,
        allowed_radii=[2.0, 2.0],
    )
    large = _restrict_response_to_player_points(
        response,
        player_roi=(0.0, 0.0),
        scale=1.0,
        allowed_points=[(10.0, 10.0), (30.0, 30.0)],
        radius=2.0,
        allowed_radii=[5.0, 2.0],
    )

    assert np.count_nonzero(small >= 0) < np.count_nonzero(large >= 0)


def test_restrict_response_keeps_rectangular_regions() -> None:
    response = np.ones((40, 40), dtype=np.float32)
    restricted = _restrict_response_to_player_points(
        response,
        player_roi=(5.0, 10.0),
        scale=1.0,
        allowed_points=[],
        radius=2.0,
        allowed_regions=[(25.0, 40.0, 20.0, 10.0)],
    )

    assert restricted[30, 20] == 1.0
    assert restricted[20, 20] < 0.0


def test_explicit_scale_hypotheses_override_regular_grid() -> None:
    scales = _configured_scales(
        {
            "fixed_scale": 0.99,
            "scale_min": 0.70,
            "scale_max": 0.90,
            "scale_step": 0.02,
            "scale_values": [0.84, "0.82", 0.84, -1, "bad"],
        }
    )
    assert np.allclose(scales, np.array([0.84, 0.82], dtype=np.float32))


def test_structure_constraint_anchor_uses_viewport_center_without_player_detection() -> None:
    assert _structure_constraint_anchor(
        (535, 602, 264, 153),
        {"allowed_player_template_points": [[100, 200]]},
    ) == (132.0, 76.5)
    assert _structure_constraint_anchor(
        (535, 602, 264, 153),
        {"allowed_player_template_regions": [{"center": [100, 200], "width": 40, "height": 80}]},
    ) == (132.0, 76.5)
    assert _structure_constraint_anchor(
        (535, 602, 264, 153),
        {"template_structure_response_windows_enabled": True},
    ) == (132.0, 76.5)
    assert _structure_constraint_anchor((535, 602, 264, 153), {}) is None


def test_template_structure_windows_use_viewport_center_anchor_when_available() -> None:
    corridor = np.zeros((80, 100), dtype=np.uint8)
    room = np.zeros_like(corridor)
    cv2.rectangle(corridor, (30, 20), (70, 60), 255, -1)
    template = _template_from_masks(corridor, room, map_id="nightmare_01_1st")
    cfg = {
        "template_structure_response_windows_enabled": True,
        "template_structure_response_window_padding_px": 0,
        "template_structure_response_window_tile_px": 8,
        "template_structure_response_window_max_coverage_ratio": 1.0,
    }

    _windows, diagnostics = _structure_response_windows(
        template,
        (50, 50),
        (20, 20),
        cfg,
        player_roi=(3.0, 7.0),
        scale=2.0,
    )
    _fallback_windows, fallback_diagnostics = _structure_response_windows(
        template,
        (50, 50),
        (20, 20),
        cfg,
    )

    assert diagnostics["template_structure_window_anchor_source"] == "viewport_center"
    assert diagnostics["template_structure_window_anchor"] == [6, 14]
    assert fallback_diagnostics["template_structure_window_anchor_source"] == "patch_center"
    assert fallback_diagnostics["template_structure_window_anchor"] == [10, 10]


def test_template_structure_windows_are_nightmare_only() -> None:
    corridor = np.zeros((80, 100), dtype=np.uint8)
    room = np.zeros_like(corridor)
    cv2.rectangle(corridor, (30, 20), (70, 60), 255, -1)
    template = _template_from_masks(corridor, room, map_id="map_01_1st")

    windows, diagnostics = _structure_response_windows(
        template,
        (50, 50),
        (20, 20),
        {"template_structure_response_windows_enabled": True},
    )

    assert windows is None
    assert diagnostics["template_structure_window_policy"] == "non_nightmare_disabled"
    assert diagnostics["template_structure_window_disabled_reason"] == "non_nightmare_template"


def test_nightmare_structure_support_uses_filled_bbox() -> None:
    corridor = np.zeros((40, 50), dtype=np.uint8)
    room = np.zeros_like(corridor)
    cv2.rectangle(corridor, (10, 10), (16, 16), 255, -1)
    cv2.rectangle(room, (30, 28), (34, 32), 255, -1)
    nightmare_template = _template_from_masks(corridor, room, map_id="nightmare_01_1st")
    difficulty_template = _template_from_masks(corridor, room, map_id="map_01_1st")

    nightmare_support = _structure_support_mask(nightmare_template, padding=0)
    difficulty_support = _structure_support_mask(difficulty_template, padding=0)

    assert nightmare_support[20, 24] == 255
    assert difficulty_support[20, 24] == 0
    assert nightmare_support[9, 24] == 0
    assert nightmare_support[20, 35] == 0


def test_sparse_structure_constraint_is_kept_for_at_most_two_regions() -> None:
    cfg = {
        "allowed_player_template_points": [[100, 200]],
        "allowed_player_template_radius": 75,
        "allowed_player_template_regions": [{"center": [100, 200], "width": 40, "height": 80}],
        "allowed_player_constraint_semantic_component_max": 2,
        "allowed_player_constraint_top_k": 6,
        "top_k": 1,
    }

    state = _apply_sparse_structure_constraint(cfg, {"total_components": 2})

    assert state == {
        "requested": True,
        "applied": True,
        "maximum_components": 2,
        "total_components": 2,
    }
    assert cfg["allowed_player_template_points"] == [[100, 200]]
    assert cfg["allowed_player_template_radius"] == 75
    assert cfg["allowed_player_template_regions"]
    assert cfg["top_k"] == 6


def test_sparse_structure_constraint_is_removed_for_three_regions() -> None:
    cfg = {
        "allowed_player_template_points": [[100, 200]],
        "allowed_player_template_radius": 75,
        "allowed_player_template_regions": [{"center": [100, 200], "width": 40, "height": 80}],
        "allowed_player_constraint_semantic_component_max": 2,
        "allowed_player_constraint_top_k": 6,
        "top_k": 1,
    }

    state = _apply_sparse_structure_constraint(cfg, {"total_components": 3})

    assert state["applied"] is False
    assert "allowed_player_template_points" not in cfg
    assert "allowed_player_template_radius" not in cfg
    assert "allowed_player_template_regions" not in cfg
    assert cfg["top_k"] == 1


def test_geometric_review_gate_is_enabled_for_one_component() -> None:
    cfg = {
        "geometric_review_enabled": True,
        "geometric_review_sparse_semantic_only_enabled": True,
        "geometric_review_sparse_semantic_component_max": 1,
    }

    state = _apply_sparse_geometric_review_gate(cfg, {"total_components": 1})

    assert state["review_applied"] is True
    assert state["maximum_components"] == 1
    assert state["total_components"] == 1
    assert cfg["geometric_review_enabled"] is True


def test_geometric_review_gate_is_disabled_for_two_components() -> None:
    cfg = {
        "geometric_review_enabled": True,
        "geometric_review_sparse_semantic_only_enabled": True,
        "geometric_review_sparse_semantic_component_max": 1,
    }

    state = _apply_sparse_geometric_review_gate(cfg, {"total_components": 2})

    assert state["review_applied"] is False
    assert state["maximum_components"] == 1
    assert state["total_components"] == 2
    assert cfg["geometric_review_enabled"] is False


def test_fixed_scale_fast_config_can_preserve_final_geometric_review() -> None:
    cfg = {
        "fixed_scale": 1.0,
        "semantic_cv_fast_fixed_scale_mode": True,
        "geometric_review_enabled": True,
    }

    preview_cfg = _fast_fine_config(cfg)
    final_cfg = _fast_fine_config(cfg, preserve_geometric_review=True)

    assert preview_cfg["geometric_review_enabled"] is False
    assert final_cfg["geometric_review_enabled"] is True
    assert final_cfg["top_k"] == 1
    assert final_cfg["candidate_pool_size"] == 4


def test_search_padding_preserves_template_coordinate_metadata() -> None:
    mask = np.zeros((12, 16), dtype=np.uint8)
    template = ProcessedTemplate(
        map_id="map_01_1st",
        image=np.zeros((12, 16, 3), dtype=np.uint8),
        corridor_mask=mask.copy(),
        room_mask=mask.copy(),
        map_mask=mask.copy(),
        edge_mask=mask.copy(),
        stair_mask=mask.copy(),
        distance_transform=np.zeros_like(mask, dtype=np.float32),
        crop_offset=(50, 70),
        raw_path="template.png",
    )

    padded = _pad_template_for_matching(template, 8)

    assert padded.image.shape[:2] == (28, 32)
    assert padded.map_mask.shape == (28, 32)
    assert padded.crop_offset == template.crop_offset
    assert padded.raw_path == template.raw_path


def test_affine_match_uses_calibrated_mapping_without_scale_search() -> None:
    template_corridor = np.zeros((80, 90), dtype=np.uint8)
    template_room = np.zeros_like(template_corridor)
    template_corridor[24:54, 30:62] = 255
    observation_corridor = np.zeros((50, 60), dtype=np.uint8)
    observation_room = np.zeros_like(observation_corridor)
    observation_corridor[8:38, 10:42] = 255
    template = _template_from_masks(template_corridor, template_room, map_id="nightmare_19_b1")
    observation = _observation(observation_corridor, observation_room)

    result = match_single_frame_affine(
        template=template,
        observation=observation,
        cfg={"corridor_weight": 0.3, "room_weight": 0.3, "edge_weight": 0.4, "geometric_review_enabled": False},
        affine_matrix=np.float32([[1.0, 0.0, 20.0], [0.0, 1.0, 16.0]]),
        player_roi=(26.0, 23.0),
    )

    assert result.best_position == (0, 0)
    assert result.best_scale == 1.0
    assert result.match_diagnostics["mapping_mode"] == "affine"
    assert result.match_diagnostics["scale_search_bypassed"] is True
    assert result.top_k_candidates[0].corridor_score > 0.99
    assert result.player_position_in_template_crop == pytest.approx((46.0, 39.0))


def _template_from_masks(corridor: np.ndarray, room: np.ndarray, map_id: str = "map_01_1st") -> ProcessedTemplate:
    edge = cv2.Canny(cv2.bitwise_or(corridor, room), 40, 120)
    return ProcessedTemplate(
        map_id=map_id,
        image=np.zeros((*corridor.shape, 3), dtype=np.uint8),
        corridor_mask=corridor,
        room_mask=room,
        map_mask=cv2.bitwise_or(corridor, room),
        edge_mask=edge,
        stair_mask=np.zeros_like(corridor),
        distance_transform=cv2.distanceTransform(cv2.bitwise_not(edge), cv2.DIST_L2, 3),
        crop_offset=(0, 0),
        raw_path="template.png",
    )


def _observation(corridor: np.ndarray, room: np.ndarray) -> SegmentationResult:
    map_mask = cv2.bitwise_or(corridor, room)
    edge = cv2.Canny(map_mask, 40, 120)
    valid = np.full(corridor.shape, 255, dtype=np.uint8)
    return SegmentationResult(
        corridor_mask=corridor,
        room_mask=room,
        map_mask=map_mask,
        edge_mask=edge,
        stair_mask=np.zeros_like(corridor),
        visible_mask=valid,
        valid_mask=valid,
        unknown_mask=np.zeros_like(corridor),
        ignore_mask=np.zeros_like(corridor),
    )


def test_semantic_component_counts_counts_regions_not_color_types() -> None:
    corridor = np.zeros((80, 100), dtype=np.uint8)
    room = np.zeros_like(corridor)
    cv2.rectangle(room, (4, 8), (19, 23), 255, -1)
    cv2.rectangle(room, (38, 8), (53, 23), 255, -1)
    cv2.rectangle(corridor, (70, 30), (90, 39), 255, -1)
    cv2.rectangle(corridor, (1, 60), (5, 64), 255, -1)

    counts = semantic_component_counts(_observation(corridor, room), min_area=60)

    assert counts == {
        "room_components": 2,
        "corridor_components": 1,
        "total_components": 3,
        "min_component_area": 60,
    }


def test_matchable_component_is_checked_before_scaling() -> None:
    small = np.zeros((24, 28), dtype=np.uint8)
    cv2.rectangle(small, (4, 8), (8, 12), 255, -1)
    large = np.zeros((24, 28), dtype=np.uint8)
    cv2.rectangle(large, (2, 3), (18, 16), 255, -1)

    assert not _has_matchable_component(small, 200)
    assert _has_matchable_component(large, 200)


def test_small_semantic_island_is_not_matched_after_scaling() -> None:
    corridor = np.zeros((24, 28), dtype=np.uint8)
    cv2.rectangle(corridor, (4, 8), (8, 12), 255, -1)
    room = np.zeros_like(corridor)
    cv2.rectangle(room, (2, 3), (18, 16), 255, -1)
    observation = _observation(corridor, room)
    template_room = np.zeros((80, 100), dtype=np.uint8)
    template_room[20 : 20 + room.shape[0], 30 : 30 + room.shape[1]] = room
    template = _template_from_masks(
        np.zeros((80, 100), dtype=np.uint8),
        template_room,
    )

    result = match_single_frame(
        template=template,
        observation=observation,
        cfg={
            "fixed_scale": 3.0,
            "top_k": 1,
            "candidate_pool_size": 2,
            "corridor_weight": 0.45,
            "room_weight": 0.30,
            "edge_weight": 0.20,
            "stair_weight": 0.0,
            "semantic_match_min_component_area": 200,
        },
        player_roi=None,
    )

    assert result.top_k_candidates
    assert result.top_k_candidates[0].corridor_score == 0.0


def test_cropped_segmentation_uses_read_only_views_instead_of_copies() -> None:
    corridor = np.zeros((80, 100), dtype=np.uint8)
    room = np.zeros_like(corridor)
    observation = _observation(corridor, room)

    cropped = _crop_segmentation(observation, (10, 12, 40, 30))

    for field in ("corridor_mask", "room_mask", "map_mask", "edge_mask", "stair_mask", "visible_mask"):
        assert np.shares_memory(getattr(cropped, field), getattr(observation, field)), field


def test_cropped_segmentation_rejects_empty_bbox() -> None:
    mask = np.zeros((80, 100), dtype=np.uint8)
    observation = _observation(mask, mask)

    with pytest.raises(ValueError, match="bbox 为空"):
        _crop_segmentation(observation, (10, 12, 0, 30))


def test_missing_room_does_not_transfer_weight_to_corridor() -> None:
    corridor = np.zeros((24, 28), dtype=np.uint8)
    cv2.rectangle(corridor, (4, 9), (23, 15), 255, -1)
    observation = _observation(corridor, np.zeros_like(corridor))
    template_corridor = np.zeros((48, 56), dtype=np.uint8)
    template_corridor[12:36, 14:42] = corridor
    template = _template_from_masks(template_corridor, np.zeros_like(template_corridor))
    result = match_single_frame(
        template=template,
        observation=observation,
        cfg={
            "fixed_scale": 1.0,
            "top_k": 2,
            "candidate_pool_size": 4,
            "corridor_weight": 0.45,
            "room_weight": 0.30,
            "edge_weight": 0.0,
            "stair_weight": 0.0,
        },
        player_roi=None,
    )

    assert result.top_k_candidates
    # Fixed normalization denominator is 0.45 + 0.30, even though room is absent.
    assert result.top_k_candidates[0].score <= 0.45 / 0.75 + 1e-5


def test_parallel_match_channels_are_identical_to_sequential_channels() -> None:
    corridor = np.zeros((34, 42), dtype=np.uint8)
    room = np.zeros_like(corridor)
    cv2.rectangle(corridor, (3, 14), (38, 20), 255, -1)
    cv2.rectangle(room, (7, 5), (18, 13), 255, -1)
    observation = _observation(corridor, room)
    template_corridor = np.zeros((70, 90), dtype=np.uint8)
    template_room = np.zeros_like(template_corridor)
    template_corridor[18:52, 24:66] = corridor
    template_room[18:52, 24:66] = room
    template = _template_from_masks(template_corridor, template_room, map_id="nightmare_01_1st")
    cfg = {
        "fixed_scale": 1.0,
        "top_k": 4,
        "candidate_pool_size": 8,
        "corridor_weight": 0.45,
        "room_weight": 0.30,
        "edge_weight": 0.20,
        "stair_weight": 0.0,
    }

    sequential = match_single_frame(
        template=template,
        observation=observation,
        cfg={**cfg, "parallel_match_channels_enabled": False},
        player_roi=None,
    )
    parallel = match_single_frame(
        template=template,
        observation=observation,
        cfg={**cfg, "parallel_match_channels_enabled": True},
        player_roi=None,
    )

    parallel_dict = parallel.to_dict()
    sequential_dict = sequential.to_dict()
    parallel_dict.pop("match_diagnostics", None)
    sequential_dict.pop("match_diagnostics", None)
    assert parallel_dict == sequential_dict


def test_pre_match_search_windows_preserve_constrained_result() -> None:
    corridor = np.zeros((26, 30), dtype=np.uint8)
    room = np.zeros_like(corridor)
    cv2.rectangle(corridor, (3, 10), (26, 16), 255, -1)
    cv2.rectangle(room, (7, 4), (16, 9), 255, -1)
    observation = _observation(corridor, room)
    template_corridor = np.zeros((52, 96), dtype=np.uint8)
    template_room = np.zeros_like(template_corridor)
    template_corridor[8:34, 10:40] = corridor
    template_room[8:34, 10:40] = room
    template_corridor[8:34, 56:86] = corridor
    template_room[8:34, 56:86] = room
    template = _template_from_masks(template_corridor, template_room, map_id="nightmare_01_1st")
    player_roi = (15.0, 13.0)
    cfg = {
        "fixed_scale": 1.0,
        "top_k": 4,
        "candidate_pool_size": 8,
        "corridor_weight": 0.45,
        "room_weight": 0.30,
        "edge_weight": 0.20,
        "stair_weight": 0.0,
        "allowed_player_template_points": [[71.0, 21.0]],
        "allowed_player_template_radius": 8.0,
    }

    full = match_single_frame(
        template=template,
        observation=observation,
        cfg={**cfg, "pre_match_search_windows_enabled": False},
        player_roi=player_roi,
    )
    windowed = match_single_frame(
        template=template,
        observation=observation,
        cfg={**cfg, "pre_match_search_windows_enabled": True},
        player_roi=player_roi,
    )

    assert windowed.best_position == full.best_position == (56, 8)
    assert windowed.best_scale == full.best_scale == 1.0
    assert len(windowed.top_k_candidates) == len(full.top_k_candidates)
    for actual, expected in zip(windowed.top_k_candidates, full.top_k_candidates):
        assert actual.top_left == expected.top_left
        assert np.isclose(actual.score, expected.score, atol=1e-5)


def test_sparse_pre_match_search_windows_preserve_constrained_result_and_report_coverage() -> None:
    corridor = np.zeros((26, 30), dtype=np.uint8)
    room = np.zeros_like(corridor)
    cv2.rectangle(corridor, (3, 10), (26, 16), 255, -1)
    cv2.rectangle(room, (7, 4), (16, 9), 255, -1)
    observation = _observation(corridor, room)
    template_corridor = np.zeros((52, 96), dtype=np.uint8)
    template_room = np.zeros_like(template_corridor)
    template_corridor[8:34, 10:40] = corridor
    template_room[8:34, 10:40] = room
    template_corridor[8:34, 56:86] = corridor
    template_room[8:34, 56:86] = room
    template = _template_from_masks(template_corridor, template_room, map_id="nightmare_01_1st")
    player_roi = (15.0, 13.0)
    cfg = {
        "fixed_scale": 1.0,
        "top_k": 4,
        "candidate_pool_size": 8,
        "corridor_weight": 0.45,
        "room_weight": 0.30,
        "edge_weight": 0.20,
        "stair_weight": 0.0,
        "allowed_player_template_points": [[71.0, 21.0]],
        "allowed_player_template_radius": 8.0,
        "pre_match_sparse_response_enabled": True,
        "pre_match_window_margin_px": 0,
        "pre_match_window_max_coverage_ratio": 1.0,
        "pre_match_window_fallback_enabled": False,
    }

    full = match_single_frame(
        template=template,
        observation=observation,
        cfg={**cfg, "pre_match_search_windows_enabled": False},
        player_roi=player_roi,
    )
    windowed = match_single_frame(
        template=template,
        observation=observation,
        cfg={**cfg, "pre_match_search_windows_enabled": True},
        player_roi=player_roi,
    )

    assert windowed.best_position == full.best_position == (56, 8)
    assert windowed.best_scale == full.best_scale == 1.0
    assert windowed.match_diagnostics["pre_match_window_applied"] is True
    assert windowed.match_diagnostics["pre_match_window_policy"] == "nightmare_forced"
    assert windowed.match_diagnostics["pre_match_sparse_response_scales"] == 1
    assert 0.0 < float(windowed.match_diagnostics["pre_match_window_coverage_ratio"]) < 1.0


def test_nightmare_pre_match_windows_ignore_coverage_guard() -> None:
    corridor = np.zeros((26, 30), dtype=np.uint8)
    room = np.zeros_like(corridor)
    cv2.rectangle(corridor, (3, 10), (26, 16), 255, -1)
    observation = _observation(corridor, room)
    template_corridor = np.zeros((52, 96), dtype=np.uint8)
    template_room = np.zeros_like(template_corridor)
    template_corridor[8:34, 10:40] = corridor
    template_corridor[8:34, 56:86] = corridor
    template = _template_from_masks(template_corridor, template_room, map_id="nightmare_01_1st")

    result = match_single_frame(
        template=template,
        observation=observation,
        cfg={
            "fixed_scale": 1.0,
            "top_k": 4,
            "candidate_pool_size": 8,
            "corridor_weight": 0.45,
            "room_weight": 0.30,
            "edge_weight": 0.20,
            "stair_weight": 0.0,
            "allowed_player_template_points": [[25.0, 21.0], [71.0, 21.0]],
            "allowed_player_template_radius": 80.0,
            "pre_match_search_windows_enabled": True,
            "pre_match_sparse_response_enabled": True,
            "pre_match_window_margin_px": 0,
            "pre_match_window_max_coverage_ratio": 0.01,
        },
        player_roi=(15.0, 13.0),
    )

    assert result.match_diagnostics["pre_match_window_policy"] == "nightmare_forced"
    assert result.match_diagnostics["pre_match_window_applied"] is True
    assert result.match_diagnostics["pre_match_window_disabled_by_coverage_scales"] == 0
    assert result.match_diagnostics["pre_match_window_configured_max_coverage_ratio"] == 0.01
    assert result.match_diagnostics["pre_match_window_max_coverage_ratio"] == 0.0


def test_difficulty_pre_match_windows_are_disabled_even_when_configured() -> None:
    corridor = np.zeros((26, 30), dtype=np.uint8)
    room = np.zeros_like(corridor)
    cv2.rectangle(corridor, (3, 10), (26, 16), 255, -1)
    observation = _observation(corridor, room)
    template_corridor = np.zeros((52, 96), dtype=np.uint8)
    template_room = np.zeros_like(template_corridor)
    template_corridor[8:34, 56:86] = corridor
    template = _template_from_masks(template_corridor, template_room, map_id="map_01_1st")

    result = match_single_frame(
        template=template,
        observation=observation,
        cfg={
            "fixed_scale": 1.0,
            "top_k": 4,
            "candidate_pool_size": 8,
            "corridor_weight": 0.45,
            "room_weight": 0.30,
            "edge_weight": 0.20,
            "stair_weight": 0.0,
            "allowed_player_template_points": [[71.0, 21.0]],
            "allowed_player_template_radius": 8.0,
            "pre_match_search_windows_enabled": True,
            "pre_match_sparse_response_enabled": True,
            "pre_match_window_margin_px": 0,
            "pre_match_window_max_coverage_ratio": 1.0,
        },
        player_roi=(15.0, 13.0),
    )

    assert result.best_position == (56, 8)
    assert result.match_diagnostics["pre_match_search_windows_requested"] is True
    assert result.match_diagnostics["pre_match_search_windows_enabled"] is False
    assert result.match_diagnostics["pre_match_window_policy"] == "non_nightmare_disabled"
    assert result.match_diagnostics["pre_match_window_applied"] is False
    assert result.match_diagnostics["pre_match_window_scales"] == 0


def test_sparse_response_scores_and_top_locations_use_global_coordinates() -> None:
    response = SparseResponse(
        (40, 50),
        [
            ResponseBlock(20, 10, np.array([[0.2, 0.3], [0.4, 0.9]], dtype=np.float32)),
            ResponseBlock(5, 30, np.array([[0.8, 0.1]], dtype=np.float32)),
        ],
    )

    assert np.isclose(_score_at_response(response, 21, 11), 0.9)
    assert _score_at_response(response, 0, 0) == 0.0
    peaks = _top_locations(response, 2, suppress_radius=1)
    assert [point for _score, point in peaks] == [(21, 11), (5, 30)]
    assert np.allclose([score for score, _point in peaks], [0.9, 0.8])


def test_nightmare_pre_match_window_does_not_fallback_to_unconstrained_search() -> None:
    corridor = np.zeros((20, 24), dtype=np.uint8)
    room = np.zeros_like(corridor)
    cv2.rectangle(corridor, (4, 8), (19, 13), 255, -1)
    observation = _observation(corridor, room)
    template_corridor = np.zeros((70, 90), dtype=np.uint8)
    template_corridor[30:50, 40:64] = corridor
    template = _template_from_masks(template_corridor, np.zeros_like(template_corridor), map_id="nightmare_01_1st")
    result = match_single_frame(
        template=template,
        observation=observation,
        cfg={
            "fixed_scale": 1.0,
            "top_k": 2,
            "candidate_pool_size": 4,
            "corridor_weight": 0.45,
            "room_weight": 0.30,
            "edge_weight": 0.20,
            "stair_weight": 0.0,
            "allowed_player_template_points": [[8.0, 8.0]],
            "allowed_player_template_radius": 2.0,
            "pre_match_sparse_response_enabled": True,
            "pre_match_window_margin_px": 0,
            "pre_match_window_max_coverage_ratio": 1.0,
            "pre_match_window_fallback_enabled": True,
            "pre_match_window_fallback_min_score": 0.95,
            "pre_match_window_fallback_min_confidence": 0.0,
            "pre_match_window_fallback_border_margin_px": -1,
            "pre_match_window_fallback_clear_constraints": True,
        },
        player_roi=(10.0, 10.0),
    )

    assert result.best_position is None
    assert result.match_diagnostics["pre_match_window_policy"] == "nightmare_forced"
    assert result.match_diagnostics["pre_match_window_fallback_enabled"] is False
    assert result.match_diagnostics["pre_match_window_fallback_performed"] is False
