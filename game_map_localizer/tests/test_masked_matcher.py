import cv2
import numpy as np

from src.chamfer_matcher import chamfer_score
from src.color_segmenter import SegmentationResult, semantic_component_counts
from src.masked_matcher import (
    _TEMPLATE_DIRECTIONAL_CACHE,
    _build_geometric_review_context,
    _chamfer_response,
    _configured_scales,
    _geometric_review,
    _pad_template_for_matching,
    _scale_mask,
    _scale_masks,
    _semantic_consistency,
    _select_geometric_review_seeds,
    _stage1_margin_from_seeds,
    match_single_frame,
)
from src.template_preprocessor import ProcessedTemplate
from localize_frame import _apply_sparse_structure_constraint, _crop_segmentation, _structure_constraint_anchor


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
        expected = chamfer_score(template_distance, observation_edge, top_left, scale)
        actual = float(response[top_left[1], top_left[0]])
        assert np.isclose(actual, expected, atol=1e-5)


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


def test_geometric_review_seed_selection_keeps_distinct_best_peaks() -> None:
    responses: dict[str, object] = {}
    seeds = [
        (0.98, 1.0, (100, 100), responses),
        (0.97, 1.0, (110, 105), responses),
        (0.96, 1.0, (180, 100), responses),
        (0.95, 0.99, (105, 105), responses),
    ]

    selected = _select_geometric_review_seeds(seeds, review_count=3)

    assert [(score, scale, location) for score, scale, location, _ in selected] == [
        (0.98, 1.0, (100, 100)),
        (0.96, 1.0, (180, 100)),
        (0.95, 0.99, (105, 105)),
    ]


def test_stage1_margin_uses_distinct_candidate_locations() -> None:
    responses: dict[str, object] = {}
    margin = _stage1_margin_from_seeds(
        [
            (0.90, 1.0, (100, 100), responses),
            (0.89, 1.0, (104, 103), responses),
            (0.82, 1.0, (170, 100), responses),
        ]
    )

    assert margin is not None
    assert np.isclose(margin, 0.08)


def test_structure_constraint_anchor_uses_viewport_center_without_player_detection() -> None:
    assert _structure_constraint_anchor(
        (535, 602, 264, 153),
        {"allowed_player_template_points": [[100, 200]]},
    ) == (132.0, 76.5)
    assert _structure_constraint_anchor((535, 602, 264, 153), {}) is None


def test_sparse_structure_constraint_is_kept_for_at_most_two_regions() -> None:
    cfg = {
        "allowed_player_template_points": [[100, 200]],
        "allowed_player_template_radius": 75,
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
    assert cfg["top_k"] == 6


def test_sparse_structure_constraint_is_removed_for_three_regions() -> None:
    cfg = {
        "allowed_player_template_points": [[100, 200]],
        "allowed_player_template_radius": 75,
        "allowed_player_constraint_semantic_component_max": 2,
        "allowed_player_constraint_top_k": 6,
        "top_k": 1,
    }

    state = _apply_sparse_structure_constraint(cfg, {"total_components": 3})

    assert state["applied"] is False
    assert "allowed_player_template_points" not in cfg
    assert "allowed_player_template_radius" not in cfg
    assert cfg["top_k"] == 1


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


def _template_from_masks(corridor: np.ndarray, room: np.ndarray) -> ProcessedTemplate:
    edge = cv2.Canny(cv2.bitwise_or(corridor, room), 40, 120)
    return ProcessedTemplate(
        map_id="map_01_1st",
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


def test_cropped_segmentation_uses_read_only_views_instead_of_copies() -> None:
    corridor = np.zeros((80, 100), dtype=np.uint8)
    room = np.zeros_like(corridor)
    observation = _observation(corridor, room)

    cropped = _crop_segmentation(observation, (10, 12, 40, 30))

    for field in ("corridor_mask", "room_mask", "map_mask", "edge_mask", "stair_mask", "visible_mask"):
        assert np.shares_memory(getattr(cropped, field), getattr(observation, field)), field


def test_semantic_consistency_penalizes_template_only_structure() -> None:
    observation_corridor = np.zeros((28, 28), dtype=np.uint8)
    cv2.rectangle(observation_corridor, (3, 11), (24, 16), 255, -1)
    observation = _observation(observation_corridor, np.zeros_like(observation_corridor))
    clean_template = _template_from_masks(observation_corridor.copy(), np.zeros_like(observation_corridor))
    extra_corridor = observation_corridor.copy()
    cv2.rectangle(extra_corridor, (14, 2), (19, 11), 255, -1)
    extra_template = _template_from_masks(extra_corridor, np.zeros_like(extra_corridor))
    valid = np.full(observation_corridor.shape, 255, dtype=np.uint8)

    clean_score, clean_extra = _semantic_consistency(
        template=clean_template, observation=observation, scale=1.0, top_left=(0, 0), valid_mask=valid
    )
    extra_score, extra_rate = _semantic_consistency(
        template=extra_template, observation=observation, scale=1.0, top_left=(0, 0), valid_mask=valid
    )

    assert clean_score is not None and extra_score is not None
    assert clean_extra == 0.0
    assert extra_rate is not None and extra_rate > 0.0
    assert clean_score > extra_score


def test_roi_known_background_is_negative_evidence_against_template_structure() -> None:
    corridor = np.zeros((30, 34), dtype=np.uint8)
    cv2.rectangle(corridor, (3, 12), (20, 17), 255, -1)
    known_background = np.zeros_like(corridor)
    cv2.rectangle(known_background, (21, 8), (30, 21), 255, -1)
    valid = cv2.bitwise_or(corridor, known_background)
    observation = SegmentationResult(
        corridor_mask=corridor,
        room_mask=np.zeros_like(corridor),
        map_mask=corridor.copy(),
        edge_mask=cv2.Canny(corridor, 40, 120),
        stair_mask=np.zeros_like(corridor),
        visible_mask=valid,
        valid_mask=valid,
        unknown_mask=cv2.bitwise_not(valid),
        ignore_mask=np.zeros_like(corridor),
        known_background_mask=known_background,
    )
    blank_template = _template_from_masks(corridor.copy(), np.zeros_like(corridor))
    conflicting_corridor = corridor.copy()
    cv2.rectangle(conflicting_corridor, (23, 10), (28, 19), 255, -1)
    conflicting_template = _template_from_masks(conflicting_corridor, np.zeros_like(corridor))

    blank_score, blank_extra = _semantic_consistency(
        template=blank_template, observation=observation, scale=1.0, top_left=(0, 0), valid_mask=valid
    )
    conflict_score, conflict_extra = _semantic_consistency(
        template=conflicting_template, observation=observation, scale=1.0, top_left=(0, 0), valid_mask=valid
    )

    assert blank_score is not None and conflict_score is not None
    assert blank_extra == 0.0
    assert conflict_extra is not None and conflict_extra > 0.0
    assert blank_score > conflict_score


def test_directional_chamfer_prefers_aligned_structure() -> None:
    observed_corridor = np.zeros((26, 30), dtype=np.uint8)
    cv2.rectangle(observed_corridor, (3, 9), (26, 15), 255, -1)
    observation = _observation(observed_corridor, np.zeros_like(observed_corridor))
    template_corridor = np.zeros((42, 82), dtype=np.uint8)
    template_corridor[8:34, 8:38] = observed_corridor
    template_corridor[8:34, 46:76] = observed_corridor
    cv2.rectangle(template_corridor, (58, 8), (63, 33), 255, -1)
    template = _template_from_masks(template_corridor, np.zeros_like(template_corridor))
    cfg = {"geometric_review_valid_erosion": 1, "geometric_review_hit_distance": 2.0}
    context = _build_geometric_review_context(template, observation, 1.0, cfg)

    aligned = _geometric_review(
        template=template, observation=observation, scale=1.0, top_left=(8, 8), context=context, cfg=cfg
    )
    distractor = _geometric_review(
        template=template, observation=observation, scale=1.0, top_left=(46, 8), context=context, cfg=cfg
    )

    assert aligned[0] is not None and distractor[0] is not None
    assert aligned[3] is not None and distractor[3] is not None
    assert aligned[0] > distractor[0]
    assert aligned[3] > distractor[3]


def test_template_directional_fields_are_cached_between_observations() -> None:
    corridor = np.zeros((40, 54), dtype=np.uint8)
    cv2.rectangle(corridor, (8, 15), (45, 24), 255, -1)
    template = _template_from_masks(corridor, np.zeros_like(corridor))
    observation = _observation(corridor.copy(), np.zeros_like(corridor))
    _TEMPLATE_DIRECTIONAL_CACHE.clear()

    first = _build_geometric_review_context(template, observation, 1.0, {})
    second = _build_geometric_review_context(template, observation, 1.0, {})

    assert len(_TEMPLATE_DIRECTIONAL_CACHE) == 1
    assert first["template_edge_masks"] is second["template_edge_masks"]
    assert first["template_distance_fields"] is second["template_distance_fields"]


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
    assert result.top_k_candidates[0].stage1_score is not None
    assert result.top_k_candidates[0].stage1_score <= 0.45 / 0.75 + 1e-5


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
    template = _template_from_masks(template_corridor, template_room)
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

    assert parallel.to_dict() == sequential.to_dict()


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
    template = _template_from_masks(template_corridor, template_room)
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
