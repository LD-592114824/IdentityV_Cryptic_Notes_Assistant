import cv2
import numpy as np

from src.chamfer_matcher import chamfer_score
from src.color_segmenter import SegmentationResult
from src.masked_matcher import (
    _TEMPLATE_DIRECTIONAL_CACHE,
    _build_geometric_review_context,
    _chamfer_response,
    _configured_scales,
    _geometric_review,
    _pad_template_for_matching,
    _semantic_consistency,
    match_single_frame,
)
from src.template_preprocessor import ProcessedTemplate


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


def test_search_padding_preserves_template_coordinate_metadata() -> None:
    mask = np.zeros((12, 16), dtype=np.uint8)
    template = ProcessedTemplate(
        map_id="map_01_1st",
        image=np.zeros((12, 16, 3), dtype=np.uint8),
        corridor_mask=mask.copy(),
        room_mask=mask.copy(),
        map_mask=mask.copy(),
        edge_mask=mask.copy(),
        yellow_door_mask=mask.copy(),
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
        yellow_door_mask=np.zeros_like(corridor),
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
        yellow_door_mask=np.zeros_like(corridor),
        stair_mask=np.zeros_like(corridor),
        visible_mask=valid,
        valid_mask=valid,
        unknown_mask=np.zeros_like(corridor),
        ignore_mask=np.zeros_like(corridor),
    )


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
        yellow_door_mask=np.zeros_like(corridor),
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


def test_chamfer_only_review_skips_room_corridor_semantics() -> None:
    corridor = np.zeros((30, 36), dtype=np.uint8)
    cv2.rectangle(corridor, (5, 12), (30, 18), 255, -1)
    observation = _observation(corridor, np.zeros_like(corridor))
    template = _template_from_masks(corridor.copy(), np.zeros_like(corridor))
    cfg = {"geometric_review_chamfer_only": True, "geometric_review_valid_erosion": 1}
    context = _build_geometric_review_context(template, observation, 1.0, cfg)

    review, semantic, extra, directional, precision, recall = _geometric_review(
        template=template, observation=observation, scale=1.0, top_left=(0, 0), context=context, cfg=cfg
    )

    assert review is not None and directional is not None
    assert review == directional
    assert semantic is None and extra is None
    assert precision is not None and recall is not None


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
            "door_weight": 0.0,
            "stair_weight": 0.0,
        },
        player_roi=None,
    )

    assert result.top_k_candidates
    # Fixed normalization denominator is 0.45 + 0.30, even though room is absent.
    assert result.top_k_candidates[0].stage1_score is not None
    assert result.top_k_candidates[0].stage1_score <= 0.45 / 0.75 + 1e-5
