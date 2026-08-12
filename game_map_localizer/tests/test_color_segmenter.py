import cv2
import numpy as np

from src.color_segmenter import apply_additional_ignore_mask, segment_map


def test_fog_brightness_does_not_make_structure_exterior_valid() -> None:
    hsv = np.zeros((40, 60, 3), dtype=np.uint8)
    hsv[:, :, 2] = np.tile(np.linspace(35, 120, 60, dtype=np.uint8), (40, 1))
    hsv[12:28, 20:42] = (110, 45, 150)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {
        "colors": {
            "corridor_hsv": [[100, 20, 100, 120, 80, 200]],
            "room_hsv": [],
            "yellow_door_hsv": [],
            "dark_background_v_max": 30,
            "visible_s_min": 5,
            "visible_v_min": 40,
        },
        "preprocess": {"morph_kernel": 1, "edge_canny1": 45, "edge_canny2": 135},
    }

    result = segment_map(image, cfg)

    assert result.valid_mask is not None and result.unknown_mask is not None
    assert np.array_equal(result.valid_mask, result.map_mask)
    assert result.visible_mask[20, 55] == 255
    assert result.valid_mask[20, 55] == 0
    assert result.unknown_mask[20, 55] == 255
    assert result.valid_mask[20, 30] == 255
    assert result.unknown_mask[20, 30] == 0


def test_only_deep_background_near_structure_becomes_known_negative() -> None:
    hsv = np.full((50, 70, 3), (0, 0, 65), dtype=np.uint8)
    hsv[18:32, 28:42] = (110, 45, 150)
    hsv[15:35, 24:46, 2] = np.minimum(hsv[15:35, 24:46, 2], 42)
    hsv[18:32, 28:42] = (110, 45, 150)
    hsv[2:8, 2:8] = (0, 0, 42)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {
        "colors": {
            "corridor_hsv": [[100, 20, 100, 120, 80, 200]],
            "room_hsv": [],
            "yellow_door_hsv": [],
            "dark_background_v_max": 45,
            "visible_s_min": 5,
            "visible_v_min": 40,
        },
        "preprocess": {
            "morph_kernel": 1,
            "edge_canny1": 45,
            "edge_canny2": 135,
            "known_background_max_distance": 6,
        },
    }

    result = segment_map(image, cfg)

    assert result.known_background_mask is not None
    assert result.known_background_mask[16, 35] == 255
    assert result.valid_mask[16, 35] == 255
    assert result.known_background_mask[4, 4] == 0
    assert result.unknown_mask[4, 4] == 255


def test_known_background_uses_its_own_threshold() -> None:
    hsv = np.full((32, 48, 3), (0, 0, 68), dtype=np.uint8)
    hsv[10:22, 18:30] = (110, 45, 150)
    hsv[8:24, 16:32, 2] = np.minimum(hsv[8:24, 16:32, 2], 58)
    hsv[10:22, 18:30] = (110, 45, 150)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {
        "colors": {
            "corridor_hsv": [[100, 20, 100, 120, 80, 200]],
            "room_hsv": [],
            "yellow_door_hsv": [],
            "dark_background_v_max": 45,
            "known_background_v_max": 60,
            "visible_s_min": 5,
            "visible_v_min": 40,
        },
        "preprocess": {
            "morph_kernel": 1,
            "edge_canny1": 45,
            "edge_canny2": 135,
            "known_background_max_distance": 5,
        },
    }

    result = segment_map(image, cfg)

    assert result.known_background_mask is not None
    assert result.known_background_mask[9, 24] == 255


def test_clean_template_segmentation_does_not_infer_known_background() -> None:
    hsv = np.full((32, 48, 3), (0, 0, 40), dtype=np.uint8)
    hsv[10:22, 18:30] = (110, 45, 150)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {
        "colors": {
            "corridor_hsv": [[100, 20, 100, 120, 80, 200]],
            "room_hsv": [],
            "yellow_door_hsv": [],
            "known_background_v_max": 60,
            "visible_s_min": 5,
            "visible_v_min": 35,
        },
        "preprocess": {"morph_kernel": 1, "known_background_max_distance": 8},
    }

    result = segment_map(image, cfg, infer_known_background=False)

    assert result.known_background_mask is not None
    assert cv2.countNonZero(result.known_background_mask) == 0
    assert np.array_equal(result.valid_mask, result.map_mask)


def test_late_ignore_mask_matches_single_pass_segmentation() -> None:
    hsv = np.full((52, 76, 3), (0, 0, 68), dtype=np.uint8)
    hsv[12:40, 14:62] = (110, 45, 150)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {
        "colors": {
            "corridor_hsv": [[100, 20, 100, 120, 80, 200]],
            "room_hsv": [],
            "yellow_door_hsv": [],
            "known_background_v_max": 60,
            "visible_s_min": 5,
            "visible_v_min": 35,
        },
        "preprocess": {"morph_kernel": 1, "edge_canny1": 45, "edge_canny2": 135},
    }
    base_ignore = np.zeros(image.shape[:2], dtype=np.uint8)
    base_ignore[12:17, 14:20] = 255
    full_ignore = base_ignore.copy()
    full_ignore[25:34, 36:47] = 255

    serial = segment_map(image, cfg, ignore_mask=full_ignore)
    parallel_base = segment_map(image, cfg, ignore_mask=base_ignore)
    late = apply_additional_ignore_mask(image, parallel_base, full_ignore, cfg)

    for field in (
        "corridor_mask",
        "room_mask",
        "map_mask",
        "edge_mask",
        "yellow_door_mask",
        "stair_mask",
        "visible_mask",
        "valid_mask",
        "unknown_mask",
        "ignore_mask",
        "known_background_mask",
    ):
        assert np.array_equal(getattr(serial, field), getattr(late, field)), field


def test_structure_only_preserves_matching_masks_and_skips_late_channels() -> None:
    hsv = np.full((48, 64, 3), (0, 0, 55), dtype=np.uint8)
    hsv[12:36, 10:54] = (110, 45, 150)
    hsv[20:28, 26:38] = (28, 220, 220)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {
        "colors": {
            "corridor_hsv": [[100, 20, 100, 120, 80, 200]],
            "room_hsv": [],
            "yellow_door_hsv": [[20, 100, 100, 35, 255, 255]],
            "known_background_v_max": 60,
            "visible_s_min": 5,
            "visible_v_min": 35,
        },
        "preprocess": {"morph_kernel": 1, "edge_canny1": 45, "edge_canny2": 135},
    }

    full = segment_map(image, cfg)
    structure = segment_map(image, cfg, structure_only=True)

    for field in ("corridor_mask", "room_mask", "map_mask", "edge_mask", "visible_mask"):
        assert np.array_equal(getattr(full, field), getattr(structure, field)), field
    assert cv2.countNonZero(structure.yellow_door_mask) == 0
    assert cv2.countNonZero(structure.stair_mask) == 0
    assert cv2.countNonZero(structure.known_background_mask) == 0
