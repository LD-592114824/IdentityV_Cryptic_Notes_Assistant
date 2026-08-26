import cv2
import numpy as np

from src.color_segmenter import (
    add_known_background_evidence,
    apply_additional_ignore_mask,
    cleanup_mask,
    edges_from_map_mask,
    segment_map,
)


def _full_canvas_edges(map_mask: np.ndarray, canny1: int, canny2: int) -> np.ndarray:
    blurred = cv2.GaussianBlur(map_mask, (3, 3), 0)
    edges = cv2.Canny(blurred, canny1, canny2)
    return cleanup_mask(edges, 3, close_iter=1, open_iter=0)


def test_local_edge_extraction_matches_full_canvas_pixel_for_pixel() -> None:
    cases = []
    centered = np.zeros((180, 240), dtype=np.uint8)
    cv2.rectangle(centered, (70, 50), (165, 125), 255, -1)
    cases.append(centered)
    for side in ("left", "right", "top", "bottom"):
        mask = np.zeros((180, 240), dtype=np.uint8)
        rectangles = {
            "left": (0, 45, 80, 130),
            "right": (160, 45, 239, 130),
            "top": (70, 0, 165, 80),
            "bottom": (70, 100, 165, 179),
        }
        cv2.rectangle(mask, rectangles[side][:2], rectangles[side][2:], 255, -1)
        cases.append(mask)

    for mask in cases:
        assert np.array_equal(edges_from_map_mask(mask, 45, 135), _full_canvas_edges(mask, 45, 135))


def test_static_ignore_crop_preserves_full_canvas_segmentation() -> None:
    hsv = np.full((180, 240, 3), (0, 0, 45), dtype=np.uint8)
    hsv[35:145, 28:188] = (110, 45, 150)
    hsv[72:112, 78:132] = (18, 180, 150)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    ignore = np.zeros(image.shape[:2], dtype=np.uint8)
    ignore[:24, :] = 255
    ignore[156:, :] = 255
    ignore[:, 205:] = 255
    cfg = {
        "colors": {
            "corridor_hsv": [[100, 20, 100, 120, 80, 200]],
            "room_hsv": [[6, 40, 45, 28, 230, 190]],
            "visible_s_min": 5,
            "visible_v_min": 40,
        },
        "preprocess": {"morph_kernel": 3, "edge_canny1": 45, "edge_canny2": 135},
    }

    full = segment_map(image, {**cfg, "local_segmentation_static_ignore_crop_enabled": False}, ignore_mask=ignore)
    cropped = segment_map(image, {**cfg, "local_segmentation_static_ignore_crop_enabled": True}, ignore_mask=ignore)

    for field in (
        "corridor_mask",
        "room_mask",
        "map_mask",
        "edge_mask",
        "stair_mask",
        "visible_mask",
        "valid_mask",
        "unknown_mask",
        "ignore_mask",
        "known_background_mask",
    ):
        assert np.array_equal(getattr(cropped, field), getattr(full, field)), field


def test_fog_brightness_does_not_make_structure_exterior_valid() -> None:
    hsv = np.zeros((40, 60, 3), dtype=np.uint8)
    hsv[:, :, 2] = np.tile(np.linspace(35, 120, 60, dtype=np.uint8), (40, 1))
    hsv[12:28, 20:42] = (110, 45, 150)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {
        "colors": {
            "corridor_hsv": [[100, 20, 100, 120, 80, 200]],
            "room_hsv": [],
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


def test_deferred_known_background_matches_eager_segmentation() -> None:
    hsv = np.full((50, 70, 3), (0, 0, 65), dtype=np.uint8)
    hsv[18:32, 28:42] = (110, 45, 150)
    hsv[15:35, 24:46, 2] = np.minimum(hsv[15:35, 24:46, 2], 42)
    hsv[18:32, 28:42] = (110, 45, 150)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {
        "colors": {
            "corridor_hsv": [[100, 20, 100, 120, 80, 200]],
            "room_hsv": [],
            "known_background_v_max": 60,
            "visible_s_min": 5,
            "visible_v_min": 40,
        },
        "preprocess": {"morph_kernel": 1, "known_background_max_distance": 6},
    }

    eager = segment_map(image, cfg)
    deferred = add_known_background_evidence(
        image,
        segment_map(image, cfg, infer_known_background=False),
        cfg,
    )

    for field in ("known_background_mask", "valid_mask", "unknown_mask"):
        assert np.array_equal(getattr(eager, field), getattr(deferred, field)), field


def test_stair_extraction_can_be_skipped_explicitly(monkeypatch) -> None:
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    cfg = {"colors": {}, "preprocess": {"stairs": {"enabled": True}}}
    calls = []
    monkeypatch.setattr(
        "src.color_segmenter.stair_mask_from_stripes",
        lambda *_args: calls.append(True) or np.full(image.shape[:2], 255, dtype=np.uint8),
    )

    skipped = segment_map(image, cfg, include_stairs=False)

    assert calls == []
    assert cv2.countNonZero(skipped.stair_mask) == 0


def test_late_ignore_mask_matches_single_pass_segmentation() -> None:
    hsv = np.full((52, 76, 3), (0, 0, 68), dtype=np.uint8)
    hsv[12:40, 14:62] = (110, 45, 150)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {
        "colors": {
            "corridor_hsv": [[100, 20, 100, 120, 80, 200]],
            "room_hsv": [],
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
    assert cv2.countNonZero(structure.stair_mask) == 0
    assert cv2.countNonZero(structure.known_background_mask) == 0
