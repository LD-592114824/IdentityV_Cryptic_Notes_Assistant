import cv2
import numpy as np

from src.color_segmenter import (
    add_known_background_evidence,
    apply_additional_ignore_mask,
    cleanup_mask,
    edges_from_map_mask,
    edges_from_structure_background_boundary,
    fast_player_marker_ignore_mask,
    fast_teammate_player_marker_ignore_mask,
    fast_exit_icon_ignore_mask,
    fast_monster_chest_ignore_mask,
    fast_yellow_door_ignore_mask,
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


def test_structure_background_edge_only_keeps_structure_bg_interface() -> None:
    structure = np.zeros((20, 30), dtype=np.uint8)
    background = np.zeros_like(structure)
    structure[5:15, 5:15] = 255
    background[5:15, 15:25] = 255

    edge = edges_from_structure_background_boundary(structure, background)

    assert cv2.countNonZero(edge) > 0
    assert cv2.countNonZero(edge[:, :4]) == 0
    assert cv2.countNonZero(edge[:, 26:]) == 0
    assert cv2.countNonZero(edge[5:15, 5:14]) == 0
    assert cv2.countNonZero(edge[5:15, 16:25]) == 0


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
        "preprocess": {
            "morph_kernel": 1,
            "edge_canny1": 45,
            "edge_canny2": 135,
            "edge_ignore_icons_enabled": False,
        },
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
            "edge_ignore_icons_enabled": False,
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
            "edge_ignore_icons_enabled": False,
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


def test_shared_hsv_and_icon_mask_match_default_segmentation() -> None:
    hsv = np.full((64, 96, 3), (0, 0, 55), dtype=np.uint8)
    hsv[12:52, 16:80] = (110, 48, 150)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {
        "colors": {
            "corridor_hsv": [[100, 20, 100, 120, 90, 200]],
            "room_hsv": [],
            "visible_s_min": 5,
            "visible_v_min": 35,
        },
        "preprocess": {"morph_kernel": 1, "edge_canny1": 45, "edge_canny2": 135},
    }
    shared_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    from src.color_segmenter import build_icon_ignore_mask

    icon_ignore = build_icon_ignore_mask(image, cfg, hsv=shared_hsv)
    baseline = segment_map(image, cfg, infer_known_background=False, include_stairs=False)
    shared = segment_map(
        image,
        cfg,
        infer_known_background=False,
        include_stairs=False,
        hsv=shared_hsv,
        icon_ignore_mask=icon_ignore,
    )
    for field in ("corridor_mask", "room_mask", "map_mask", "edge_mask", "visible_mask", "ignore_mask"):
        assert np.array_equal(getattr(baseline, field), getattr(shared, field)), field


def test_player_marker_ignore_restores_surrounding_corridor_without_room_or_fake_edge() -> None:
    hsv = np.full((80, 120, 3), (0, 0, 35), dtype=np.uint8)
    hsv[18:62, 15:105] = (110, 50, 150)
    # The yellow marker overlaps both the corridor hue extraction path and the
    # configured room hue range. It must be removed before segmentation and
    # restored only as the surrounding corridor, never as a room island.
    cv2.circle(hsv, (60, 40), 8, (24, 230, 230), -1)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {
        "colors": {
            "corridor_hsv": [[100, 20, 100, 120, 90, 200]],
            "room_hsv": [[6, 40, 45, 28, 255, 255]],
            "player_markers_hsv": {"1": [[15, 80, 80, 45, 255, 255]]},
            "visible_s_min": 5,
            "visible_v_min": 30,
        },
        "icon_filter": {"primary_player_id": "1", "player_min_area": 20, "player_max_area": 400},
        "preprocess": {
            "morph_kernel": 1,
            "edge_canny1": 45,
            "edge_canny2": 135,
            "player_marker_ignore_dilate": 3,
            "semantic_player_marker_fill_enabled": True,
            "semantic_player_marker_fill_max_distance": 12,
        },
    }

    marker_ignore = fast_player_marker_ignore_mask(image, cfg)
    result = segment_map(image, cfg, ignore_mask=marker_ignore, semantic_fill_mask=marker_ignore)

    assert marker_ignore[40, 60] == 255
    assert result.corridor_mask[40, 60] == 255
    assert result.room_mask[40, 60] == 0
    assert result.edge_mask[40, 60] == 0


def test_teammate_player_marker_ignore_mask_detects_blue_marker_by_color_and_geometry() -> None:
    image = np.full((96, 128, 3), (30, 35, 40), dtype=np.uint8)
    # Blue teammate marker with bright highlight, roughly matching labelled samples.
    cv2.rectangle(image, (48, 26), (72, 50), (220, 150, 40), -1)
    cv2.rectangle(image, (52, 30), (68, 46), (240, 200, 120), -1)
    cv2.putText(image, "2", (54, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cfg = {
        "preprocess": {
            "sparse_teammate_player_marker_ignore_ids": ["2", "3", "4"],
            "sparse_teammate_player_marker_ignore_padding": 2,
            "sparse_teammate_player_marker_ignore_dilate": 3,
        }
    }

    mask, detected = fast_teammate_player_marker_ignore_mask(image, cfg)

    assert mask.shape == image.shape[:2]
    assert cv2.countNonZero(mask) > 0
    assert "2" in detected


def test_yellow_door_annotation_is_filled_without_creating_room_or_edge_hole() -> None:
    hsv = np.full((72, 112, 3), (0, 0, 35), dtype=np.uint8)
    hsv[14:58, 12:100] = (110, 50, 150)
    hsv[31:37, 53:62] = (28, 230, 230)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {
        "colors": {
            "corridor_hsv": [[100, 20, 100, 120, 90, 200]],
            "room_hsv": [[6, 40, 45, 28, 255, 255]],
            "yellow_door_hsv": [[18, 85, 95, 38, 255, 255]],
            "visible_s_min": 5,
            "visible_v_min": 30,
        },
        "preprocess": {
            "morph_kernel": 1,
            "edge_canny1": 45,
            "edge_canny2": 135,
            "yellow_door_ignore_min_area": 3,
            "yellow_door_ignore_dilate": 3,
            "semantic_player_marker_fill_enabled": True,
            "semantic_player_marker_fill_max_distance": 10,
        },
    }

    door_ignore = fast_yellow_door_ignore_mask(image, cfg)
    result = segment_map(image, cfg, ignore_mask=door_ignore, semantic_fill_mask=door_ignore)

    assert door_ignore[34, 57] == 255
    assert result.corridor_mask[34, 57] == 255
    assert result.room_mask[34, 57] == 0
    assert result.map_mask[34, 57] == 255
    assert result.edge_mask[34, 57] == 0


def test_exit_icon_ignore_detects_compact_bright_neutral_glyph():
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    cv2.rectangle(image, (82, 30), (94, 44), (210, 210, 210), -1)
    cfg = {"colors": {"exit_icon_hsv": [[0, 0, 145, 179, 85, 255]]}, "preprocess": {"exit_icon_ignore_min_area": 18, "exit_icon_ignore_max_area": 500}}
    mask = fast_exit_icon_ignore_mask(image, cfg)
    assert mask[37, 88] == 255


def test_monster_chest_ignore_detects_red_and_gold_glyphs():
    image = np.zeros((90, 130, 3), dtype=np.uint8)
    cv2.circle(image, (40, 40), 10, (0, 0, 220), -1)
    cv2.rectangle(image, (80, 32), (96, 48), (0, 190, 220), -1)
    gold_bgr = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[18, 40, 200]]]), cv2.COLOR_HSV2BGR)[0, 0])
    cv2.rectangle(image, (20, 64), (38, 76), gold_bgr, -1)
    cfg = {
        "colors": {
            "monster_chest_icon_hsv": [[0, 80, 60, 10, 255, 255], [15, 80, 100, 40, 255, 255]],
            "gold_chest_icon_hsv": [[8, 18, 102, 34, 205, 255]],
        },
        "preprocess": {
            "monster_chest_ignore_min_area": 18,
            "gold_chest_ignore_min_area": 24,
            "gold_chest_ignore_min_aspect": 1.0,
        },
    }
    mask = fast_monster_chest_ignore_mask(image, cfg)
    assert mask[40, 40] == 255
    assert mask[40, 88] == 255
    assert mask[70, 29] == 255


def test_monster_chest_ignore_detects_pale_purple_nightmare_glyph_without_masking_room():
    hsv = np.full((120, 150, 3), (18, 38, 105), dtype=np.uint8)
    hsv[42:68, 31:65] = (126, 38, 170)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {
        "colors": {"pale_chest_icon_hsv": [[115, 15, 100, 150, 90, 255]]},
        "preprocess": {
            "pale_chest_ignore_min_area": 180,
            "pale_chest_ignore_max_area": 900,
            "pale_chest_ignore_min_width": 18,
            "pale_chest_ignore_max_width": 50,
            "pale_chest_ignore_min_height": 14,
            "pale_chest_ignore_max_height": 45,
            "pale_chest_ignore_min_density": 0.25,
        },
    }
    mask = fast_monster_chest_ignore_mask(image, cfg)
    assert mask[54, 48] == 255
    assert mask[20, 20] == 0
    assert cv2.countNonZero(mask) < 2500


def test_saved_ignore_source_preserves_monster_and_chest_mask():
    image = np.zeros((90, 130, 3), dtype=np.uint8)
    cv2.circle(image, (40, 40), 10, (0, 0, 220), -1)
    cv2.rectangle(image, (80, 32), (96, 48), (0, 190, 220), -1)
    cfg = {"colors": {"corridor_hsv": [], "room_hsv": [], "monster_chest_icon_hsv": [[0, 80, 60, 10, 255, 255], [15, 80, 100, 40, 255, 255]]}, "preprocess": {"morph_kernel": 1, "exit_icon_ignore_min_area": 18, "monster_chest_ignore_min_area": 18}}
    from src.color_segmenter import fast_exit_icon_ignore_mask, fast_player_marker_ignore_mask, fast_yellow_door_ignore_mask
    combined = cv2.bitwise_or(fast_player_marker_ignore_mask(image, cfg), fast_yellow_door_ignore_mask(image, cfg))
    combined = cv2.bitwise_or(combined, fast_exit_icon_ignore_mask(image, cfg))
    combined = cv2.bitwise_or(combined, fast_monster_chest_ignore_mask(image, cfg))
    assert combined[40, 40] == 255 and combined[40, 88] == 255


def test_large_uniform_dark_blue_corridor_component_is_suppressed_as_fog():
    hsv = np.full((120, 160, 3), (108, 45, 75), dtype=np.uint8)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {"colors": {"corridor_hsv": [[95, 10, 72, 128, 92, 215]], "room_hsv": [], "visible_s_min": 5, "visible_v_min": 40},
           "preprocess": {"morph_kernel": 1, "suppress_fog_like_corridor_enabled": True, "corridor_fog_like_min_component_area": 500, "corridor_fog_like_v_max": 85, "corridor_fog_like_v_std_max": 8}}
    result = segment_map(image, cfg, infer_known_background=False, include_stairs=False)
    assert cv2.countNonZero(result.corridor_mask) == 0


def test_fog_boundary_edges_are_excluded_but_known_background_edges_remain() -> None:
    hsv = np.full((64, 96, 3), (0, 0, 75), dtype=np.uint8)
    hsv[18:46, 25:71] = (110, 50, 150)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {
        "colors": {
            "corridor_hsv": [[100, 20, 100, 120, 90, 200]],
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
            "edge_ignore_icons_enabled": False,
            "edge_unknown_boundary_guard": 2,
            "edge_background_v_max": 55,
            "edge_background_s_max": 88,
            "known_background_max_distance": 5,
        },
    }

    fog_only = segment_map(image, cfg, infer_known_background=False, exclude_unknown_edges=True)
    assert cv2.countNonZero(fog_only.edge_mask) > 0

    hsv[:, :, 2] = 42
    hsv[18:46, 25:71] = (110, 50, 150)
    known_background_image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    known = segment_map(known_background_image, cfg, exclude_unknown_edges=True)
    assert known.known_background_mask is not None
    assert cv2.countNonZero(known.edge_mask) > 0

    hsv[:, :, :] = (106, 101, 53)
    hsv[18:46, 25:71] = (110, 50, 150)
    blue_fog_image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    blue_fog = segment_map(blue_fog_image, cfg, infer_known_background=False, exclude_unknown_edges=True)
    assert cv2.countNonZero(blue_fog.edge_mask) > 0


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


def test_v7_main_pipeline_uses_only_bg_hard_not_weak_bg_full():
    hsv = np.full((80, 120, 3), (106, 60, 55), dtype=np.uint8)
    hsv[25:55, 40:80] = (110, 45, 150)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {
        "segmentation_mode": "v7",
        "fog_background_v7": {"enabled": True},
        "colors": {"corridor_hsv": [[100, 20, 100, 120, 80, 200]], "room_hsv": [],
                    "visible_s_min": 5, "visible_v_min": 40},
        "preprocess": {"morph_kernel": 1, "edge_canny1": 45, "edge_canny2": 135},
    }
    result = segment_map(image, cfg, infer_known_background=True, include_stairs=False)
    assert result.v6_debug is not None
    assert np.array_equal(result.known_background_mask, result.v6_debug["annotation_bg_proposal"])
    assert cv2.countNonZero(result.known_background_mask) <= cv2.countNonZero(result.bg_full_mask)
