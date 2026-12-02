import cv2
import json
import numpy as np
import pytest
import threading
from pathlib import Path
from types import SimpleNamespace

from src.gui import (
    CheatSheetWindow,
    configured_hotkey_display_name,
    consume_initial_first_floor_location_attempt,
    crop_route_overlay_content,
    crop_route_image_to_template_bounds,
    detect_open_map_floor,
    GameMapIdentifierGUI,
    HOTKEY_DEFAULTS,
    RouteMapOverlayWindow,
    game_map_toggle_display_name,
    hotkey_binding_display_name,
    hotkey_binding_identity,
    lianghapi_dual_cheatsheet_enabled,
    make_nightmare_three_floor_sheet,
    nightmare_three_cheatsheet_enabled,
    route_to_screen_roi_affine,
    route_to_screen_roi_from_calibrated_affines,
    route_drag_cursor_target,
    semantic_cv_adaptive_scale_window,
    semantic_cv_confirmed_scale_for_map,
    semantic_cv_estimated_scale_window_for_map,
    semantic_cv_floor_transition_key,
    semantic_cv_fixed_scale_for_map,
    semantic_cv_reference_scale_for_map,
    semantic_cv_resolution_scale_multiplier,
    semantic_cv_reference_map_roi_size,
    semantic_cv_reference_roi_normalization,
    reference_normalized_roi_to_template_affine,
    semantic_cv_player_marker_scale,
    nightmare_route_map_version,
    nightmare_lianghapi_cheatsheet_mode,
    nightmare_lianghapi_single_cheatsheet_enabled,
    nightmare_zhanshi_route_variant,
    difficulty_zhanshi_route_variant,
    piecewise_diagonal_matrix_at_y,
    remap_piecewise_route_to_template,
    semantic_cv_requires_initial_scale_confirmation,
    semantic_cv_scale_cache_key,
    semantic_cv_scale_manager_record_for_map,
    semantic_cv_unconfigured_scale_step,
    semantic_cv_unconfigured_scale_window,
    semantic_cv_uses_reference_screen_base_scale,
    save_semantic_cv_development_capture,
    save_semantic_cv_confirmed_scale,
    semantic_cv_weight_overrides_for_map,
    template_to_screen_roi_hybrid_affine,
    trim_dark_image_border,
    warp_route_overlay_visible_region,
)
from src.recognition_profiles import NIGHTMARE_PROFILE
from src.scale_store import scale_profile_app_config


class _FakeOverlayWidget:
    def __init__(self) -> None:
        self.calls: list[object] = []

    def configure(self, **kwargs) -> None:
        self.calls.append(("configure", kwargs))

    def geometry(self, value: str) -> None:
        self.calls.append(("geometry", value))

    def deiconify(self) -> None:
        self.calls.append("deiconify")

    def lift(self) -> None:
        self.calls.append("lift")

    def attributes(self, *args) -> None:
        self.calls.append(("attributes", args))


def test_location_hotkey_defaults() -> None:
    assert hotkey_binding_display_name(HOTKEY_DEFAULTS["locate_current_floor"]) == "G"
    assert "locate_first_floor" not in HOTKEY_DEFAULTS
    assert "locate_second_floor" not in HOTKEY_DEFAULTS
    assert HOTKEY_DEFAULTS["switch_layout"] == "F1"
    assert "confirm" not in HOTKEY_DEFAULTS


def test_user_facing_hotkey_text_uses_current_bindings() -> None:
    harness = SimpleNamespace(
        _hotkeys={
            "recognize": "key:82:R",
            "switch_layout": "mouse:x1",
            "locate_current_floor": "key:76:L",
        }
    )

    assert configured_hotkey_display_name(harness, "recognize") == "R"
    assert configured_hotkey_display_name(harness, "switch_layout") == "鼠标侧键1"
    assert configured_hotkey_display_name(harness, "locate_current_floor") == "L"

    route_harness = SimpleNamespace(
        _hotkeys=harness._hotkeys,
        _side_door_structure_confirmed=True,
        _has_multiple_route_layouts=lambda: True,
    )
    hint = GameMapIdentifierGUI._route_layout_switch_hint(route_harness)
    assert "鼠标侧键1" in hint
    assert "按L定位" in hint
    assert "F1" not in hint


def test_hotkey_save_refreshes_visible_route_sheet_footer() -> None:
    restored = []
    image = np.zeros((8, 12, 3), dtype=np.uint8)
    harness = SimpleNamespace(
        _side_door_structure_confirmed=True,
        _has_multiple_route_layouts=lambda: True,
        _route_layout_switch_hint=lambda: "按鼠标侧键1切换；按L定位当前显示布局",
        _render_main_window_controls=lambda: None,
        cheatsheet=SimpleNamespace(
            _last_content=("image_with_message", (image, "路线图", "旧提示", True)),
            restore_content=restored.append,
        ),
    )

    GameMapIdentifierGUI._refresh_hotkey_dependent_ui(harness)

    kind, payload = restored[0]
    assert kind == "image_with_message"
    assert payload[2] == "按鼠标侧键1切换；按L定位当前显示布局"


def test_open_map_floor_detector_uses_selected_tab_backplate() -> None:
    image = np.full((1332, 1474, 3), 32, dtype=np.uint8)
    image[25:80, 1239:1319] = 90
    image[25:80, 1340:1420] = 35

    floor, confidence, first_score, second_score = detect_open_map_floor(image)

    assert floor == "1st"
    assert confidence > 12
    assert first_score > second_score

    image[25:80, 1239:1319] = 35
    image[25:80, 1340:1420] = 90
    assert detect_open_map_floor(image)[0] == "2nd"


def test_open_map_floor_detector_tracks_horizontally_shifted_tabs() -> None:
    image = np.full((1332, 1474, 3), 32, dtype=np.uint8)
    first_center, second_center = 1188, 1282
    image[25:80, first_center - 45:first_center + 45] = 35
    image[25:80, second_center - 45:second_center + 45] = 95
    image[53:79, first_center - 2:first_center + 3] = 180
    second_digit = image[53:79, second_center - 6:second_center + 7]
    second_digit[0:3, :] = 180
    second_digit[0:14, -3:] = 180
    second_digit[12:15, :] = 180
    second_digit[12:26, :3] = 180
    second_digit[-3:, :] = 180

    floor, confidence, first_score, second_score = detect_open_map_floor(image)

    assert floor == "2nd"
    assert confidence > 12
    assert second_score > first_score


def test_open_map_floor_detector_retries_dim_digits() -> None:
    image = np.full((1332, 1474, 3), 24, dtype=np.uint8)
    first_center, second_center = 1100, 1194
    image[25:80, first_center - 45:first_center + 45] = 35
    image[25:80, second_center - 45:second_center + 45] = 70
    image[53:79, first_center - 2:first_center + 3] = 120
    second_digit = image[53:79, second_center - 6:second_center + 7]
    second_digit[0:3, :] = 120
    second_digit[0:14, -3:] = 120
    second_digit[12:15, :] = 120
    second_digit[12:26, :3] = 120
    second_digit[-3:, :] = 120

    floor, confidence, first_score, second_score = detect_open_map_floor(image)

    assert floor == "2nd"
    assert confidence > 12
    assert second_score > first_score


def test_open_map_floor_detector_uses_normalized_custom_search_roi() -> None:
    image = np.full((1332, 1474, 3), 24, dtype=np.uint8)
    first_center, second_center = 760, 854
    image[160:215, first_center - 45:first_center + 45] = 35
    image[160:215, second_center - 45:second_center + 45] = 90
    image[188:214, first_center - 2:first_center + 3] = 180
    second_digit = image[188:214, second_center - 6:second_center + 7]
    second_digit[0:3, :] = 180
    second_digit[0:14, -3:] = 180
    second_digit[12:15, :] = 180
    second_digit[12:26, :3] = 180
    second_digit[-3:, :] = 180

    floor, confidence, first_score, second_score = detect_open_map_floor(
        image,
        search_roi_normalized=[650 / 1474, 135 / 1332, 320 / 1474, 90 / 1332],
    )

    assert floor == "2nd"
    assert confidence > 12
    assert second_score > first_score


@pytest.mark.parametrize(
    ("selected_floor", "expected_floor"),
    (("b1", "b1"), ("1st", "1st"), ("2nd", "2nd")),
)
def test_open_map_floor_detector_supports_nightmare_three_tabs(
    selected_floor: str,
    expected_floor: str,
) -> None:
    image = np.full((1332, 1474, 3), 28, dtype=np.uint8)
    centers = {"b1": 1190, "1st": 1284, "2nd": 1378}
    for floor, center in centers.items():
        image[25:80, center - 40:center + 40] = 105 if floor == selected_floor else 42
    image[52:79, centers["b1"] - 13:centers["b1"] - 5] = 180
    image[63:67, centers["b1"] - 27:centers["b1"] - 15] = 180
    image[52:79, centers["1st"] - 3:centers["1st"] + 3] = 180
    digit_two = image[52:79, centers["2nd"] - 7:centers["2nd"] + 7]
    digit_two[0:3, :] = 180
    digit_two[0:14, -3:] = 180
    digit_two[12:15, :] = 180
    digit_two[12:27, :3] = 180
    digit_two[-3:, :] = 180

    floor, confidence, _first_score, _second_score = detect_open_map_floor(
        image,
        available_floors=("b1", "1st", "2nd"),
    )

    assert floor == expected_floor
    assert confidence > 12


def test_open_map_floor_detector_accepts_realistic_39px_nightmare_digits() -> None:
    image = np.full((1332, 1474, 3), 28, dtype=np.uint8)
    centers = {"b1": 1098, "1st": 1192, "2nd": 1286}
    for floor, center in centers.items():
        image[23:82, center - 40:center + 40] = 105 if floor == "2nd" else 42
    image[43:82, centers["1st"] - 4:centers["1st"] + 4] = 180
    digit_two = image[43:82, centers["2nd"] - 10:centers["2nd"] + 10]
    digit_two[0:4, :] = 180
    digit_two[0:20, -4:] = 180
    digit_two[18:22, :] = 180
    digit_two[18:39, :4] = 180
    digit_two[-4:, :] = 180
    details: dict[str, object] = {}

    floor, confidence, _first_score, _second_score = detect_open_map_floor(
        image,
        available_floors=("b1", "1st", "2nd"),
        debug_details=details,
    )

    assert floor == "2nd"
    assert confidence > 12
    assert details["anchor_source"] == "digits_140"


def test_open_map_floor_detector_uses_three_tab_specific_fallback() -> None:
    image = np.full((1332, 1474, 3), 28, dtype=np.uint8)
    search_x0 = round(1474 * 0.65)
    search_width = 1474 - search_x0
    centers = {
        "b1": search_x0 + round(search_width * 0.263),
        "1st": search_x0 + round(search_width * 0.446),
        "2nd": search_x0 + round(search_width * 0.629),
    }
    for floor, center in centers.items():
        image[25:80, center - 40:center + 40] = 100 if floor == "1st" else 40
    details: dict[str, object] = {}

    floor, confidence, _first_score, _second_score = detect_open_map_floor(
        image,
        available_floors=("b1", "1st", "2nd"),
        debug_details=details,
    )

    assert floor == "1st"
    assert confidence > 12
    assert details["anchor_source"] == "fallback_three_tabs"


def test_saved_side_door_regions_are_parsed_from_calibration_entries() -> None:
    regions = GameMapIdentifierGUI._constraint_regions_from_entry(
        {
            "regions": [
                {"center": [120, 240], "width": 80, "height": 60},
                [180, 260, 40, 30],
            ]
        }
    )

    assert regions == [
        {"center": [120.0, 240.0], "width": 80.0, "height": 60.0},
        {"center": [180.0, 260.0], "width": 40.0, "height": 30.0},
    ]


def test_saved_transition_regions_are_parsed_per_floor() -> None:
    regions = GameMapIdentifierGUI._constraint_regions_from_transition(
        {
            "regions": {
                "1st": [
                    {"center": [100, 150], "width": 70, "height": 50},
                    [160, 180, 30, 20],
                ],
                "2nd": [{"center": [200, 250], "width": 90, "height": 40}],
            }
        },
        "1st",
    )

    assert regions == [
        {"center": [100.0, 150.0], "width": 70.0, "height": 50.0},
        {"center": [160.0, 180.0], "width": 30.0, "height": 20.0},
    ]


def test_development_roi_capture_persists_before_cv_result_exists(tmp_path: Path) -> None:
    call_dir = tmp_path / "pending_nightmare_08_b1"
    roi = np.full((120, 200, 3), 37, dtype=np.uint8)
    strip = np.full((30, 80, 3), 91, dtype=np.uint8)
    detection = {"detected_floor": "b1", "scores": {"b1": 101.2}}

    save_semantic_cv_development_capture(
        call_dir,
        roi,
        floor_detection_strip=strip,
        floor_detection_debug=detection,
    )

    assert np.array_equal(cv2.imread(str(call_dir / "input_roi.png")), roi)
    assert np.array_equal(cv2.imread(str(call_dir / "floor_tabs.png")), strip)
    assert json.loads((call_dir / "floor_detection.json").read_text(encoding="utf-8")) == detection
    assert not (call_dir / "scale_result.json").exists()


def test_side_door_constraint_is_consumed_only_by_first_first_floor_attempt() -> None:
    attempted_floors: set[str] = set()

    assert not consume_initial_first_floor_location_attempt(attempted_floors, "2nd")
    assert consume_initial_first_floor_location_attempt(attempted_floors, "1st")
    assert not consume_initial_first_floor_location_attempt(attempted_floors, "1st")
    assert attempted_floors == {"1st", "2nd"}


def test_scale_research_does_not_consume_first_floor_side_door_constraint() -> None:
    attempted_floors: set[str] = set()

    assert not consume_initial_first_floor_location_attempt(
        attempted_floors,
        "1st",
        consume=False,
    )
    assert attempted_floors == set()
    assert consume_initial_first_floor_location_attempt(attempted_floors, "1st")


def test_semantic_cv_floor_transition_key_resolves_adjacent_floor_pairs() -> None:
    assert semantic_cv_floor_transition_key("2nd", "1st") == "1st_2nd"
    assert semantic_cv_floor_transition_key("1st", "2nd") == "1st_2nd"
    assert semantic_cv_floor_transition_key("1st", "b1") == "b1_1st"
    assert semantic_cv_floor_transition_key("b1", "1st") == "b1_1st"
    assert semantic_cv_floor_transition_key("2nd", "b1") is None
    assert semantic_cv_floor_transition_key("1st", "1st") is None


def test_nightmare_floor_transitions_can_be_filtered_by_floor_pair(tmp_path: Path) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "nightmare_floor_transition_links.json").write_text(
        json.dumps(
            {
                "maps": {
                    "nightmare_01": {
                        "b1_1st": [{"b1": [10, 20], "1st": [30, 40]}],
                        "1st_2nd": [{"1st": [50, 60], "2nd": [70, 80]}],
                    }
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    harness = SimpleNamespace(
        project_config=SimpleNamespace(
            root_dir=tmp_path,
            app={"nightmare_floor_transition_links_path": "config/nightmare_floor_transition_links.json"},
        )
    )

    one_two = GameMapIdentifierGUI._semantic_cv_floor_transitions(harness, "nightmare_01_1st", "1st_2nd")
    basement = GameMapIdentifierGUI._semantic_cv_floor_transitions(harness, "nightmare_01_b1", "b1_1st")
    all_links = GameMapIdentifierGUI._semantic_cv_floor_transitions(harness, "nightmare_01_1st")

    assert one_two == [{"1st": [50, 60], "2nd": [70, 80]}]
    assert basement == [{"b1": [10, 20], "1st": [30, 40]}]
    assert len(all_links) == 2


def test_cheatsheet_geometry_reserves_a_separate_control_row() -> None:
    geometries = []
    sheet = CheatSheetWindow.__new__(CheatSheetWindow)
    sheet.project_config = SimpleNamespace(app={"cheatsheet_width": 760, "cheatsheet_height": 480})
    sheet.master = SimpleNamespace(winfo_screenwidth=lambda: 1920, winfo_screenheight=lambda: 1080)
    sheet.window = SimpleNamespace(geometry=geometries.append)
    sheet.anchor = SimpleNamespace(geometry=lambda _value: None)
    sheet._temporary_size = None
    sheet._bottom_action_height = 0
    sheet.x = 20
    sheet.y = 30

    assert sheet._geometry() == (760, 480 + CheatSheetWindow.CONTROL_ROW_HEIGHT)
    assert geometries == ["760x514+20+30"]


def test_lianghapi_single_route_sheet_expands_to_image_aspect() -> None:
    sheet = CheatSheetWindow.__new__(CheatSheetWindow)
    sheet.project_config = SimpleNamespace(
        app={
            "route_map_version": "lianghapi",
            "lianghapi_cheatsheet_mode": "single",
            "cheatsheet_width": 757,
            "cheatsheet_height": 478,
            "cheatsheet_trim_dark_border": True,
        }
    )
    sheet.master = SimpleNamespace(
        winfo_screenwidth=lambda: 1920,
        winfo_screenheight=lambda: 1080,
    )
    sheet._temporary_size = None
    sheet._adaptive_base_size = None
    sheet._adaptive_reference_scale = None
    route_image = np.full((837, 903, 3), 64, dtype=np.uint8)

    sheet._configure_image_adaptive_size(route_image, reserved_height=64)

    assert sheet._temporary_size == (757, 766)


def test_difficulty_lianghapi_dual_mode_does_not_affect_nightmare_routes() -> None:
    shared_settings = {
        "route_map_version": "lianghapi",
        "lianghapi_cheatsheet_mode": "dual",
        "nightmare_route_map_version": "lianghapi",
    }

    assert lianghapi_dual_cheatsheet_enabled({**shared_settings, "recognition_profile": "difficulty"})
    assert not lianghapi_dual_cheatsheet_enabled({**shared_settings, "recognition_profile": "nightmare"})
    assert not lianghapi_dual_cheatsheet_enabled(shared_settings, profile_key="nightmare")


def test_nightmare_lianghapi_sheet_mode_is_independent_from_difficulty() -> None:
    app = {
        "recognition_profile": "nightmare",
        "route_map_version": "lianghapi",
        "lianghapi_cheatsheet_mode": "dual",
        "nightmare_route_map_version": "lianghapi",
        "nightmare_lianghapi_cheatsheet_mode": "single",
    }
    assert nightmare_lianghapi_cheatsheet_mode(app) == "single"
    assert nightmare_lianghapi_single_cheatsheet_enabled(app)
    assert not lianghapi_dual_cheatsheet_enabled(app, profile_key="nightmare")


def test_crop_route_image_to_template_bounds_uses_reviewed_floor_affine() -> None:
    route = np.zeros((300, 400, 3), dtype=np.uint8)
    route[70:231, 100:301] = (10, 20, 30)
    cropped = crop_route_image_to_template_bounds(
        route,
        (200, 160),
        np.float32([[1.0, 0.0, 100.0], [0.0, 1.0, 70.0]]),
        padding=0,
    )
    assert cropped.shape[:2] == (161, 201)
    assert np.array_equal(cropped[0, 0], np.array([10, 20, 30], dtype=np.uint8))


def test_nightmare_single_sheet_trims_empty_dark_border() -> None:
    image = np.zeros((300, 500, 3), dtype=np.uint8)
    image[60:250, 120:420] = 90

    trimmed = trim_dark_image_border(image, padding=8)

    assert trimmed.shape[:2] == (206, 316)


def test_nightmare_three_floor_sheet_is_compact_vertical_layout() -> None:
    images = []
    for label, width, height in (("B1", 700, 900), ("1F", 1000, 800), ("2F", 900, 700)):
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[20:-20, 20:-20] = 80
        images.append((label, image))

    sheet = make_nightmare_three_floor_sheet("nightmare_04", images)

    assert sheet.shape[1] == 1000
    assert sheet.shape[0] > sheet.shape[1]
    assert nightmare_three_cheatsheet_enabled({"nightmare_cheatsheet_mode": "triple"})
    assert not nightmare_three_cheatsheet_enabled({"nightmare_cheatsheet_mode": "single"})


def test_open_map_floor_detector_rejects_ambiguous_tabs() -> None:
    image = np.full((1332, 1474, 3), 32, dtype=np.uint8)
    image[25:80, 1239:1319] = 50
    image[25:80, 1340:1420] = 55

    with pytest.raises(ValueError, match="unable to determine"):
        detect_open_map_floor(image)


def test_cropped_route_warp_matches_full_canvas_warp() -> None:
    route = np.zeros((120, 160, 3), dtype=np.uint8)
    cv2.rectangle(route, (42, 28), (118, 91), (20, 180, 240), -1)
    cv2.line(route, (50, 80), (108, 35), (255, 255, 255), 3)
    affine = np.float32([[0.78, 0.06, 31.4], [-0.04, 0.81, 22.7]])
    roi_size = (240, 180)

    full = cv2.warpAffine(
        route,
        affine,
        roi_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    cropped, (offset_x, offset_y) = crop_route_overlay_content(route, black_threshold=16)
    cropped_affine = affine.copy()
    cropped_affine[:, 2] += cropped_affine[:, :2] @ np.float32([offset_x, offset_y])
    visible, (x, y, width, height) = warp_route_overlay_visible_region(
        cropped,
        cropped_affine,
        roi_size,
    )
    reconstructed = np.zeros_like(full)
    reconstructed[y : y + height, x : x + width] = visible

    assert np.array_equal(reconstructed, full)
    assert width * height < roi_size[0] * roi_size[1]


def test_route_warp_reports_empty_region_when_fully_offscreen() -> None:
    route = np.full((20, 30, 3), 255, dtype=np.uint8)
    affine = np.float32([[1.0, 0.0, 500.0], [0.0, 1.0, 500.0]])

    _image, visible_roi = warp_route_overlay_visible_region(route, affine, (200, 100))

    assert visible_roi == (0, 0, 0, 0)


def test_ambiguous_entry_images_resolve_relative_to_package_root(tmp_path: Path, monkeypatch) -> None:
    entry_dir = tmp_path / "assets" / "entry_templates"
    entry_dir.mkdir(parents=True)
    nightmare_entry_dir = entry_dir / "nightmare"
    nightmare_entry_dir.mkdir()
    required_map_ids = ("map_01", "map_18", "map_04", "map_16", "map_20", "map_21")
    for map_id in required_map_ids:
        number = int(map_id.split("_")[-1])
        (entry_dir / f"{number} entry.png").write_bytes(b"placeholder")
    (nightmare_entry_dir / "nightmare_17.png").write_bytes(b"placeholder")
    (nightmare_entry_dir / "nightmare_18.png").write_bytes(b"placeholder")

    unrelated_cwd = tmp_path / "unrelated"
    unrelated_cwd.mkdir()
    monkeypatch.chdir(unrelated_cwd)
    harness = object.__new__(GameMapIdentifierGUI)
    harness.project_config = SimpleNamespace(
        root_dir=tmp_path,
        app={
            "ambiguous_map_entry_dir": "assets/entry_templates",
            "nightmare_recognition_entry_template_dir": str(nightmare_entry_dir),
        },
    )

    assert harness._ambiguous_entry_dir() == entry_dir
    for map_id in required_map_ids:
        path = harness._ambiguous_entry_image_path(map_id)
        assert path is not None
        assert path.parent == entry_dir
    for map_id in ("nightmare_17", "nightmare_18"):
        path = harness._ambiguous_entry_image_path(map_id)
        assert path is not None
        assert path.parent == nightmare_entry_dir


def test_nightmare_17_18_are_manual_ambiguous_group() -> None:
    harness = object.__new__(GameMapIdentifierGUI)
    harness._ambiguous_map_groups = {
        "map_01_18": ("map_01", "map_18"),
        "map_04_16_20_21": ("map_04", "map_16", "map_20", "map_21"),
        "nightmare_17_18": ("nightmare_17", "nightmare_18"),
    }
    harness._ambiguous_map_ids = tuple(
        map_id for group in harness._ambiguous_map_groups.values() for map_id in group
    )
    summary = SimpleNamespace(best=SimpleNamespace(map_id="nightmare_17"))

    assert GameMapIdentifierGUI._is_ambiguous_family_present(harness, summary)
    assert GameMapIdentifierGUI._ambiguous_map_ids_for_summary(harness, summary) == (
        "nightmare_17",
        "nightmare_18",
    )


def test_nightmare_custom_cnn_labels_are_mapped_to_formal_runtime_structures() -> None:
    harness = SimpleNamespace(recognition_profile=NIGHTMARE_PROFILE)
    harness._recognition_runtime_map_id = lambda map_id: GameMapIdentifierGUI._recognition_runtime_map_id(harness, map_id)

    scores = GameMapIdentifierGUI._normalize_cnn_scores(
        harness,
        {
            "nightmare_custom_01": 0.4,
            "nightmare_custom_03": 0.8,
        },
    )

    assert scores["nightmare_22"] == 0.4
    assert scores["nightmare_24"] == 0.8
    assert "nightmare_14" not in scores


def test_game_map_toggle_display_names_support_mouse_and_any_virtual_key() -> None:
    assert game_map_toggle_display_name("right") == "鼠标右键"
    assert game_map_toggle_display_name("x2") == "鼠标侧键2"
    assert game_map_toggle_display_name("key:77:M") == "M"
    assert game_map_toggle_display_name("key:9:Tab") == "Tab"


def test_game_map_keyboard_binding_reports_program_hotkey_conflicts() -> None:
    harness = SimpleNamespace(
        _hotkeys={
            "recognize": "F8",
            "locate_current_floor": "key:71:G",
            "switch_layout": "key:71:G",
        }
    )

    assert GameMapIdentifierGUI._game_map_keyboard_conflict(harness, "F8") is not None
    assert GameMapIdentifierGUI._game_map_keyboard_conflict(harness, "g", 71) is not None
    assert GameMapIdentifierGUI._game_map_keyboard_conflict(harness, "F2") == "停止 SCALE 搜索"
    assert GameMapIdentifierGUI._game_map_keyboard_conflict(harness, "F3") == "返回上一步"
    assert GameMapIdentifierGUI._game_map_keyboard_conflict(harness, "Return") is None
    assert GameMapIdentifierGUI._game_map_keyboard_conflict(harness, "M") is None

    harness._hotkeys["recognize"] = "key:65:A"
    assert GameMapIdentifierGUI._game_map_keyboard_conflict(harness, "a", 65) is not None


def test_hotkey_bindings_support_full_keyboard_and_standard_mouse_buttons() -> None:
    assert hotkey_binding_identity("F8") == ("key", 0x77)
    assert hotkey_binding_identity("key:65:A") == ("key", 65)
    assert hotkey_binding_identity("key:9:Tab") == ("key", 9)
    assert hotkey_binding_identity("mouse:left") == ("mouse", "left")
    assert hotkey_binding_identity("mouse:x2") == ("mouse", "x2")
    assert hotkey_binding_display_name("mouse:x1") == "鼠标侧键1"
    assert hotkey_binding_display_name("key:32:Space") == "Space"


def test_custom_keyboard_hotkey_uses_saved_virtual_key() -> None:
    checked = []
    harness = SimpleNamespace(
        _hotkeys={"recognize": "key:65:A"},
        _is_global_key_down=lambda key: checked.append(key) or key == 65,
    )

    assert GameMapIdentifierGUI._is_hotkey_action_down(harness, "recognize")
    assert checked == [65]


def test_custom_mouse_hotkey_uses_saved_mouse_button() -> None:
    checked = []
    harness = SimpleNamespace(
        _hotkeys={"locate_current_floor": "mouse:x2"},
        _is_global_key_down=lambda key: checked.append(key) or key == 0x06,
    )

    assert GameMapIdentifierGUI._is_hotkey_action_down(harness, "locate_current_floor")
    assert checked == [0x06]


def test_custom_keyboard_hotkey_triggers_auto_floor_action() -> None:
    actions = []
    harness = SimpleNamespace(
        _hotkeys={"locate_current_floor": "key:65:A"},
        _location_key_down=False,
        _is_global_key_down=lambda key: key == 65,
        _trigger_hotkey_action=actions.append,
    )
    harness._is_hotkey_action_down = lambda action: GameMapIdentifierGUI._is_hotkey_action_down(
        harness, action
    )

    GameMapIdentifierGUI._poll_location_key(harness)

    assert actions == ["locate_current_floor"]
    assert harness._location_key_down


def test_custom_mouse_hotkey_triggers_layout_switch_action() -> None:
    actions = []
    harness = SimpleNamespace(
        _hotkeys={"switch_layout": "mouse:x1"},
        _layout_switch_key_down=False,
        _is_global_key_down=lambda key: key == 0x05,
        _trigger_hotkey_action=actions.append,
    )
    harness._is_hotkey_action_down = lambda action: GameMapIdentifierGUI._is_hotkey_action_down(
        harness, action
    )

    GameMapIdentifierGUI._poll_layout_switch_key(harness)

    assert actions == ["switch_layout"]
    assert harness._layout_switch_key_down


def test_focused_window_dispatches_custom_keyboard_hotkey() -> None:
    actions = []
    harness = SimpleNamespace(
        _hotkey_configuring=False,
        _hotkeys={"recognize": "key:65:A"},
        _can_return_to_variant_layout_selection=lambda: False,
        _action_for_hotkey_event=lambda keysym, keycode: GameMapIdentifierGUI._action_for_hotkey_event(
            harness, keysym, keycode
        ),
        _trigger_hotkey_action=actions.append,
    )

    result = GameMapIdentifierGUI._handle_tk_hotkey(
        harness,
        SimpleNamespace(keysym="a", keycode=65),
    )

    assert result == "break"
    assert actions == ["recognize"]


def test_loading_hotkeys_preserves_valid_keyboard_and_mouse_bindings() -> None:
    harness = SimpleNamespace(
        project_config=SimpleNamespace(
            app={
                "game_map_toggle_button": "right",
                "hotkeys": {
                    "recognize": "key:65:A",
                    "switch_layout": "mouse:x1",
                    "locate_current_floor": "key:9:Tab",
                },
            }
        )
    )

    loaded = GameMapIdentifierGUI._load_hotkeys(harness)

    for action, binding in harness.project_config.app["hotkeys"].items():
        assert loaded[action] == binding
    assert loaded["confirm_structure"] == "F4"


def test_loading_hotkeys_does_not_take_f4_from_an_existing_binding() -> None:
    harness = SimpleNamespace(
        project_config=SimpleNamespace(
            app={
                "game_map_toggle_button": "right",
                "hotkeys": {
                    "recognize": "F8",
                    "switch_layout": "F1",
                    "locate_current_floor": "F4",
                },
            }
        )
    )

    loaded = GameMapIdentifierGUI._load_hotkeys(harness)

    assert loaded["locate_current_floor"] == "F4"
    assert loaded["confirm_structure"] != "F4"


def test_loading_hotkeys_allows_structure_confirmation_to_share_enter() -> None:
    harness = SimpleNamespace(
        project_config=SimpleNamespace(
            app={
                "game_map_toggle_button": "right",
                "hotkeys": {
                    "recognize": "F8",
                    "confirm_structure": "key:13:Enter",
                    "switch_layout": "F1",
                    "locate_current_floor": "G",
                },
            }
        )
    )

    loaded = GameMapIdentifierGUI._load_hotkeys(harness)

    assert loaded["confirm_structure"] == "key:13:Enter"


def test_loading_hotkeys_replaces_conflicts_with_distinct_fallbacks() -> None:
    harness = SimpleNamespace(
        project_config=SimpleNamespace(
            app={
                "game_map_toggle_button": "key:65:A",
                "hotkeys": {
                    "recognize": "key:65:A",
                    "switch_layout": "F3",
                    "locate_current_floor": "key:13:Enter",
                },
            }
        )
    )

    loaded = GameMapIdentifierGUI._load_hotkeys(harness)
    identities = [hotkey_binding_identity(binding) for binding in loaded.values()]

    assert len(set(identities)) == len(HOTKEY_DEFAULTS)
    assert ("key", 65) not in identities
    assert ("key", 0x72) not in identities
    assert ("key", 13) in identities
    assert ("key", 27) not in identities


def test_route_overlay_cached_restore_reuses_last_rendered_geometry() -> None:
    overlay = RouteMapOverlayWindow.__new__(RouteMapOverlayWindow)
    overlay.photo = object()
    overlay._last_screen_roi = (100, 200, 320, 180)
    overlay.window = _FakeOverlayWidget()
    overlay.label = _FakeOverlayWidget()

    assert overlay.show_cached((120, 240, 320, 180))
    assert ("geometry", "320x180+120+240") in overlay.window.calls
    assert ("configure", {"image": overlay.photo}) in overlay.label.calls


def test_route_overlay_cached_restore_rejects_mismatched_size() -> None:
    overlay = RouteMapOverlayWindow.__new__(RouteMapOverlayWindow)
    overlay.photo = object()
    overlay._last_screen_roi = (100, 200, 320, 180)
    overlay.window = _FakeOverlayWidget()
    overlay.label = _FakeOverlayWidget()

    assert not overlay.show_cached((120, 240, 360, 180))
    assert overlay.window.calls == []
    assert overlay.label.calls == []


def test_native_route_overlay_bgra_uses_black_threshold_as_pixel_alpha() -> None:
    image = np.array(
        [
            [[0, 0, 0], [16, 16, 16], [17, 0, 0]],
            [[10, 20, 30], [255, 128, 64], [0, 0, 18]],
        ],
        dtype=np.uint8,
    )

    bgra = RouteMapOverlayWindow._native_overlay_bgra(
        image,
        image_is_rgb=True,
        threshold=16,
    )

    assert bgra.flags.c_contiguous
    assert bgra[:, :, 3].tolist() == [[0, 0, 255], [255, 255, 255]]
    assert bgra[1, 1, :3].tolist() == [64, 128, 255]


class _RouteSelectionHarness:
    def __init__(self, layouts: tuple[str, ...]) -> None:
        self._recognition_confirm_pending = True
        self._recognition_loop_active = False
        self._manual_map_select_active = False
        self._side_door_structure_confirmed = False
        self._layout_selection_locked = False
        self._first_location_map_zoom_pending = False
        self._active_route_layouts = layouts
        self._active_route_layout_index = 0
        self._active_floor_suffix = "1st"
        self._pending_alignment_map_id = None
        self._confirmed_alignment_map_id = None
        self.last_summary = SimpleNamespace(best=SimpleNamespace(map_id=layouts[0]))
        self.result_var = SimpleNamespace(set=lambda value: setattr(self, "result", value))
        self.status_var = SimpleNamespace(set=lambda value: setattr(self, "status", value))
        self.cheatsheet = SimpleNamespace(
            clear_click_handler=lambda: None,
            show_message=lambda message, title="": setattr(self, "sheet_message", (title, message)),
        )
        self.shown_layouts: list[str] = []

    def _set_ambiguous_choice_visible(self, _visible: bool) -> None:
        return None

    def _is_global_key_down(self, _key: int) -> bool:
        return False

    def _set_active_route_layouts(self, _map_id: str) -> None:
        return None

    def _active_route_layout_id(self):
        return self._active_route_layouts[self._active_route_layout_index]

    def _floor_map_id(self, map_id: str, floor: str) -> str:
        return f"{map_id}_{floor}"

    def _has_multiple_route_layouts(self) -> bool:
        return len(self._active_route_layouts) > 1

    def _show_active_route_layout(self) -> bool:
        self.shown_layouts.append(self._active_route_layout_id())
        return True


def test_accepting_single_layout_enables_location_without_running_alignment() -> None:
    harness = _RouteSelectionHarness(("map_02",))

    GameMapIdentifierGUI._accept_recognized_side_door_structure(harness)

    assert harness._side_door_structure_confirmed
    assert not harness._layout_selection_locked
    assert harness._confirmed_alignment_map_id == "map_02_1st"
    assert harness._first_location_map_zoom_pending
    assert harness.shown_layouts == ["map_02"]


def test_multiple_layouts_can_switch_and_locate_without_enter_lock() -> None:
    harness = _RouteSelectionHarness(("map_01", "map_18"))

    GameMapIdentifierGUI._accept_recognized_side_door_structure(harness)
    assert not harness._layout_selection_locked
    assert harness._confirmed_alignment_map_id == "map_01_1st"

    GameMapIdentifierGUI.cycle_side_door_layout(harness)
    assert harness._active_route_layout_index == 1
    assert harness._confirmed_alignment_map_id == "map_18_1st"

    GameMapIdentifierGUI.cycle_side_door_layout(harness)
    assert harness._active_route_layout_index == 0
    assert harness._confirmed_alignment_map_id == "map_01_1st"


def test_rejecting_side_door_structure_disables_location_and_requests_f8() -> None:
    harness = _RouteSelectionHarness(("map_02", "map_27"))

    GameMapIdentifierGUI._reject_recognized_side_door_structure(harness)

    assert not harness._side_door_structure_confirmed
    assert not harness._layout_selection_locked
    assert harness._confirmed_alignment_map_id is None
    assert harness._active_route_layouts == ()
    assert "F8" in harness.sheet_message[1]


def test_ambiguous_confirmation_expands_temporarily_and_dispatches_clicked_map() -> None:
    selected = []

    class Master:
        def winfo_screenheight(self):
            return 1440

        def winfo_screenwidth(self):
            return 2560

        def after_idle(self, callback):
            callback()

    class Preview:
        _font = CheatSheetWindow._font
        _draw_fitted_text = CheatSheetWindow._draw_fitted_text
        _wrap_text = CheatSheetWindow._wrap_text
        _text_width = CheatSheetWindow._text_width
        _line_height = CheatSheetWindow._line_height
        master = Master()
        project_config = SimpleNamespace(
            app={
                "cheatsheet_width": 553,
                "cheatsheet_height": 349,
                "cheatsheet_ambiguous_two_choice_height": 680,
            }
        )
        _temporary_size = None

        def set_click_handler(self, handler):
            self.handler = handler

        def clear_click_handler(self):
            self.handler = None

        def _render_image(self, image, title):
            self.rendered = image
            self.title = title

        def _force_interactive_input_mode(self):
            return None

    preview = Preview()
    CheatSheetWindow.show_image_confirmation_with_choices(
        preview,
        np.zeros((100, 100, 3), dtype=np.uint8),
        "structure?",
        np.zeros((100, 100, 3), dtype=np.uint8),
        [("map_16", (0, 0, 100, 100))],
        title="confirm",
        yes_text="yes",
        no_text="no",
        on_yes=lambda: None,
        on_no=lambda: None,
        on_choice=selected.append,
    )

    assert preview._temporary_size[0] == 553
    assert preview._temporary_size[1] == 680
    assert preview.project_config.app["cheatsheet_height"] == 349

    for x1, y1, x2, y2 in ((80, 520, 420, 625), (480, 520, 820, 625)):
        interior = preview.rendered[y1 + 8 : y2 - 8, x1 + 8 : x2 - 8]
        light_pixels = np.all(interior >= 220, axis=2)
        ys, xs = np.where(light_pixels)
        assert xs.size > 0
        assert abs((float(xs.min()) + float(xs.max())) / 2 - (interior.shape[1] - 1) / 2) <= 2
        assert abs((float(ys.min()) + float(ys.max())) / 2 - (interior.shape[0] - 1) / 2) <= 2

    assert preview.handler((450, 770))
    assert selected == ["map_16"]


def test_single_action_button_dispatches_click() -> None:
    clicked = []

    class Master:
        def after_idle(self, callback):
            callback()

    class Preview:
        _font = CheatSheetWindow._font
        _draw_fitted_text = CheatSheetWindow._draw_fitted_text
        _wrap_text = CheatSheetWindow._wrap_text
        _text_width = CheatSheetWindow._text_width
        _line_height = CheatSheetWindow._line_height
        master = Master()

        def set_click_handler(self, handler):
            self.handler = handler

        def clear_click_handler(self):
            self.handler = None

        def _render_image(self, image, title):
            self.rendered = image
            self.title = title

        def _force_interactive_input_mode(self):
            return None

    preview = Preview()
    CheatSheetWindow.show_action_button(
        preview,
        "lock layout first",
        title="location disabled",
        button_text="back",
        on_click=lambda: clicked.append("back"),
    )

    assert preview.handler((450, 405))
    assert clicked == ["back"]


def test_cheatsheet_click_uses_root_coordinates_without_focusing_main_window() -> None:
    handled_points = []
    focused = []

    class Window:
        def attributes(self, *_args):
            return None

        def winfo_rootx(self):
            return 100

        def winfo_rooty(self):
            return 200

    harness = SimpleNamespace(
        window=Window(),
        anchor=SimpleNamespace(attributes=lambda *_args: None),
        master=SimpleNamespace(focus_force=lambda: focused.append(True)),
        _click_handler=lambda point: handled_points.append(point) or True,
        _display_point_to_image_point=lambda x, y: (float(x), float(y)),
    )
    event = SimpleNamespace(x=999, y=999, x_root=130, y_root=245)

    result = CheatSheetWindow._handle_body_click(harness, event)

    assert result == "break"
    assert handled_points == [(30.0, 45.0)]
    assert focused == []


def test_interactive_cheatsheet_miss_does_not_raise_main_window() -> None:
    focused = []
    harness = SimpleNamespace(
        window=SimpleNamespace(
            attributes=lambda *_args: None,
            winfo_rootx=lambda: 100,
            winfo_rooty=lambda: 200,
        ),
        anchor=SimpleNamespace(attributes=lambda *_args: None),
        master=SimpleNamespace(focus_force=lambda: focused.append(True)),
        _click_handler=lambda _point: False,
        _display_point_to_image_point=lambda _x, _y: None,
    )
    event = SimpleNamespace(x=0, y=0, x_root=90, y_root=190)

    assert CheatSheetWindow._handle_body_click(harness, event) == "break"
    assert focused == []


def test_location_prompt_only_requires_side_door_confirmation() -> None:
    shown = {}
    statuses = []
    harness = SimpleNamespace(
        _recognition_confirm_pending=True,
        _side_door_structure_confirmed=False,
        _has_multiple_route_layouts=lambda: True,
        status_var=SimpleNamespace(set=statuses.append),
        cheatsheet=SimpleNamespace(
            show_message=lambda message, **kwargs: shown.update(message=message, fallback=True),
        ),
    )

    GameMapIdentifierGUI._show_layout_lock_required(harness, "F2")

    assert "确认当前侧门结构" in shown["message"]
    assert "fallback" in shown


def test_f3_returns_to_scale_research_sheet_from_focused_window() -> None:
    returned = []
    harness = SimpleNamespace(
        _hotkey_configuring=False,
        _can_return_to_variant_layout_selection=lambda: False,
        _can_return_to_scale_research_sheet=lambda: True,
        _return_to_scale_research_sheet=lambda: returned.append(True),
    )

    result = GameMapIdentifierGUI._handle_tk_hotkey(harness, SimpleNamespace(keysym="F3"))

    assert result == "break"
    assert returned == [True]


def test_f2_stops_active_scale_search_from_focused_window() -> None:
    stopped = []
    harness = SimpleNamespace(
        _hotkey_configuring=False,
        _scale_search_active=True,
        _stop_semantic_cv_scale_search=lambda: stopped.append(True),
    )

    result = GameMapIdentifierGUI._handle_tk_hotkey(harness, SimpleNamespace(keysym="F2"))

    assert result == "break"
    assert stopped == [True]


def test_confirm_structure_hotkey_accepts_pending_confirmation() -> None:
    accepted = []
    harness = SimpleNamespace(
        _hotkey_configuring=False,
        _hotkey_action_times={},
        _semantic_cv_scale_confirmation_pending=None,
        _recognition_confirm_pending=True,
        _accept_recognized_side_door_structure=lambda: accepted.append(True),
    )

    GameMapIdentifierGUI._trigger_hotkey_action(harness, "confirm_structure")

    assert accepted == [True]


def test_enter_shared_with_structure_confirmation_does_not_lock_layout() -> None:
    events = []
    harness = SimpleNamespace(
        _recognition_confirm_pending=True,
        _hotkeys={"confirm_structure": "key:13:Enter"},
        _trigger_hotkey_action=lambda action: events.append(("structure", action)),
        confirm_active_route_layout=lambda: events.append(("layout", "confirm")),
    )

    result = GameMapIdentifierGUI._handle_return_key(harness, SimpleNamespace())

    assert result == "break"
    assert events == [("structure", "confirm_structure")]


def test_global_f3_returns_once_per_key_press() -> None:
    returned = []
    pressed = [True, True, False]
    harness = SimpleNamespace(
        _variant_return_key_down=False,
        _is_global_key_down=lambda key: pressed.pop(0) if key == 0x72 else False,
        _can_return_to_variant_layout_selection=lambda: True,
        _return_to_variant_layout_selection=lambda: returned.append(True),
    )

    GameMapIdentifierGUI._poll_variant_return_key(harness)
    GameMapIdentifierGUI._poll_variant_return_key(harness)
    GameMapIdentifierGUI._poll_variant_return_key(harness)

    assert returned == [True]
    assert not harness._variant_return_key_down


def test_location_hotkey_toggles_map_then_waits_before_first_floor_location() -> None:
    calls = []

    class Harness:
        _active_route_overlay_request_id = None
        _route_overlay_request_id = 0
        _cancelled_route_overlay_request_id = 0
        _side_door_structure_confirmed = True
        _active_route_layout_id = staticmethod(lambda: "map_02")
        _first_location_map_zoom_pending = False
        project_config = SimpleNamespace(app={"game_map_open_stable_delay_ms": 100})
        route_overlay = SimpleNamespace(hide=lambda: calls.append("hide"))
        _route_overlay_dismiss_armed = True
        status_var = SimpleNamespace(set=lambda value: calls.append(("status", value)))

        def _send_game_map_toggle(self):
            calls.append("toggle")

        def after(self, delay, callback):
            calls.append(("after", delay, callback))

        def _cancel_route_overlay_generation(self):
            calls.append("cancel")

    harness = Harness()
    GameMapIdentifierGUI._request_map_location_after_toggle(harness, "1st")
    assert calls[0:2] == ["hide", "toggle"]
    assert calls[-1][0:2] == ("after", 100)
    assert harness._active_route_overlay_request_id == 1


def test_new_location_clears_stale_manual_scale_search_cancellation() -> None:
    calls = []

    class Harness:
        _active_route_overlay_request_id = None
        _route_overlay_request_id = 3
        _cancelled_route_overlay_request_id = 2
        _side_door_structure_confirmed = True
        _active_route_layout_id = staticmethod(lambda: "nightmare_04")
        _first_location_map_zoom_pending = False
        _scale_search_active = False
        _scale_search_cancel_requested = True
        _scale_search_stop_key_down = True
        project_config = SimpleNamespace(app={"game_map_open_stable_delay_ms": 0})
        route_overlay = SimpleNamespace(hide=lambda: calls.append("hide"))
        _route_overlay_dismiss_armed = False
        status_var = SimpleNamespace(set=lambda value: calls.append(("status", value)))

        def _send_game_map_toggle(self):
            calls.append("toggle")

        def after(self, _delay, callback):
            calls.append("after")
            callback()

        def _run_delayed_map_location(self, _floor, _request_id):
            calls.append("cv")

    harness = Harness()
    GameMapIdentifierGUI._request_map_location_after_toggle(harness, None)

    assert not harness._scale_search_cancel_requested
    assert not harness._scale_search_stop_key_down
    assert "toggle" in calls
    assert "cv" in calls


def test_first_location_after_f8_zooms_map_to_minimum_before_cv() -> None:
    calls = []

    class Harness:
        _active_route_overlay_request_id = None
        _route_overlay_request_id = 0
        _cancelled_route_overlay_request_id = 0
        _side_door_structure_confirmed = True
        _active_route_layout_id = staticmethod(lambda: "map_02")
        _first_location_map_zoom_pending = True
        project_config = SimpleNamespace(
            app={
                "game_map_open_stable_delay_ms": 25,
                "game_map_first_location_zoom_out_steps": 3,
                "game_map_first_location_zoom_interval_ms": 7,
                "game_map_first_location_zoom_settle_delay_ms": 11,
            }
        )
        route_overlay = SimpleNamespace(hide=lambda: calls.append("hide"))
        _route_overlay_dismiss_armed = True
        status_var = SimpleNamespace(set=lambda value: calls.append(("status", value)))

        def _send_game_map_toggle(self):
            calls.append("toggle")

        def _send_game_map_zoom_out_step(self):
            calls.append("wheel-down")

        def _run_first_location_map_zoom_out(self, floor_suffix, request_id, steps_remaining):
            GameMapIdentifierGUI._run_first_location_map_zoom_out(
                self,
                floor_suffix,
                request_id,
                steps_remaining,
            )

        def after(self, delay, callback):
            calls.append(("after", delay))
            callback()

        def _run_delayed_map_location(self, floor_suffix, request_id):
            calls.append(("cv", floor_suffix, request_id))

        def _cancel_route_overlay_generation(self):
            calls.append("cancel")

    harness = Harness()
    GameMapIdentifierGUI._request_map_location_after_toggle(harness, "2nd")

    assert calls.index("toggle") < calls.index("wheel-down") < calls.index(("cv", "2nd", 1))
    assert calls.count("wheel-down") == 3
    assert ("after", 25) in calls
    assert calls.count(("after", 7)) == 2
    assert ("after", 11) in calls
    assert not harness._first_location_map_zoom_pending

    calls.clear()
    GameMapIdentifierGUI._request_map_location_after_toggle(harness, "1st")

    assert "wheel-down" not in calls
    assert calls.index("toggle") < calls.index(("cv", "1st", 2))


def test_map_zoom_out_step_sends_negative_wheel_delta(monkeypatch) -> None:
    calls = []
    user32 = SimpleNamespace(mouse_event=lambda *args: calls.append(args))
    monkeypatch.setattr("src.gui.sys.platform", "win32")
    monkeypatch.setattr("src.gui.ctypes.windll", SimpleNamespace(user32=user32))

    GameMapIdentifierGUI._send_game_map_zoom_out_step(SimpleNamespace())

    assert calls == [(0x0800, 0, 0, 0xFFFFFF88, 0)]


def test_game_map_toggle_sends_configured_keyboard_key(monkeypatch) -> None:
    calls = []
    user32 = SimpleNamespace(keybd_event=lambda *args: calls.append(args))
    monkeypatch.setattr("src.gui.sys.platform", "win32")
    monkeypatch.setattr("src.gui.ctypes.windll", SimpleNamespace(user32=user32))
    harness = SimpleNamespace(project_config=SimpleNamespace(app={"game_map_toggle_button": "key:77:M"}))

    GameMapIdentifierGUI._send_game_map_toggle(harness)

    assert calls == [(77, 0, 0, 0), (77, 0, 0x0002, 0)]


def test_game_map_toggle_sends_configured_mouse_side_button(monkeypatch) -> None:
    calls = []
    user32 = SimpleNamespace(mouse_event=lambda *args: calls.append(args))
    monkeypatch.setattr("src.gui.sys.platform", "win32")
    monkeypatch.setattr("src.gui.ctypes.windll", SimpleNamespace(user32=user32))
    harness = SimpleNamespace(project_config=SimpleNamespace(app={"game_map_toggle_button": "x1"}))

    GameMapIdentifierGUI._send_game_map_toggle(harness)

    assert calls == [(0x0080, 0, 0, 1, 0), (0x0100, 0, 0, 1, 0)]


def test_game_map_toggle_down_uses_configured_keyboard_key() -> None:
    checked = []
    harness = SimpleNamespace(
        project_config=SimpleNamespace(app={"game_map_toggle_button": "key:77:M"}),
        _is_global_key_down=lambda key: checked.append(key) or key == 77,
    )

    assert GameMapIdentifierGUI._is_game_map_toggle_down(harness)
    assert checked == [77]


def test_game_map_toggle_down_uses_configured_mouse_side_button() -> None:
    checked = []
    harness = SimpleNamespace(
        project_config=SimpleNamespace(app={"game_map_toggle_button": "x2"}),
        _is_global_key_down=lambda key: checked.append(key) or key == 0x06,
    )

    assert GameMapIdentifierGUI._is_game_map_toggle_down(harness)
    assert checked == [0x06]


def test_overlay_dismiss_uses_configured_map_toggle_edge() -> None:
    cancelled = []
    harness = SimpleNamespace(
        _route_overlay_dismiss_key_down=False,
        _route_overlay_escape_key_down=False,
        _route_overlay_dismiss_armed=True,
        _active_route_overlay_request_id=None,
        _is_game_map_toggle_down=lambda: True,
        _is_global_key_down=lambda key: False,
        _cancel_route_overlay_generation=lambda: cancelled.append(True),
    )

    GameMapIdentifierGUI._poll_route_overlay_dismiss_key(harness)

    assert cancelled == [True]
    assert harness._route_overlay_dismiss_key_down


def test_overlay_dismiss_consumes_close_latched_during_cv_after_key_release() -> None:
    cancelled = []
    harness = SimpleNamespace(
        _route_overlay_dismiss_key_down=False,
        _route_overlay_escape_key_down=False,
        _route_overlay_dismiss_armed=True,
        _active_route_overlay_request_id=None,
        _route_overlay_visible_request_id=7,
        _route_overlay_close_detected_request_id=7,
        _is_game_map_toggle_down=lambda: False,
        _is_global_key_down=lambda key: False,
        _cancel_route_overlay_generation=lambda: cancelled.append(True),
    )

    GameMapIdentifierGUI._poll_route_overlay_dismiss_key(harness)

    assert cancelled == [True]


def test_cancelling_overlay_clears_visible_and_latched_request_ids() -> None:
    hidden = []
    harness = SimpleNamespace(
        _active_route_overlay_request_id=None,
        _cancelled_route_overlay_request_id=3,
        _route_overlay_visible_request_id=3,
        _route_overlay_close_detected_request_id=3,
        _route_overlay_dismiss_armed=True,
        _overlay_scale_research_context={"map_id": "map_02_1st"},
        route_overlay=SimpleNamespace(hide=lambda: hidden.append(True)),
        cheatsheet=SimpleNamespace(clear_bottom_action=lambda: None),
    )

    GameMapIdentifierGUI._cancel_route_overlay_generation(harness)

    assert hidden == [True]
    assert harness._route_overlay_visible_request_id is None
    assert harness._route_overlay_close_detected_request_id is None


def test_route_version_change_resets_the_old_overlay_session() -> None:
    events = []
    close_event = threading.Event()
    close_event.set()
    harness = SimpleNamespace(
        _active_route_overlay_request_id=12,
        _cancelled_route_overlay_request_id=4,
        _route_overlay_visible_request_id=12,
        _route_overlay_close_detected_request_id=12,
        _route_overlay_dismiss_armed=True,
        _overlay_scale_research_context={"map_id": "nightmare_05_1st"},
        _route_overlay_close_requested=close_event,
        _route_overlay_cancel_reason="unspecified",
        _route_overlay_dismiss_key_down=False,
        _route_overlay_escape_key_down=False,
        route_overlay=SimpleNamespace(
            hide=lambda: events.append("hide"),
            reset=lambda: events.append("reset"),
        ),
        cheatsheet=SimpleNamespace(clear_bottom_action=lambda: events.append("clear_action")),
        _is_game_map_toggle_down=lambda: True,
        _is_global_key_down=lambda key: key == 0x1B,
    )
    harness._cancel_route_overlay_generation = lambda: GameMapIdentifierGUI._cancel_route_overlay_generation(harness)

    GameMapIdentifierGUI._reset_route_overlay_for_route_version_change(harness)

    assert harness._active_route_overlay_request_id is None
    assert harness._cancelled_route_overlay_request_id == 12
    assert harness._route_overlay_visible_request_id is None
    assert harness._route_overlay_close_detected_request_id is None
    assert not harness._route_overlay_dismiss_armed
    assert not close_event.is_set()
    assert harness._route_overlay_dismiss_key_down
    assert harness._route_overlay_escape_key_down
    assert events == ["hide", "clear_action", "reset"]


def test_location_hotkey_is_blocked_before_variant_layout_lock() -> None:
    calls = []
    harness = SimpleNamespace(
        _side_door_structure_confirmed=False,
        _active_route_layout_id=lambda: None,
        _show_layout_lock_required=lambda hotkey: calls.append(("blocked", hotkey)),
        _send_game_map_toggle=lambda: calls.append("toggle"),
    )

    GameMapIdentifierGUI._request_map_location_after_toggle(harness, "1st")

    assert calls == [("blocked", "G")]


def test_cancelled_delayed_location_never_runs() -> None:
    calls = []
    harness = SimpleNamespace(
        _cancelled_route_overlay_request_id=3,
        _active_route_overlay_request_id=3,
        _request_second_floor_location=lambda: calls.append("second"),
        relocate_player_marker=lambda: calls.append("first"),
        _start_route_overlay_close_monitor=lambda _request_id: calls.append("monitor"),
    )
    GameMapIdentifierGUI._run_delayed_map_location(harness, "1st", 3)
    assert calls == []
    assert harness._active_route_overlay_request_id is None


def test_semantic_cv_fixed_scale_uses_exact_layout_value() -> None:
    app = {
        "semantic_cv_fixed_scale": 0.67,
        "semantic_cv_per_layout_scales": {"map_14_1st": 0.668766},
    }
    assert semantic_cv_fixed_scale_for_map(app, "map_14_1st") == 0.668766
    assert semantic_cv_fixed_scale_for_map(app, "map_24_1st") is None


def test_semantic_cv_fixed_scale_uses_exact_second_floor_value() -> None:
    app = {
        "semantic_cv_per_layout_scales": {"map_22_1st": 0.66, "map_23_1st": 0.64301, "map_28_1st": 0.605314},
    }
    assert semantic_cv_fixed_scale_for_map(app, "map_22_1st") == 0.66
    assert semantic_cv_fixed_scale_for_map(app, "map_23_1st") == 0.64301
    assert semantic_cv_fixed_scale_for_map(app, "map_28_1st") == 0.605314


def test_semantic_cv_fixed_scale_resolves_relative_table_from_runtime_root(tmp_path: Path) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "per_layout_semantic_cv_scales.json").write_text(
        '{"layouts":{"map_07_2nd":{"scale":0.628}}}',
        encoding="utf-8",
    )
    app = {
        "semantic_cv_per_layout_scales": {},
        "semantic_cv_per_layout_scale_path": "config/per_layout_semantic_cv_scales.json",
    }

    assert semantic_cv_fixed_scale_for_map(app, "map_07_2nd", tmp_path) == 0.628


def test_nightmare_fixed_scale_accepts_map_prefix_alias(tmp_path: Path) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "nightmare_scales.json").write_text(
        json.dumps({"layouts": {"nightmare_19_b1": {"scale": 1.1709703049646993}}}),
        encoding="utf-8",
    )
    app = scale_profile_app_config(
        {"nightmare_semantic_cv_per_layout_scale_path": "config/nightmare_scales.json"},
        "nightmare",
    )

    assert semantic_cv_fixed_scale_for_map(app, "map_19_b1", tmp_path) == pytest.approx(1.1709703049646993)


def test_semantic_cv_scale_manager_record_prefers_active_roi_record(tmp_path: Path) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "baseline.json").write_text(
        json.dumps({"layouts": {"map_07_2nd": {"scale": 0.628}}}),
        encoding="utf-8",
    )
    (config_dir / "confirmed.json").write_text(
        json.dumps(
            {
                "layouts": {
                    "map_07_2nd": {
                        "900x812": {"scale": 0.79, "confirmed_at": "2026-09-13T10:00:00+0800"},
                        "1106x999": {"scale": 0.834, "confirmed_at": "2026-09-14T10:00:00+0800"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    app = {
        "alignment_reference_capture_size": [2560, 1440],
        "semantic_cv_reference_map_roi_size": [1474, 1332],
        "semantic_cv_per_layout_scale_path": "config/baseline.json",
        "semantic_cv_confirmed_scale_path": "config/confirmed.json",
    }

    record = semantic_cv_scale_manager_record_for_map(
        tmp_path,
        app,
        "map_07_2nd",
        (1106, 999),
        (1920, 1080),
    )

    assert record is not None
    assert record.kind == "confirmed"
    assert record.resolution == "1106x999"
    assert record.scale == 0.834


def test_nightmare_scale_manager_record_accepts_map_prefix_alias(tmp_path: Path) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "nightmare_baseline.json").write_text(
        json.dumps({"layouts": {"nightmare_20_2nd": {"scale": 1.125553270513128}}}),
        encoding="utf-8",
    )
    (config_dir / "nightmare_confirmed.json").write_text(json.dumps({"layouts": {}}), encoding="utf-8")
    app = scale_profile_app_config(
        {
            "alignment_reference_capture_size": [2560, 1440],
            "semantic_cv_reference_map_roi_size": [1474, 1332],
            "nightmare_semantic_cv_per_layout_scale_path": "config/nightmare_baseline.json",
            "nightmare_semantic_cv_confirmed_scale_path": "config/nightmare_confirmed.json",
        },
        "nightmare",
    )

    record = semantic_cv_scale_manager_record_for_map(tmp_path, app, "map_20_2nd", (1474, 1332), (2560, 1440))

    assert record is not None
    assert record.kind == "baseline"
    assert record.map_id == "nightmare_20_2nd"
    assert record.scale == pytest.approx(1.125553270513128)


def test_semantic_cv_resolution_multiplier_uses_reference_map_roi_size() -> None:
    app = {
        "alignment_map_roi_key": "alignment_map_roi",
        "alignment_map_roi": [0, 0, 1474, 1332],
    }
    multiplier = semantic_cv_resolution_scale_multiplier(app, (1106, 999))
    assert abs(multiplier - 1.333) < 0.002


def test_reference_screen_uses_available_base_scale_directly() -> None:
    app = {"alignment_reference_capture_size": [2560, 1440]}

    assert semantic_cv_uses_reference_screen_base_scale(app, (2560, 1440), 0.7509118476834682)


def test_padded_reference_canvas_uses_available_base_scale_directly() -> None:
    app = {"alignment_reference_capture_size": [2560, 1440]}

    assert semantic_cv_uses_reference_screen_base_scale(app, (2560, 1600), 0.7509118476834682)


def test_reference_screen_still_searches_when_base_scale_is_missing() -> None:
    app = {"alignment_reference_capture_size": [2560, 1440]}

    assert not semantic_cv_uses_reference_screen_base_scale(app, (2560, 1440), None)


def test_non_reference_screen_does_not_use_unscaled_base_scale() -> None:
    app = {"alignment_reference_capture_size": [2560, 1440]}

    assert not semantic_cv_uses_reference_screen_base_scale(app, (1920, 1080), 0.7509118476834682)


def test_scale_confirmation_only_runs_on_initial_floor_location_or_retry() -> None:
    completed = set()
    retry = set()

    assert semantic_cv_requires_initial_scale_confirmation(completed, retry, "1st")
    completed.add("1st")
    assert not semantic_cv_requires_initial_scale_confirmation(completed, retry, "1st")
    assert semantic_cv_requires_initial_scale_confirmation(completed, retry, "2nd")
    retry.add("1st")
    assert semantic_cv_requires_initial_scale_confirmation(completed, retry, "1st")


def test_scale_search_shows_dedicated_stationary_map_progress_sheet() -> None:
    shown = {}

    class Status:
        def __init__(self) -> None:
            self.value = ""

        def set(self, value: str) -> None:
            self.value = value

    status = Status()
    harness = SimpleNamespace(
        status_var=status,
        _manual_scale_research_return_content=None,
        cheatsheet=SimpleNamespace(
            _last_content=("image", ("route", "map_02_1st")),
            show_action_button=lambda message, **kwargs: shown.update(message=message, **kwargs),
        ),
        _stop_semantic_cv_scale_search=lambda: None,
    )

    GameMapIdentifierGUI._show_semantic_cv_scale_search_progress(
        harness,
        "map_02_1st",
        "1st",
        "unconfigured_search",
    )

    assert shown
    assert "正在首次搜索 map_02_1st 一楼的 SCALE" in shown["message"]
    assert "保持游戏地图开启，不要移动地图或玩家" in shown["message"]
    assert "是否确认保存 SCALE" in shown["message"]
    assert shown["button_text"] == "停止搜索（F2）"
    assert harness._scale_search_active
    assert harness._active_scale_search_return_content == ("image", ("route", "map_02_1st"))
    assert "正在首次搜索 map_02_1st 一楼 SCALE" in status.value


def test_stopping_scale_search_restores_route_and_stops_worker() -> None:
    events = []
    statuses = []
    content = ("image_with_message", ("route", "nightmare_08_b1", "footer", True))
    harness = SimpleNamespace(
        _scale_search_active=True,
        _scale_search_cancel_requested=False,
        _active_scale_search_map_id="nightmare_08_b1",
        _active_scale_search_floor="b1",
        _active_scale_search_return_content=content,
        _active_route_overlay_request_id=17,
        _cancelled_route_overlay_request_id=4,
        _semantic_cv_scale_confirmation_pending={"pending": True},
        _scale_research_return_context=None,
        _route_overlay_dismiss_armed=True,
        _overlay_scale_research_context={"map_id": "nightmare_08_b1"},
        _stop_semantic_cv_worker=lambda: events.append("worker_stopped"),
        route_overlay=SimpleNamespace(hide=lambda: events.append("overlay_hidden")),
        cheatsheet=SimpleNamespace(
            restore_content=lambda value: events.append(("restored", value)),
            show_message=lambda *args, **kwargs: events.append("message"),
        ),
        status_var=SimpleNamespace(set=statuses.append),
        _hotkeys={"locate_current_floor": "G"},
    )
    harness._can_return_to_scale_research_sheet = lambda: GameMapIdentifierGUI._can_return_to_scale_research_sheet(harness)
    harness._return_to_scale_research_sheet = lambda: GameMapIdentifierGUI._return_to_scale_research_sheet(harness)

    GameMapIdentifierGUI._stop_semantic_cv_scale_search(harness)

    assert harness._scale_search_cancel_requested
    assert not harness._scale_search_active
    assert harness._cancelled_route_overlay_request_id == 17
    assert harness._semantic_cv_scale_confirmation_pending is None
    assert "worker_stopped" in events
    assert ("restored", content) in events
    assert "已停止" in statuses[-1]


def test_paused_program_blocks_recognition_and_location_hotkeys() -> None:
    statuses = []
    harness = SimpleNamespace(
        _hotkey_configuring=False,
        _program_paused=True,
        _hotkey_action_times={},
        status_var=SimpleNamespace(set=statuses.append),
        request_recognition_start=lambda **kwargs: (_ for _ in ()).throw(AssertionError("recognition started")),
        _request_map_location_after_toggle=lambda *_args: (_ for _ in ()).throw(AssertionError("location started")),
    )

    GameMapIdentifierGUI._trigger_hotkey_action(harness, "recognize")
    GameMapIdentifierGUI._trigger_hotkey_action(harness, "locate_current_floor")

    assert len(statuses) == 2
    assert all("暂停锁定" in value for value in statuses)


def test_semantic_cv_adaptive_window_is_centered_on_resolution_prediction() -> None:
    predicted, minimum, maximum = semantic_cv_adaptive_scale_window(0.667558, 4.0 / 3.0, 0.20)
    assert abs(predicted - 0.8900773333333333) < 1e-9
    assert abs(minimum - predicted * 0.8) < 1e-9
    assert abs(maximum - predicted * 1.2) < 1e-9


def test_unconfigured_scale_window_scales_legacy_range_for_current_roi() -> None:
    app = {
        "alignment_map_roi_key": "alignment_map_roi",
        "alignment_map_roi": [0, 0, 1474, 1332],
        "semantic_cv_unconfigured_base_scale_min": 0.5,
        "semantic_cv_unconfigured_base_scale_max": 0.8,
    }
    minimum, maximum, multiplier = semantic_cv_unconfigured_scale_window(app, (1106, 999))

    assert abs(multiplier - 1.333) < 0.002
    assert abs(minimum - 0.5 * multiplier) < 1e-9
    assert abs(maximum - 0.8 * multiplier) < 1e-9


def test_unconfigured_scale_window_keeps_legacy_range_on_reference_roi() -> None:
    app = {
        "alignment_map_roi_key": "alignment_map_roi",
        "alignment_map_roi": [0, 0, 1474, 1332],
    }
    minimum, maximum, multiplier = semantic_cv_unconfigured_scale_window(app, (1474, 1332))

    assert multiplier == 1.0
    assert minimum == 0.5
    assert maximum == 0.8


def test_unconfigured_scale_window_supports_nightmare_floor_ranges() -> None:
    app = {
        "alignment_map_roi_key": "alignment_map_roi",
        "alignment_map_roi": [0, 0, 1474, 1332],
        "semantic_cv_unconfigured_scale_ranges": {
            "b1": {"min": 0.90, "max": 3.05, "step": 0.03},
        },
    }

    minimum, maximum, multiplier = semantic_cv_unconfigured_scale_window(
        app,
        (1106, 999),
        "b1",
    )

    assert abs(multiplier - 1.333) < 0.002
    assert abs(minimum - 0.90 * multiplier) < 1e-9
    assert abs(maximum - 3.05 * multiplier) < 1e-9
    assert semantic_cv_unconfigured_scale_step(app, "b1") == 0.03


def test_estimated_layout_scale_window_precedes_floor_fallback(tmp_path: Path) -> None:
    path = tmp_path / "config" / "nightmare_estimated_ranges.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps(
            {
                "layouts": {
                    "nightmare_08_b1": {
                        "min": 2.04,
                        "max": 2.59,
                        "step": 0.02,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    app = {
        "alignment_map_roi_key": "alignment_map_roi",
        "alignment_map_roi": [0, 0, 1474, 1332],
        "semantic_cv_estimated_scale_ranges_path": "config/nightmare_estimated_ranges.json",
    }

    window = semantic_cv_estimated_scale_window_for_map(
        tmp_path,
        app,
        "NIGHTMARE_08_B1",
        (1106, 999),
    )

    assert window is not None
    minimum, maximum, step, multiplier = window
    assert abs(multiplier - 1.333) < 0.002
    assert abs(minimum - 2.04 * multiplier) < 1e-9
    assert abs(maximum - 2.59 * multiplier) < 1e-9
    assert abs(step - 0.02 * multiplier) < 1e-9


def test_nightmare_estimated_scale_window_accepts_map_prefix_alias(tmp_path: Path) -> None:
    path = tmp_path / "config" / "nightmare_estimated_ranges.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps({"layouts": {"nightmare_19_2nd": {"min": 0.95, "max": 1.05, "step": 0.02}}}),
        encoding="utf-8",
    )
    app = scale_profile_app_config(
        {"nightmare_semantic_cv_estimated_scale_ranges_path": "config/nightmare_estimated_ranges.json"},
        "nightmare",
    )

    window = semantic_cv_estimated_scale_window_for_map(tmp_path, app, "map_19_2nd", (1474, 1332))

    assert window == pytest.approx((0.95, 1.05, 0.02, 1.0))


def test_missing_estimated_scale_window_can_fall_back_to_unconfigured_range(tmp_path: Path) -> None:
    path = tmp_path / "config" / "nightmare_estimated_ranges.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"layouts": {}}), encoding="utf-8")
    app = scale_profile_app_config(
        {
            "nightmare_semantic_cv_estimated_scale_ranges_path": "config/nightmare_estimated_ranges.json",
            "nightmare_semantic_cv_estimated_scale_ranges_required": True,
            "semantic_cv_unconfigured_base_scale_min": 0.5,
            "semantic_cv_unconfigured_base_scale_max": 0.8,
        },
        "nightmare",
    )

    assert semantic_cv_estimated_scale_window_for_map(tmp_path, app, "map_21_2nd", (1474, 1332)) is None
    assert semantic_cv_unconfigured_scale_window(app, (1474, 1332), "2nd") == pytest.approx((0.8, 1.6, 1.0))


def test_semantic_cv_scale_cache_is_floor_and_roi_specific() -> None:
    first = semantic_cv_scale_cache_key("map_02_1st", (1106, 999))
    second = semantic_cv_scale_cache_key("map_02_2nd", (1106, 999))
    resized = semantic_cv_scale_cache_key("map_02_1st", (1474, 1332))
    assert first != second
    assert first != resized


def test_confirmed_scale_is_persistent_and_exactly_roi_specific(tmp_path: Path) -> None:
    path = tmp_path / "confirmed_scales.json"
    save_semantic_cv_confirmed_scale(path, "map_02_1st", (1106, 999), 0.8347)
    save_semantic_cv_confirmed_scale(path, "map_02_2nd", (1106, 999), 0.7912)

    assert semantic_cv_confirmed_scale_for_map(path, "MAP_02_1ST", (1106, 999)) == 0.8347
    assert semantic_cv_confirmed_scale_for_map(path, "map_02_2nd", (1106, 999)) == 0.7912
    assert semantic_cv_confirmed_scale_for_map(path, "map_02_1st", (1474, 1332)) is None
    assert semantic_cv_confirmed_scale_for_map(path, "map_03_1st", (1106, 999)) is None


def test_accepting_scale_persists_and_populates_session_cache(tmp_path: Path) -> None:
    path = tmp_path / "confirmed_scales.json"
    pending = {
        "map_id": "map_02_1st",
        "floor": "1st",
        "roi_size": [1106, 999],
        "scale": 0.8347,
        "base_scale": 0.66776,
        "return_content": None,
    }

    class Value:
        def set(self, value):
            self.value = value

    harness = SimpleNamespace(
        _semantic_cv_scale_confirmation_pending=pending,
        _semantic_cv_scale_cache={},
        _semantic_cv_device_multiplier_cache={},
        _semantic_cv_scale_retry_floors={"1st"},
        _confirmed_semantic_cv_scale_path=lambda: path,
        cheatsheet=SimpleNamespace(restore_content=lambda _content: None, show_message=lambda *_args, **_kwargs: None),
        status_var=Value(),
    )
    GameMapIdentifierGUI._accept_semantic_cv_scale_confirmation(harness, pending)

    assert semantic_cv_confirmed_scale_for_map(path, "map_02_1st", (1106, 999)) == 0.8347
    assert harness._semantic_cv_scale_cache[("map_02_1st", 1106, 999)] == 0.8347
    assert "1st" not in harness._semantic_cv_scale_retry_floors
    assert harness._semantic_cv_scale_confirmation_pending is None


def test_rejecting_scale_hides_overlay_and_arms_floor_retry() -> None:
    pending = {
        "map_id": "map_02_2nd",
        "floor": "2nd",
        "roi_size": [1106, 999],
        "scale": 0.7912,
    }
    events = []

    class Value:
        def set(self, value):
            self.value = value

    harness = SimpleNamespace(
        _semantic_cv_scale_confirmation_pending=pending,
        _semantic_cv_scale_cache={("map_02_2nd", 1106, 999): 0.7912},
        _semantic_cv_device_multiplier_cache={("map_02", 1106, 999): 1.2},
        _semantic_cv_scale_retry_floors=set(),
        route_overlay=SimpleNamespace(hide=lambda: events.append("hidden")),
        cheatsheet=SimpleNamespace(show_message=lambda *_args, **_kwargs: events.append("message")),
        status_var=Value(),
        _hotkeys={"locate_current_floor": "G"},
    )
    GameMapIdentifierGUI._reject_semantic_cv_scale_confirmation(harness, pending)

    assert harness._semantic_cv_scale_cache == {}
    assert harness._semantic_cv_device_multiplier_cache == {("map_02", 1106, 999): 1.2}
    assert harness._semantic_cv_scale_retry_floors == {"2nd"}
    assert harness._semantic_cv_scale_confirmation_pending is None
    assert events == ["hidden", "message"]


def test_rejecting_manual_scale_search_offers_f3_route_return() -> None:
    pending = {
        "map_id": "map_02_1st",
        "floor": "1st",
        "roi_size": [1106, 999],
        "scale": 0.7912,
        "manual_overlay_research": True,
        "manual_research_return_content": ("image_with_bottom_action", ("route",)),
    }
    shown = {}

    class Value:
        def set(self, value):
            self.value = value

    harness = SimpleNamespace(
        _semantic_cv_scale_confirmation_pending=pending,
        _semantic_cv_scale_cache={("map_02_1st", 1106, 999): 0.7912},
        _semantic_cv_device_multiplier_cache={},
        _semantic_cv_scale_retry_floors=set(),
        _scale_research_return_context=None,
        route_overlay=SimpleNamespace(hide=lambda: None),
        cheatsheet=SimpleNamespace(show_action_button=lambda *args, **kwargs: shown.update(args=args, **kwargs)),
        status_var=Value(),
        _hotkeys={"locate_current_floor": "G"},
        _return_to_scale_research_sheet=lambda: None,
    )

    GameMapIdentifierGUI._reject_semantic_cv_scale_confirmation(harness, pending)

    assert harness._scale_research_return_context["map_id"] == "map_02_1st"
    assert shown["button_text"] == "返回路线图（F3）"


def test_rejecting_initial_scale_search_offers_f3_route_return() -> None:
    pending = {
        "map_id": "map_02_1st",
        "floor": "1st",
        "roi_size": [1106, 999],
        "scale": 0.7912,
        "return_content": ("image_with_message", ("route", "map_02_1st", "footer", True)),
    }
    shown = {}

    class Value:
        def set(self, value):
            self.value = value

    harness = SimpleNamespace(
        _semantic_cv_scale_confirmation_pending=pending,
        _semantic_cv_scale_cache={("map_02_1st", 1106, 999): 0.7912},
        _semantic_cv_device_multiplier_cache={},
        _semantic_cv_scale_retry_floors=set(),
        _scale_research_return_context=None,
        route_overlay=SimpleNamespace(hide=lambda: None),
        cheatsheet=SimpleNamespace(show_action_button=lambda *args, **kwargs: shown.update(args=args, **kwargs)),
        status_var=Value(),
        _hotkeys={"locate_current_floor": "G"},
        _return_to_scale_research_sheet=lambda: None,
    )

    GameMapIdentifierGUI._reject_semantic_cv_scale_confirmation(harness, pending)

    assert harness._scale_research_return_context["map_id"] == "map_02_1st"
    assert harness._scale_research_return_context["content"] == pending["return_content"]
    assert shown["button_text"] == "返回路线图（F3）"


def test_return_to_scale_research_sheet_restores_route_without_stale_action() -> None:
    restored = []
    statuses = []
    on_click = lambda: None
    content = (
        "image_with_bottom_action",
        ("route", "map_02_1st", "footer", True, "research", on_click),
    )
    harness = SimpleNamespace(
        _scale_research_return_context={
            "map_id": "map_02_1st",
            "floor_suffix": "1st",
            "content": content,
        },
        _route_overlay_dismiss_armed=False,
        _overlay_scale_research_context=None,
        cheatsheet=SimpleNamespace(restore_content=restored.append),
        status_var=SimpleNamespace(set=statuses.append),
        _hotkeys={"locate_current_floor": "G"},
    )
    harness._can_return_to_scale_research_sheet = lambda: GameMapIdentifierGUI._can_return_to_scale_research_sheet(harness)

    GameMapIdentifierGUI._return_to_scale_research_sheet(harness)

    assert restored == [("image_with_message", ("route", "map_02_1st", "footer", True))]
    assert not harness._route_overlay_dismiss_armed
    assert harness._overlay_scale_research_context is None
    assert harness._scale_research_return_context is None
    assert "G" in statuses[-1]


def test_basement_can_return_to_scale_research_sheet_by_button_or_f3() -> None:
    restored = []
    statuses = []
    content = (
        "image_with_message",
        ("route", "nightmare_07_b1", "footer", True),
    )
    harness = SimpleNamespace(
        _hotkey_configuring=False,
        _can_return_to_variant_layout_selection=lambda: False,
        _scale_research_return_context={
            "map_id": "nightmare_07_b1",
            "floor_suffix": "b1",
            "content": content,
        },
        _route_overlay_dismiss_armed=False,
        _overlay_scale_research_context=None,
        cheatsheet=SimpleNamespace(restore_content=restored.append),
        status_var=SimpleNamespace(set=statuses.append),
        _hotkeys={"locate_current_floor": "G"},
    )
    harness._can_return_to_scale_research_sheet = lambda: GameMapIdentifierGUI._can_return_to_scale_research_sheet(harness)
    harness._return_to_scale_research_sheet = lambda: GameMapIdentifierGUI._return_to_scale_research_sheet(harness)

    assert harness._can_return_to_scale_research_sheet()
    assert GameMapIdentifierGUI._handle_tk_hotkey(harness, SimpleNamespace(keysym="F3")) == "break"
    assert restored == [content]
    assert harness._scale_research_return_context is None
    assert "nightmare_07_b1" in statuses[-1]


def test_rejecting_basement_scale_button_restores_route_sheet() -> None:
    content = (
        "image_with_message",
        ("route", "nightmare_07_b1", "footer", True),
    )
    pending = {
        "map_id": "nightmare_07_b1",
        "floor": "b1",
        "roi_size": [1474, 1332],
        "scale": 0.54,
        "return_content": content,
    }
    shown = {}
    restored = []
    harness = SimpleNamespace(
        _semantic_cv_scale_confirmation_pending=pending,
        _semantic_cv_scale_cache={("nightmare_07_b1", 1474, 1332): 0.54},
        _semantic_cv_device_multiplier_cache={},
        _semantic_cv_scale_retry_floors=set(),
        _scale_research_return_context=None,
        _route_overlay_dismiss_armed=False,
        _overlay_scale_research_context=None,
        route_overlay=SimpleNamespace(hide=lambda: None),
        cheatsheet=SimpleNamespace(
            show_action_button=lambda *args, **kwargs: shown.update(args=args, **kwargs),
            restore_content=restored.append,
        ),
        status_var=SimpleNamespace(set=lambda _value: None),
        _hotkeys={"locate_current_floor": "G"},
    )
    harness._can_return_to_scale_research_sheet = lambda: GameMapIdentifierGUI._can_return_to_scale_research_sheet(harness)
    harness._return_to_scale_research_sheet = lambda: GameMapIdentifierGUI._return_to_scale_research_sheet(harness)

    GameMapIdentifierGUI._reject_semantic_cv_scale_confirmation(harness, pending)
    shown["on_click"]()

    assert restored == [content]
    assert harness._scale_research_return_context is None
    assert harness._semantic_cv_scale_retry_floors == {"b1"}


def test_f8_starts_a_new_scale_cache_session() -> None:
    calls = []
    sheet_events = []
    harness = SimpleNamespace(
        _confirmed_alignment_map_id="map_02_1st",
        _last_unknown_anchor=(1.0, 2.0),
        _first_floor_side_door_constraint_active=True,
        _semantic_cv_scale_cache={("map_02_1st", 1106, 999): 0.8347},
        _semantic_cv_device_multiplier_cache={("map_02", 1106, 999): 1.25},
        cheatsheet=SimpleNamespace(
            expand_on_next_show=lambda: sheet_events.append("expand"),
            clear_click_handler=lambda: sheet_events.append("clear"),
            hide=lambda: sheet_events.append("hide"),
        ),
        start_recognition_loop=lambda from_hotkey=False: calls.append(from_hotkey),
    )
    GameMapIdentifierGUI.request_recognition_start(harness, from_hotkey=True)
    assert harness._semantic_cv_scale_cache == {}
    assert harness._semantic_cv_device_multiplier_cache == {}
    assert sheet_events == ["expand", "clear", "hide"]
    assert calls == [True]


def test_semantic_cv_weight_overrides_disable_stairs_for_both_map_groups() -> None:
    app = {
        "semantic_cv_weight_groups": [
            {
                "min_map": 1,
                "max_map": 22,
                "corridor_weight": 0.45,
                "room_weight": 0.3,
                "edge_weight": 0.2,
                "stair_weight": 0.0,
            },
            {
                "min_map": 23,
                "max_map": 28,
                "corridor_weight": 0.45,
                "room_weight": 0.3,
                "edge_weight": 0.2,
                "stair_weight": 0.0,
            },
        ]
    }
    assert semantic_cv_weight_overrides_for_map(app, "map_10_1st") == {
        "corridor_weight": 0.45,
        "room_weight": 0.3,
        "edge_weight": 0.2,
        "stair_weight": 0.0,
    }
    assert semantic_cv_weight_overrides_for_map(app, "map_24_1st") == {
        "corridor_weight": 0.45,
        "room_weight": 0.3,
        "edge_weight": 0.2,
        "stair_weight": 0.0,
    }



def test_route_to_screen_roi_affine_inverts_cv_and_template_route_transforms() -> None:
    template_to_route = np.float32([[2.0, 0.0, 30.0], [0.0, 2.0, 40.0]])
    route_to_roi = route_to_screen_roi_affine(
        best_position=(100.0, 200.0),
        best_scale=0.5,
        roi_size=(400, 300),
        template_to_route=template_to_route,
    )
    roi_points = np.float32([[0.0, 0.0], [400.0, 0.0], [0.0, 300.0]])
    template_points = roi_points * 0.5 + np.float32([100.0, 200.0])
    route_points = cv2.transform(template_points.reshape(1, -1, 2), template_to_route).reshape(-1, 2)
    recovered_roi = cv2.transform(route_points.reshape(1, -1, 2), route_to_roi).reshape(-1, 2)
    assert np.allclose(recovered_roi, roi_points, atol=1e-4)


def test_route_drag_cursor_target_preserves_anchor_precision() -> None:
    target = route_drag_cursor_target(
        overlay_anchor=(830, 41, 1474, 1332),
        cursor_anchor=(1000, 700),
        cursor_current=(1114, 657),
        gain=(1.0, 1.0),
    )
    assert target == (944, -2, 1474, 1332)


def test_route_drag_cursor_target_supports_per_axis_calibration() -> None:
    target = route_drag_cursor_target(
        overlay_anchor=(20, 30, 400, 300),
        cursor_anchor=(100, 100),
        cursor_current=(140, 124),
        gain=(0.5, 1.25),
    )
    assert target == (40, 60, 400, 300)


def test_route_drag_tracking_moves_overlay_from_cursor_delta_without_capture() -> None:
    class Overlay:
        _visible = True
        _last_screen_roi = (830, 41, 1474, 1332)

        def __init__(self) -> None:
            self.moves: list[tuple[int, int]] = []

        def move_by(self, dx: int, dy: int) -> bool:
            self.moves.append((dx, dy))
            x, y, width, height = self._last_screen_roi
            self._last_screen_roi = (x + dx, y + dy, width, height)
            return True

    overlay = Overlay()
    cursor = [(1000, 700), (1114, 657)]
    harness = SimpleNamespace(
        _route_drag_tracking_request_id=7,
        _route_overlay_visible_request_id=7,
        _last_alignment_map_screen_roi=(830, 41, 1474, 1332),
        _route_drag_tracking_cursor_anchor=None,
        _route_drag_tracking_overlay_anchor=None,
        _route_drag_tracking_overlay_offset=(0.0, 0.0),
        route_overlay=overlay,
        project_config=SimpleNamespace(
            app={"route_overlay_drag_cursor_gain_x": 1.0, "route_overlay_drag_cursor_gain_y": 1.0}
        ),
        _global_cursor_position=lambda: cursor.pop(0),
        _is_global_key_down=lambda key: key == 0x01,
        _stop_route_overlay_drag_tracking=lambda: pytest.fail("tracking unexpectedly stopped"),
    )

    GameMapIdentifierGUI._poll_route_overlay_drag_tracking(harness)
    GameMapIdentifierGUI._poll_route_overlay_drag_tracking(harness)

    assert overlay.moves == [(114, -43)]
    assert overlay._last_screen_roi == (944, -2, 1474, 1332)


def test_reference_roi_normalization_uses_independent_axis_ratios() -> None:
    app = {
        "semantic_cv_reference_map_roi_size": [1474, 1332],
        "semantic_cv_reference_roi_normalization_enabled": True,
    }
    assert semantic_cv_reference_map_roi_size(app) == (1474, 1332)
    normalization = semantic_cv_reference_roi_normalization(app, (1106, 999), 0.67)
    assert normalization is not None
    assert normalization["raw_to_reference_scale"] == [1474 / 1106, 1332 / 999]
    matrix = reference_normalized_roi_to_template_affine(
        best_position_full=(100.0, 200.0),
        best_scale=0.67,
        raw_to_reference_scale=tuple(normalization["raw_to_reference_scale"]),
        observation_offset=(0.0, 0.0),
    )
    raw_points = np.float32([[0.0, 0.0], [1106.0, 0.0], [0.0, 999.0]])
    template_points = cv2.transform(raw_points.reshape(1, -1, 2), matrix).reshape(-1, 2)
    expected = raw_points * np.float32([0.67 * 1474 / 1106, 0.67 * 1332 / 999]) + np.float32([100.0, 200.0])
    assert np.allclose(template_points, expected, atol=1e-4)


def test_reference_roi_normalization_keeps_reference_observation_offset() -> None:
    app = {
        "semantic_cv_reference_map_roi_size": [1474, 1332],
        "semantic_cv_reference_roi_normalization_enabled": True,
    }
    normalization = semantic_cv_reference_roi_normalization(app, (1106, 999), 1.7864242792)
    assert normalization is not None
    matrix = reference_normalized_roi_to_template_affine(
        best_position_full=(687.0, 1220.0),
        best_scale=1.7864242792,
        raw_to_reference_scale=tuple(normalization["raw_to_reference_scale"]),
        observation_offset=(539.0, 619.0),
    )
    raw_observation_origin = np.float32(
        [
            539.0 / normalization["raw_to_reference_scale"][0],
            619.0 / normalization["raw_to_reference_scale"][1],
        ]
    )
    mapped_origin = cv2.transform(raw_observation_origin.reshape(1, 1, 2), matrix).reshape(2)
    assert np.allclose(mapped_origin, np.float32([687.0, 1220.0]), atol=1e-3)


def test_overlay_reference_normalization_falls_back_to_runtime_config(tmp_path: Path) -> None:
    processed_dir = tmp_path / "run"
    processed_dir.mkdir()
    (processed_dir / "config_runtime.json").write_text(
        json.dumps(
            {
                "scale_runtime": {
                    "reference_roi_normalization": {
                        "raw_roi_size": [1106, 999],
                        "reference_roi_size": [1474, 1332],
                        "raw_to_reference_scale": [1474 / 1106, 1332 / 999],
                    }
                },
                "map_roi": [0, 0, 1474, 1332],
            }
        ),
        encoding="utf-8",
    )
    harness = SimpleNamespace(
        _scale_storage_app_config=lambda: {
            "semantic_cv_reference_map_roi_size": [1474, 1332],
            "semantic_cv_reference_roi_normalization_enabled": True,
        }
    )

    normalization, source = GameMapIdentifierGUI._semantic_cv_overlay_reference_normalization(
        harness,
        result_data={},
        processed_dir=processed_dir,
        raw_roi_size=(1106, 999),
        best_scale=1.7864242792,
    )

    assert source == "config_runtime"
    assert normalization is not None
    assert normalization["raw_to_reference_scale"] == [1474 / 1106, 1332 / 999]


def test_overlay_reference_normalization_ignores_raw_sized_runtime(tmp_path: Path) -> None:
    processed_dir = tmp_path / "run"
    processed_dir.mkdir()
    (processed_dir / "config_runtime.json").write_text(
        json.dumps({"map_roi": [0, 0, 1106, 999], "scale_runtime": {}}),
        encoding="utf-8",
    )
    harness = SimpleNamespace(
        _scale_storage_app_config=lambda: {
            "semantic_cv_reference_map_roi_size": [1474, 1332],
            "semantic_cv_reference_roi_normalization_enabled": True,
        }
    )

    normalization, source = GameMapIdentifierGUI._semantic_cv_overlay_reference_normalization(
        harness,
        result_data={},
        processed_dir=processed_dir,
        raw_roi_size=(1106, 999),
        best_scale=1.7864242792,
    )

    assert normalization is None
    assert source == "none"


def test_reference_scale_falls_back_to_confirmed_reference_roi_record(tmp_path: Path) -> None:
    confirmed_path = tmp_path / "confirmed.json"
    confirmed_path.write_text(
        json.dumps(
            {
                "version": 1,
                "layouts": {"map_13_1st": {"1474x1332": {"scale": 0.6245}}},
            }
        ),
        encoding="utf-8",
    )
    app = {
        "semantic_cv_per_layout_scales": {},
        "semantic_cv_confirmed_scale_path": str(confirmed_path),
        "semantic_cv_reference_map_roi_size": [1474, 1332],
    }
    assert semantic_cv_reference_scale_for_map(app, "map_13_1st", tmp_path) == pytest.approx(0.6245)


def test_player_marker_scale_keeps_cheatsheet_marker_size_stable_across_map_widths() -> None:
    app = {
        "semantic_cv_player_marker_reference_width": 1474,
        "semantic_cv_player_marker_display_scale": 2.0,
        "semantic_cv_player_marker_min_scale": 2.0,
        "semantic_cv_player_marker_max_scale": 10.0,
    }

    assert semantic_cv_player_marker_scale(app, (1474, 1332)) == 2.0
    assert abs(semantic_cv_player_marker_scale(app, (1920, 1691)) - (2.0 * 1920 / 1474)) < 1e-9
    assert abs(semantic_cv_player_marker_scale(app, (4096, 4094)) - (2.0 * 4096 / 1474)) < 1e-9


def test_route_to_screen_roi_affine_accounts_for_auto_cropped_observation() -> None:
    template_to_route = np.float32([[1.5, 0.0, 20.0], [0.0, 1.5, 40.0]])
    observation_offset = (544.0, 380.0)
    route_to_roi = route_to_screen_roi_affine(
        best_position=(229.0, 0.0),
        best_scale=0.67,
        roi_size=(1474, 1332),
        template_to_route=template_to_route,
        observation_offset=observation_offset,
    )
    roi_points = np.float32([[544.0, 380.0], [799.0, 777.0], [618.0, 683.5]])
    template_points = (roi_points - np.float32(observation_offset)) * 0.67 + np.float32([229.0, 0.0])
    route_points = cv2.transform(template_points.reshape(1, -1, 2), template_to_route).reshape(-1, 2)
    recovered_roi = cv2.transform(route_points.reshape(1, -1, 2), route_to_roi).reshape(-1, 2)
    assert np.allclose(recovered_roi, roi_points, atol=1e-4)




def test_calibrated_route_overlay_affine_inverts_roi_template_route_chain() -> None:
    roi_to_template = np.float32([[0.67, 0.0, -20.0], [0.0, 0.67, 6.0]])
    template_to_route = np.float32([[1.2, 0.0, 30.0], [0.0, 1.1, -8.0]])
    route_to_roi = route_to_screen_roi_from_calibrated_affines(
        roi_to_template=roi_to_template,
        template_to_route=template_to_route,
    )
    roi_points = np.float32([[0.0, 0.0], [1474.0, 0.0], [0.0, 1332.0]])
    template_points = cv2.transform(roi_points.reshape(1, -1, 2), roi_to_template).reshape(-1, 2)
    route_points = cv2.transform(template_points.reshape(1, -1, 2), template_to_route).reshape(-1, 2)
    recovered_roi = cv2.transform(route_points.reshape(1, -1, 2), route_to_roi).reshape(-1, 2)
    assert np.allclose(recovered_roi, roi_points, atol=1e-4)


def test_nightmare_clean_template_does_not_inherit_difficulty_route_setting() -> None:
    harness = SimpleNamespace(
        project_config=SimpleNamespace(
            app={
                "route_map_version": "zhanshi",
                "nightmare_route_map_version": "clean_template",
            }
        )
    )

    assert not GameMapIdentifierGUI._uses_versioned_route_for_map(harness, "nightmare_12_1st")
    assert GameMapIdentifierGUI._uses_versioned_route_for_map(harness, "map_12_1st")

    harness.project_config.app["nightmare_route_map_version"] = "zhanshi"
    assert GameMapIdentifierGUI._uses_versioned_route_for_map(harness, "nightmare_12_1st")

    harness.project_config.app["nightmare_route_map_version"] = "lianghapi"
    assert nightmare_route_map_version(harness.project_config.app) == "lianghapi"
    assert GameMapIdentifierGUI._uses_versioned_route_for_map(harness, "nightmare_12_1st")


def test_nightmare_clean_template_overlay_uses_calibrated_lianghapi_route(tmp_path: Path) -> None:
    affine_path = tmp_path / "nightmare_lianghapi.json"
    route_path = tmp_path / "assets" / "route.png"
    route_path.parent.mkdir()
    route_path.write_bytes(b"route")
    affine_path.write_text(
        json.dumps(
            {
                "maps": {
                    "nightmare_01_b1": {
                        "route_image": "assets/route.png",
                        "matrix": [[0.43131, 0.0, 95.3], [0.0, 0.43131, 1735.3]],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    gui = object.__new__(GameMapIdentifierGUI)
    gui.project_config = SimpleNamespace(
        root_dir=tmp_path,
        app={
            "nightmare_route_map_version": "clean_template",
            "nightmare_lianghapi_route_affine_path": affine_path.name,
            "route_map_coordinate_mode": "scale_to_route",
        },
    )
    gui._semantic_cv_affine_cache = {}

    record = GameMapIdentifierGUI._route_overlay_affine_record(gui, "nightmare_01_b1")
    assert record is not None
    assert GameMapIdentifierGUI._resolve_route_overlay_template_path(gui, "nightmare_01_b1") == route_path
    matrix = GameMapIdentifierGUI._template_to_route_affine(
        gui,
        map_id="nightmare_01_b1",
        locate_size=(1920, 1691),
        route_size=(1000, 2655),
    )
    assert np.allclose(matrix, np.float32([[0.43131, 0.0, 95.3], [0.0, 0.43131, 1735.3]]))


def test_nightmare_zhanshi_variant_is_normalized_and_independent_from_difficulty() -> None:
    assert nightmare_zhanshi_route_variant({}) == "fast"
    assert nightmare_zhanshi_route_variant({"nightmare_zhanshi_route_variant": "full_coffin"}) == "full_coffin"
    assert nightmare_zhanshi_route_variant({"nightmare_zhanshi_route_variant": "unexpected"}) == "fast"


def test_difficulty_zhanshi_variant_is_normalized_and_independent_from_nightmare() -> None:
    assert difficulty_zhanshi_route_variant({}) == "full_coffin"
    assert difficulty_zhanshi_route_variant({"difficulty_zhanshi_route_variant": "fast"}) == "fast"
    assert difficulty_zhanshi_route_variant({"difficulty_zhanshi_route_variant": "unexpected"}) == "full_coffin"


def test_nightmare_zhanshi_variant_uses_its_own_asset_and_affine_paths(tmp_path: Path) -> None:
    fast_path = tmp_path / "nightmare_fast.json"
    full_path = tmp_path / "nightmare_full.json"
    difficulty_path = tmp_path / "difficulty_zhanshi.json"
    fast_path.write_text('{"maps": {"nightmare_01_1st": {"matrix": [[1,0,1],[0,1,1]]}}}', encoding="utf-8")
    full_path.write_text('{"maps": {"nightmare_01_1st": {"matrix": [[1,0,2],[0,1,2]]}}}', encoding="utf-8")
    difficulty_path.write_text('{"maps": {"map_01_1st": {"matrix": [[1,0,3],[0,1,3]]}}}', encoding="utf-8")
    app = {
        "recognition_profile": "nightmare",
        "route_map_version": "zhanshi",
        "nightmare_route_map_version": "zhanshi",
        "nightmare_zhanshi_route_variant": "full_coffin",
        "nightmare_zhanshi_fast_route_maps_dir": "fast_assets",
        "nightmare_zhanshi_full_coffin_route_maps_dir": "full_assets",
        "nightmare_zhanshi_fast_route_affine_path": fast_path.name,
        "nightmare_zhanshi_full_coffin_route_affine_path": full_path.name,
        "zhanshi_route_affine_path": difficulty_path.name,
    }
    gui = SimpleNamespace(project_config=SimpleNamespace(root_dir=tmp_path, app=app))

    assert GameMapIdentifierGUI._nightmare_zhanshi_route_root(gui) == tmp_path / "full_assets"
    assert GameMapIdentifierGUI._nightmare_route_affine_record(gui, "nightmare_01_1st")["matrix"][0][2] == 2
    assert GameMapIdentifierGUI._route_affine_record(gui, "map_01_1st")["matrix"][0][2] == 3

    app["nightmare_zhanshi_route_variant"] = "fast"
    assert GameMapIdentifierGUI._nightmare_zhanshi_route_root(gui) == tmp_path / "fast_assets"
    assert GameMapIdentifierGUI._nightmare_route_affine_record(gui, "nightmare_01_1st")["matrix"][0][2] == 1


def test_difficulty_fast_variant_does_not_use_nightmare_paths(tmp_path: Path) -> None:
    difficulty_fast = tmp_path / "difficulty_fast.json"
    difficulty_full = tmp_path / "difficulty_full.json"
    nightmare_fast = tmp_path / "nightmare_fast.json"
    difficulty_fast.write_text('{"maps": {"map_01_1st": {"matrix": [[1,0,4],[0,1,4]]}}}', encoding="utf-8")
    difficulty_full.write_text('{"maps": {"map_01_1st": {"matrix": [[1,0,5],[0,1,5]]}}}', encoding="utf-8")
    nightmare_fast.write_text('{"maps": {"nightmare_01_1st": {"matrix": [[1,0,6],[0,1,6]]}}}', encoding="utf-8")
    app = {
        "route_map_version": "zhanshi",
        "difficulty_zhanshi_route_variant": "fast",
        "difficulty_zhanshi_fast_route_maps_dir": "difficulty_fast_assets",
        "difficulty_zhanshi_full_coffin_route_maps_dir": "difficulty_full_assets",
        "difficulty_zhanshi_fast_route_affine_path": difficulty_fast.name,
        "difficulty_zhanshi_full_coffin_route_affine_path": difficulty_full.name,
        "nightmare_zhanshi_route_variant": "fast",
        "nightmare_zhanshi_fast_route_maps_dir": "nightmare_fast_assets",
        "nightmare_zhanshi_fast_route_affine_path": nightmare_fast.name,
    }
    gui = object.__new__(GameMapIdentifierGUI)
    gui.project_config = SimpleNamespace(root_dir=tmp_path, app=app)

    assert GameMapIdentifierGUI._route_template_dir(gui) == tmp_path / "difficulty_fast_assets"
    assert GameMapIdentifierGUI._route_affine_record(gui, "map_01_1st")["matrix"][0][2] == 4

    app["difficulty_zhanshi_route_variant"] = "full_coffin"
    assert GameMapIdentifierGUI._route_template_dir(gui) == tmp_path / "difficulty_full_assets"
    assert GameMapIdentifierGUI._route_affine_record(gui, "map_01_1st")["matrix"][0][2] == 5


def test_piecewise_route_transform_interpolates_and_remaps_source_image() -> None:
    piecewise = {
        "upper_matrix": [[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]],
        "lower_matrix": [[1.0, 0.0, 2.0], [0.0, 1.0, 3.0]],
        "source_y_blend": [2, 4],
    }
    assert np.allclose(piecewise_diagonal_matrix_at_y(piecewise, 0), [[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]])
    assert np.allclose(piecewise_diagonal_matrix_at_y(piecewise, 3), [[1.0, 0.0, 2.0], [0.0, 1.0, 2.0]])
    route = np.zeros((10, 10, 3), dtype=np.uint8)
    route[1, 2] = (30, 40, 50)
    route[5, 2] = (60, 70, 80)
    template = remap_piecewise_route_to_template(route, (8, 8), piecewise)
    assert tuple(template[0, 0]) == (30, 40, 50)
    assert tuple(template[3, 0]) == (60, 70, 80)


def test_hybrid_overlay_keeps_dynamic_origin_and_calibrated_linear_part() -> None:
    linear = np.float32([[0.6694, -0.0016], [-0.0006, 0.6663]])
    observation_offset = (544.0, 380.0)
    best_position_full = (248.0, 119.0)
    template_to_roi = template_to_screen_roi_hybrid_affine(
        best_position_full=best_position_full,
        observation_offset=observation_offset,
        roi_to_template_linear=linear,
    )
    roi_points = np.float32([[544.0, 380.0], [900.0, 380.0], [544.0, 760.0]])
    template_points = (
        (linear @ (roi_points - np.float32(observation_offset)).T).T
        + np.float32(best_position_full)
    )
    recovered_roi = cv2.transform(template_points.reshape(1, -1, 2), template_to_roi).reshape(-1, 2)
    assert np.allclose(recovered_roi, roi_points, atol=1e-4)
    assert np.allclose(template_points[0], best_position_full, atol=1e-5)


def test_crop_box_overlay_affine_preserves_template_offset() -> None:
    class OverlayMappingHarness:
        project_config = SimpleNamespace(app={"route_map_coordinate_mode": "scale_to_route"})

        @staticmethod
        def _new_layout_route_affine_matrix(_map_id, _route_size):
            return None

        @staticmethod
        def _route_map_coordinate_override(_map_id):
            return {"mode": "crop_box", "crop_box": [4, 62, 896, 832]}

    matrix = GameMapIdentifierGUI._template_to_route_affine(
        OverlayMappingHarness(),
        map_id="map_04_1st",
        locate_size=(900, 900),
        route_size=(896, 832),
    )
    points = np.float32([[4.0, 62.0], [900.0, 894.0], [0.0, 0.0]])
    mapped = cv2.transform(points.reshape(1, -1, 2), matrix).reshape(-1, 2)
    assert np.allclose(mapped[0], (0.0, 0.0))
    assert np.allclose(mapped[1], (896.0, 832.0))
    assert np.all(mapped[2] < 0.0)  # Outside the crop must not be boundary-clamped.


def test_template_to_route_affine_is_cached_and_returned_as_a_copy() -> None:
    class OverlayMappingHarness:
        project_config = SimpleNamespace(app={"route_map_coordinate_mode": "scale_to_route"})
        _semantic_cv_affine_cache = {}

        @staticmethod
        def _new_layout_route_affine_matrix(_map_id, _route_size):
            return None

        @staticmethod
        def _route_map_coordinate_override(_map_id):
            return None

    harness = OverlayMappingHarness()
    first = GameMapIdentifierGUI._template_to_route_affine(
        harness,
        map_id="map_02_1st",
        locate_size=(900, 900),
        route_size=(1800, 900),
    )
    first[0, 0] = 99.0
    second = GameMapIdentifierGUI._template_to_route_affine(
        harness,
        map_id="map_02_1st",
        locate_size=(900, 900),
        route_size=(1800, 900),
    )
    assert len(harness._semantic_cv_affine_cache) == 1
    assert np.allclose(second, np.float32([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))


def test_worker_delivers_structure_phase_before_complete_result() -> None:
    callbacks = []
    writes = []
    responses = iter(
        [
            {"ok": True, "phase": "structure", "result": {"best_position": [1, 2]}},
            {"ok": True, "phase": "matched", "result": {"best_position": [2, 3]}},
            {"ok": True, "phase": "complete", "result": {"best_position": [3, 4]}},
        ]
    )

    class Input:
        def write(self, value):
            writes.append(value)

        def flush(self):
            pass

    worker = SimpleNamespace(stdin=Input())
    harness = SimpleNamespace(
        _semantic_cv_worker_warmup_pending=False,
        _start_semantic_cv_worker=lambda _root: worker,
        _semantic_cv_worker_response=lambda _worker: next(responses),
        _stop_semantic_cv_worker=lambda: None,
    )
    result = GameMapIdentifierGUI._run_semantic_cv_worker(
        harness,
        SimpleNamespace(),
        {"fixed_scale": 0.65},
        np.zeros((8, 12, 3), dtype=np.uint8),
        "map_02_1st",
        structure_callback=lambda response: callbacks.append(response),
    )
    assert [item["phase"] for item in callbacks] == ["structure", "matched"]
    assert result["phase"] == "complete"
    assert writes
    request = writes[0]
    assert request.isascii()
    payload = json.loads(request)
    assert payload["config_data"]["fixed_scale"] == 0.65
    assert payload["image_shared_memory"]["shape"] == [8, 12, 3]
    assert payload["image_shared_memory"]["nbytes"] == 8 * 12 * 3
    assert "image" not in payload
    assert "config" not in payload
