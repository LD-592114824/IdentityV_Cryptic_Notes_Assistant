import numpy as np

from src.capture import CaptureTarget, resolve_game_capture_target, scale_reference_roi
from src.cnn_sample_capture import capture_scaled_cnn_recognition_roi
from src.gui import detect_open_map_floor, floor_detection_search_roi_for_profile
from src.location_capture import capture_location_roi


def test_auto_mode_prefers_detected_game_client(monkeypatch) -> None:
    expected = CaptureTarget(120, 80, 1920, 1080, "game_client", "Identity V")
    monkeypatch.setattr("src.capture._find_game_client_window", lambda _config: expected)

    target = resolve_game_capture_target({"game_window_capture_mode": "auto"}, reference_size=(2560, 1440))

    assert target.mode == "game_client"
    assert target.window_title == "Identity V"
    assert target.size == (1920, 1080)
    assert (target.left, target.top) == (120, 80)


def test_auto_mode_falls_back_to_primary_screen(monkeypatch) -> None:
    monkeypatch.setattr("src.capture._find_game_client_window", lambda _config: None)
    monkeypatch.setattr("src.capture.primary_screen_bounds", lambda: (0, 0, 2560, 1440))

    target = resolve_game_capture_target({"game_window_capture_mode": "auto"}, reference_size=(2560, 1440))

    assert target.mode == "primary_screen"
    assert target.size == (2560, 1440)


def test_reference_roi_scales_from_client_not_desktop() -> None:
    assert scale_reference_roi(
        (830, 41, 1474, 1332), reference_size=(2560, 1440), target_size=(1920, 1080)
    ) == (622, 31, 1106, 999)


def test_reference_roi_is_centered_without_stretching_on_16_by_10_client() -> None:
    assert scale_reference_roi(
        (830, 41, 1474, 1332), reference_size=(2560, 1440), target_size=(2560, 1600)
    ) == (830, 121, 1474, 1332)


def test_cnn_capture_uses_client_origin(monkeypatch) -> None:
    target = CaptureTarget(120, 80, 1920, 1080, "game_client", "Identity V", "detected")
    monkeypatch.setattr("src.cnn_sample_capture.resolve_game_capture_target", lambda *_args, **_kwargs: target)
    monkeypatch.setattr(
        "src.cnn_sample_capture.grab_screen_roi",
        lambda roi: np.zeros((roi[3], roi[2], 3), dtype=np.uint8),
    )

    capture, roi = capture_scaled_cnn_recognition_roi({"game_window_capture_mode": "auto"})

    assert capture.mode == "scaled_cnn_game_client"
    assert capture.roi == (898, 424, 722, 571)
    assert capture.target_size == (1920, 1080)
    assert roi.shape == (571, 722, 3)


def test_location_capture_uses_client_origin(monkeypatch) -> None:
    target = CaptureTarget(120, 80, 1920, 1080, "game_client", "Identity V", "detected")
    monkeypatch.setattr("src.location_capture.resolve_game_capture_target", lambda *_args, **_kwargs: target)
    monkeypatch.setattr(
        "src.location_capture.grab_screen_roi",
        lambda roi: np.zeros((roi[3], roi[2], 3), dtype=np.uint8),
    )
    config = {
        "alignment_fullscreen_transform_enabled": True,
        "alignment_reference_capture_size": [2560, 1440],
        "alignment_screen_capture_roi": [830, 41, 1474, 1332],
        "alignment_map_roi": [0, 0, 1474, 1332],
    }

    capture, roi, map_roi = capture_location_roi(
        config,
        capture_key="alignment_screen_capture_roi",
        map_roi_key="alignment_map_roi",
        message="test",
    )

    assert capture.mode == "scaled_location_roi:game_client:alignment_screen_capture_roi"
    assert capture.roi == (742, 111, 1106, 999)
    assert capture.target_size == (1920, 1080)
    assert map_roi == (0, 0, 1106, 999)
    assert roi.shape == (999, 1106, 3)


def test_location_capture_centers_reference_canvas_on_16_by_10_client(monkeypatch) -> None:
    target = CaptureTarget(120, 80, 2560, 1600, "game_client", "Identity V", "detected")
    monkeypatch.setattr("src.location_capture.resolve_game_capture_target", lambda *_args, **_kwargs: target)
    monkeypatch.setattr(
        "src.location_capture.grab_screen_roi",
        lambda roi: np.zeros((roi[3], roi[2], 3), dtype=np.uint8),
    )
    config = {
        "alignment_fullscreen_transform_enabled": True,
        "alignment_reference_capture_size": [2560, 1440],
        "alignment_screen_capture_roi": [830, 41, 1474, 1332],
        "alignment_map_roi": [0, 0, 1474, 1332],
    }

    capture, roi, map_roi = capture_location_roi(
        config,
        capture_key="alignment_screen_capture_roi",
        map_roi_key="alignment_map_roi",
        message="test",
    )

    assert capture.roi == (950, 201, 1474, 1332)
    assert map_roi == (0, 0, 1474, 1332)
    assert roi.shape == (1332, 1474, 3)


def test_nightmare_floor_detection_uses_the_transformed_16_by_10_map_roi(monkeypatch) -> None:
    target = CaptureTarget(0, 0, 2560, 1600, "game_client", "Identity V", "detected")
    screen = np.full((1600, 2560, 3), 28, dtype=np.uint8)
    # On a 16:10 client the reference map begins 80 px lower, while its local
    # 1474x1332 coordinate space (including the three nightmare floor tabs)
    # is unchanged.
    map_screen_x, map_screen_y = 830, 121
    centers = {"b1": 1095, "1st": 1189, "2nd": 1283}
    for floor, center in centers.items():
        value = 105 if floor == "2nd" else 42
        screen[map_screen_y + 25:map_screen_y + 80, map_screen_x + center - 40:map_screen_x + center + 40] = value

    monkeypatch.setattr("src.location_capture.resolve_game_capture_target", lambda *_args, **_kwargs: target)
    monkeypatch.setattr(
        "src.location_capture.grab_screen_roi",
        lambda roi: screen[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]].copy(),
    )
    config = {
        "alignment_fullscreen_transform_enabled": True,
        "alignment_reference_capture_size": [2560, 1440],
        "alignment_screen_capture_roi": [830, 41, 1474, 1332],
        "alignment_map_roi": [0, 0, 1474, 1332],
        "map_floor_detection_search_roi_normalized": [0.650610583, 0.000750751, 0.348710991, 0.286036036],
        "map_floor_detection_search_roi_by_profile": {
            "nightmare": [0.650610583, 0.000750751, 0.348710991, 0.286036036],
        },
    }

    capture, map_roi, _scaled_map_roi = capture_location_roi(
        config,
        capture_key="alignment_screen_capture_roi",
        map_roi_key="alignment_map_roi",
        message="test",
    )

    assert capture.roi == (830, 121, 1474, 1332)
    assert map_roi.shape == (1332, 1474, 3)
    search_roi = floor_detection_search_roi_for_profile(config, "nightmare")
    assert detect_open_map_floor(
        map_roi,
        search_roi_normalized=search_roi,
        available_floors=("b1", "1st", "2nd"),
    )[0] == "2nd"
