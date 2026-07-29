import numpy as np

from src.capture import CaptureInfo
from src.location_capture import (
    CaptureGeometry,
    capture_location_roi_with_geometry,
    scale_location_reference_roi,
)


def test_location_roi_keeps_developer_reference_coordinates() -> None:
    roi = (830, 41, 1474, 1332)
    assert scale_location_reference_roi(
        roi,
        reference_size=(2560, 1440),
        target_size=(2560, 1440),
    ) == roi


def test_location_roi_scales_to_fullscreen_target() -> None:
    assert scale_location_reference_roi(
        (830, 41, 1474, 1332),
        reference_size=(2560, 1440),
        target_size=(1920, 1080),
    ) == (622, 31, 1106, 999)


def test_capture_geometry_exposes_absolute_map_origin() -> None:
    geometry = CaptureGeometry(
        capture_rect=(100, 200, 800, 600),
        map_roi=(30, 40, 500, 400),
        reference_size=(2560, 1440),
        target_size=(1920, 1080),
    )

    assert geometry.map_screen_origin == (130, 240)
    assert geometry.map_screen_rect == (130, 240, 500, 400)


def test_fixed_capture_returns_geometry_without_changing_legacy_shape(monkeypatch) -> None:
    image = np.zeros((300, 400, 3), dtype=np.uint8)
    capture = CaptureInfo(image=image, roi=(100, 200, 400, 300), mode="fixed")
    monkeypatch.setattr("src.location_capture.capture_fixed_roi", lambda *_args, **_kwargs: capture)
    config = {
        "capture": [100, 200, 400, 300],
        "map": [25, 35, 100, 80],
        "alignment_reference_capture_size": [2560, 1440],
        "alignment_fullscreen_transform_enabled": False,
    }

    actual_capture, map_image, geometry = capture_location_roi_with_geometry(
        config,
        capture_key="capture",
        map_roi_key="map",
        message="test",
    )

    assert actual_capture is capture
    assert map_image.shape == (80, 100, 3)
    assert geometry.capture_rect == (100, 200, 400, 300)
    assert geometry.map_screen_origin == (125, 235)
    assert geometry.target_size == (400, 300)


def test_scaled_capture_geometry_uses_primary_screen_origin(monkeypatch) -> None:
    monkeypatch.setattr("src.location_capture.primary_screen_bounds", lambda: (-1920, 0, 1920, 1080))
    monkeypatch.setattr(
        "src.location_capture.grab_screen_roi",
        lambda roi: np.zeros((roi[3], roi[2], 3), dtype=np.uint8),
    )
    config = {
        "capture": [800, 0, 1600, 1200],
        "map": [100, 200, 600, 400],
        "alignment_reference_capture_size": [2560, 1440],
        "alignment_fullscreen_transform_enabled": True,
    }

    capture, _map_image, geometry = capture_location_roi_with_geometry(
        config,
        capture_key="capture",
        map_roi_key="map",
        message="test",
    )

    assert capture.roi == (-1320, 0, 1200, 900)
    assert geometry.map_roi == (75, 150, 450, 300)
    assert geometry.map_screen_origin == (-1245, 150)
    assert geometry.reference_size == (2560, 1440)
    assert geometry.target_size == (1920, 1080)
