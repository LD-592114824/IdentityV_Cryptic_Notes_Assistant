import numpy as np

from src.cnn_sample_capture import (
    FIXED_CNN_SAMPLE_SCREEN_ROI,
    REFERENCE_GAME_WINDOW_SIZE,
    capture_fixed_cnn_sample_roi,
    scaled_cnn_recognition_roi,
)


def test_reference_resolution_preserves_sample_roi() -> None:
    assert scaled_cnn_recognition_roi(REFERENCE_GAME_WINDOW_SIZE) == FIXED_CNN_SAMPLE_SCREEN_ROI


def test_fullscreen_scaling_uses_each_axis() -> None:
    assert scaled_cnn_recognition_roi((1280, 675)) == (518, 215, 482, 357)


def test_16_by_10_fullscreen_centers_the_16_by_9_ui_canvas() -> None:
    assert scaled_cnn_recognition_roi((2560, 1600)) == (1037, 538, 963, 761)


def test_fixed_sample_capture_returns_the_full_training_roi(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.cnn_sample_capture.grab_screen_roi",
        lambda roi: np.zeros((roi[3], roi[2], 3), dtype=np.uint8),
    )

    capture, roi = capture_fixed_cnn_sample_roi()

    assert capture.roi == FIXED_CNN_SAMPLE_SCREEN_ROI
    assert capture.mode == "fixed_cnn_sample_roi"
    assert roi.shape == (714, 963, 3)
