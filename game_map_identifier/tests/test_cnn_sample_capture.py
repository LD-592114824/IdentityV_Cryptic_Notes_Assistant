from src.cnn_sample_capture import (
    FIXED_CNN_SAMPLE_SCREEN_ROI,
    REFERENCE_GAME_WINDOW_SIZE,
    scaled_cnn_recognition_roi,
)


def test_reference_resolution_preserves_sample_roi() -> None:
    assert scaled_cnn_recognition_roi(REFERENCE_GAME_WINDOW_SIZE) == FIXED_CNN_SAMPLE_SCREEN_ROI


def test_fullscreen_scaling_uses_each_axis() -> None:
    assert scaled_cnn_recognition_roi((1280, 675)) == (518, 215, 482, 357)
