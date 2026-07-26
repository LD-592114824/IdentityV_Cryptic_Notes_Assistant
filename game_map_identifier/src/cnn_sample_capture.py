from __future__ import annotations

from typing import Any

import numpy as np

from src.capture import CaptureInfo, grab_screen_roi, primary_screen_bounds
from src.utils import crop_roi


# This profile is the sole source of CNN training samples.
FIXED_CNN_SAMPLE_SCREEN_ROI = (1037, 430, 963, 714)
FIXED_CNN_SAMPLE_FEATURE_ROI = (0, 0, 963, 714)
FIXED_CNN_SAMPLE_ROI_VERSION = "fixed_cnn_roi_963x714"
REFERENCE_GAME_WINDOW_SIZE = (2560, 1351)

FIXED_CNN_SAMPLE_APP_CONFIG: dict[str, Any] = {
    "capture_mode": "fixed_screen_roi",
    "screen_capture_roi": list(FIXED_CNN_SAMPLE_SCREEN_ROI),
    "current_map_feature_roi": list(FIXED_CNN_SAMPLE_FEATURE_ROI),
    "current_map_feature_roi_version": FIXED_CNN_SAMPLE_ROI_VERSION,
}


def capture_fixed_cnn_sample_roi() -> tuple[CaptureInfo, np.ndarray]:
    image = grab_screen_roi(FIXED_CNN_SAMPLE_SCREEN_ROI)
    capture = CaptureInfo(
        image=image,
        roi=FIXED_CNN_SAMPLE_SCREEN_ROI,
        mode="fixed_cnn_sample_roi",
        message="Captured fixed CNN sample ROI.",
    )
    roi = crop_roi(image, FIXED_CNN_SAMPLE_FEATURE_ROI, "fixed_cnn_sample_roi")
    return capture, roi


def scaled_cnn_recognition_roi(target_size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Scale the reference ROI into a fullscreen player's game window."""
    target_w, target_h = (int(v) for v in target_size)
    reference_w, reference_h = REFERENCE_GAME_WINDOW_SIZE
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"invalid target game window size: {target_size}")
    x, y, width, height = FIXED_CNN_SAMPLE_SCREEN_ROI
    return (
        round(x * target_w / reference_w),
        round(y * target_h / reference_h),
        round(width * target_w / reference_w),
        round(height * target_h / reference_h),
    )


def capture_scaled_cnn_recognition_roi() -> tuple[CaptureInfo, np.ndarray]:
    """Capture the CNN ROI scaled to the primary fullscreen game monitor."""
    left, top, screen_w, screen_h = primary_screen_bounds()
    local_roi = scaled_cnn_recognition_roi((screen_w, screen_h))
    x, y, width, height = local_roi
    absolute_roi = (left + x, top + y, width, height)
    image = grab_screen_roi(absolute_roi)
    capture = CaptureInfo(
        image=image,
        roi=absolute_roi,
        mode="scaled_cnn_screen_roi",
        message=(
            f"Captured CNN ROI {absolute_roi} scaled from "
            f"{REFERENCE_GAME_WINDOW_SIZE[0]}x{REFERENCE_GAME_WINDOW_SIZE[1]} "
            f"to {screen_w}x{screen_h}."
        ),
    )
    return capture, image
