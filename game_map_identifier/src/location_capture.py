from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .capture import CaptureInfo, capture_fixed_roi, grab_screen_roi, primary_screen_bounds
from .config import roi_from_app
from .utils import crop_roi


REFERENCE_LOCATION_CAPTURE_SIZE = (2560, 1440)


@dataclass(frozen=True)
class CaptureGeometry:
    """Absolute and relative rectangles needed to project a map onto the screen."""

    capture_rect: tuple[int, int, int, int]
    map_roi: tuple[int, int, int, int]
    reference_size: tuple[int, int]
    target_size: tuple[int, int]

    @property
    def map_screen_origin(self) -> tuple[int, int]:
        return (
            int(self.capture_rect[0] + self.map_roi[0]),
            int(self.capture_rect[1] + self.map_roi[1]),
        )

    @property
    def map_screen_rect(self) -> tuple[int, int, int, int]:
        left, top = self.map_screen_origin
        return left, top, int(self.map_roi[2]), int(self.map_roi[3])


def _reference_size(app_config: Mapping[str, Any]) -> tuple[int, int]:
    value = app_config.get(
        "alignment_reference_capture_size",
        app_config.get("alignment_reference_game_window_size", REFERENCE_LOCATION_CAPTURE_SIZE),
    )
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("alignment_reference_capture_size must contain width and height")
    width, height = int(value[0]), int(value[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid alignment reference size: {value}")
    return width, height


def scale_location_reference_roi(
    roi: tuple[int, int, int, int],
    *,
    reference_size: tuple[int, int],
    target_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    reference_w, reference_h = reference_size
    target_w, target_h = target_size
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"invalid location target size: {target_size}")
    x, y, width, height = roi
    return (
        round(x * target_w / reference_w),
        round(y * target_h / reference_h),
        round(width * target_w / reference_w),
        round(height * target_h / reference_h),
    )


def capture_location_roi(
    app_config: Mapping[str, Any],
    *,
    capture_key: str,
    map_roi_key: str,
    message: str,
) -> tuple[CaptureInfo, np.ndarray, tuple[int, int, int, int]]:
    capture, image, geometry = capture_location_roi_with_geometry(
        app_config,
        capture_key=capture_key,
        map_roi_key=map_roi_key,
        message=message,
    )
    return capture, image, geometry.map_roi


def capture_location_roi_with_geometry(
    app_config: Mapping[str, Any],
    *,
    capture_key: str,
    map_roi_key: str,
    message: str,
) -> tuple[CaptureInfo, np.ndarray, CaptureGeometry]:
    """Capture the existing localization ROI and retain its absolute geometry.

    ``capture_location_roi`` remains the compatibility API for existing callers.
    Realtime projection callers use this variant so no screen-coordinate
    information is reconstructed from image dimensions.
    """
    capture_roi = roi_from_app(app_config, capture_key)
    map_roi = roi_from_app(app_config, map_roi_key)
    reference_size = _reference_size(app_config)
    if not bool(app_config.get("alignment_fullscreen_transform_enabled", False)):
        capture = capture_fixed_roi(app_config, capture_key, message=message)
        geometry = CaptureGeometry(
            capture_rect=capture.roi,
            map_roi=map_roi,
            reference_size=reference_size,
            target_size=(int(capture.image.shape[1]), int(capture.image.shape[0])),
        )
        return capture, crop_roi(capture.image, map_roi, map_roi_key), geometry

    left, top, target_w, target_h = primary_screen_bounds()
    scaled_capture_roi = scale_location_reference_roi(
        capture_roi,
        reference_size=reference_size,
        target_size=(target_w, target_h),
    )
    scaled_map_roi = scale_location_reference_roi(
        map_roi,
        reference_size=reference_size,
        target_size=(target_w, target_h),
    )
    x, y, width, height = scaled_capture_roi
    absolute_capture_roi = (left + x, top + y, width, height)
    image = grab_screen_roi(absolute_capture_roi)
    capture = CaptureInfo(
        image=image,
        roi=absolute_capture_roi,
        mode=f"scaled_location_roi:{capture_key}",
        message=(
            f"{message}; scaled from {reference_size[0]}x{reference_size[1]} "
            f"to {target_w}x{target_h}."
        ),
    )
    geometry = CaptureGeometry(
        capture_rect=absolute_capture_roi,
        map_roi=scaled_map_roi,
        reference_size=reference_size,
        target_size=(target_w, target_h),
    )
    return capture, crop_roi(image, scaled_map_roi, map_roi_key), geometry
