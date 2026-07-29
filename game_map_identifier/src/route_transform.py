from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .location_capture import CaptureGeometry


class RouteTransformError(ValueError):
    """Raised when route-map calibration cannot form a safe projection."""


def _positive_size(value: tuple[int, int], name: str) -> tuple[float, float]:
    width, height = float(value[0]), float(value[1])
    if not np.isfinite([width, height]).all() or width <= 0 or height <= 0:
        raise RouteTransformError(f"{name} must contain positive finite dimensions")
    return width, height


def _homogeneous_affine(matrix: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    try:
        result = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise RouteTransformError("affine calibration must contain numeric values") from exc
    if result.shape == (2, 3):
        result = np.vstack([result, [0.0, 0.0, 1.0]])
    if result.shape != (3, 3):
        raise RouteTransformError("calibration matrix must be 2x3 or 3x3")
    return result


def validate_invertible_matrix(matrix: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    result = _homogeneous_affine(matrix)
    if not np.isfinite(result).all():
        raise RouteTransformError("calibration matrix contains non-finite values")
    if abs(float(np.linalg.det(result))) <= 1e-10:
        raise RouteTransformError("calibration matrix is singular")
    return result


def build_template_from_route_matrix(
    *,
    locate_size: tuple[int, int],
    route_size: tuple[int, int],
    coordinate_mode: str = "scale_to_route",
    coordinate_override: Mapping[str, Any] | None = None,
    clean_to_route_affine: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> np.ndarray:
    """Build the inverse of the GUI's existing clean-template-to-route mapping."""

    locate_w, locate_h = _positive_size(locate_size, "locate_size")
    route_w, route_h = _positive_size(route_size, "route_size")

    if clean_to_route_affine is not None:
        clean_to_route = validate_invertible_matrix(clean_to_route_affine)
    elif coordinate_override is not None:
        mode = str(coordinate_override.get("mode", "")).strip().lower()
        crop_box = coordinate_override.get("crop_box")
        if mode != "crop_box" or not isinstance(crop_box, (list, tuple)) or len(crop_box) < 4:
            raise RouteTransformError("unsupported route coordinate override")
        try:
            x0, y0, crop_w, crop_h = (float(value) for value in crop_box[:4])
        except (TypeError, ValueError) as exc:
            raise RouteTransformError("crop_box must contain numeric values") from exc
        if not np.isfinite([x0, y0, crop_w, crop_h]).all() or crop_w <= 0 or crop_h <= 0:
            raise RouteTransformError("crop_box must have positive finite dimensions")
        clean_to_route = np.array(
            [
                [route_w / crop_w, 0.0, -x0 * route_w / crop_w],
                [0.0, route_h / crop_h, -y0 * route_h / crop_h],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    elif str(coordinate_mode).strip().lower() == "direct":
        clean_to_route = np.eye(3, dtype=np.float64)
    elif str(coordinate_mode).strip().lower() == "scale_to_route":
        clean_to_route = np.array(
            [
                [route_w / locate_w, 0.0, 0.0],
                [0.0, route_h / locate_h, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    else:
        raise RouteTransformError(f"unsupported route coordinate mode: {coordinate_mode}")

    return np.linalg.inv(validate_invertible_matrix(clean_to_route))


def compose_screen_from_route_matrix(
    *,
    template_from_route: Sequence[Sequence[float]] | np.ndarray,
    geometry: CaptureGeometry,
    observation_bbox: tuple[int, int, int, int],
    template_crop_offset: tuple[float, float],
    best_position: tuple[float, float],
    best_scale: float,
) -> np.ndarray:
    """Combine static route calibration with a live uniform-scale match."""

    template_matrix = validate_invertible_matrix(template_from_route)
    scale = float(best_scale)
    if not np.isfinite(scale) or scale <= 0:
        raise RouteTransformError("best_scale must be positive and finite")

    map_left, map_top = geometry.map_screen_origin
    obs_x, obs_y = float(observation_bbox[0]), float(observation_bbox[1])
    offset_x = float(template_crop_offset[0]) + float(best_position[0])
    offset_y = float(template_crop_offset[1]) + float(best_position[1])
    live = np.array(
        [
            [1.0 / scale, 0.0, map_left + obs_x - offset_x / scale],
            [0.0, 1.0 / scale, map_top + obs_y - offset_y / scale],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return live @ template_matrix


def transform_points(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    points: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    transform = validate_invertible_matrix(matrix)
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise RouteTransformError("points must have shape Nx2")
    homogeneous = np.column_stack([values, np.ones(len(values), dtype=np.float64)])
    projected = (transform @ homogeneous.T).T
    denominators = projected[:, 2:3]
    if np.any(np.abs(denominators) <= 1e-12):
        raise RouteTransformError("point transformed to infinity")
    return projected[:, :2] / denominators
