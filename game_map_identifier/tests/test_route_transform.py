import numpy as np
import pytest

from src.location_capture import CaptureGeometry
from src.route_transform import (
    RouteTransformError,
    build_template_from_route_matrix,
    compose_screen_from_route_matrix,
    transform_points,
    validate_invertible_matrix,
)


def test_direct_coordinates_produce_identity() -> None:
    matrix = build_template_from_route_matrix(
        locate_size=(900, 800),
        route_size=(900, 800),
        coordinate_mode="direct",
    )
    np.testing.assert_allclose(matrix, np.eye(3))


def test_scale_to_route_builds_route_to_template_inverse() -> None:
    matrix = build_template_from_route_matrix(
        locate_size=(1800, 1200),
        route_size=(900, 800),
        coordinate_mode="scale_to_route",
    )
    np.testing.assert_allclose(transform_points(matrix, [(450, 400)]), [[900, 600]])


def test_crop_box_override_maps_route_back_into_template() -> None:
    matrix = build_template_from_route_matrix(
        locate_size=(1000, 900),
        route_size=(500, 400),
        coordinate_override={"mode": "crop_box", "crop_box": [100, 50, 800, 600]},
    )
    np.testing.assert_allclose(transform_points(matrix, [(0, 0), (500, 400)]), [[100, 50], [900, 650]])


def test_affine_calibration_is_inverted() -> None:
    clean_to_route = np.array([[2.0, 0.1, 5.0], [0.0, 3.0, -7.0]])
    matrix = build_template_from_route_matrix(
        locate_size=(100, 100),
        route_size=(100, 100),
        clean_to_route_affine=clean_to_route,
    )
    source = np.array([[12.0, 34.0]])
    route = transform_points(np.vstack([clean_to_route, [0.0, 0.0, 1.0]]), source)
    np.testing.assert_allclose(transform_points(matrix, route), source)


def test_compose_route_to_screen_includes_all_crop_offsets() -> None:
    geometry = CaptureGeometry(
        capture_rect=(100, 200, 1000, 800),
        map_roi=(30, 40, 700, 600),
        reference_size=(2560, 1440),
        target_size=(2560, 1440),
    )
    matrix = compose_screen_from_route_matrix(
        template_from_route=np.eye(3),
        geometry=geometry,
        observation_bbox=(11, 13, 300, 200),
        template_crop_offset=(7, 9),
        best_position=(20, 30),
        best_scale=2.0,
    )

    # route (27, 39) -> processed template (20, 30) -> observation (0, 0)
    # -> observation bbox (11, 13) -> map screen origin (130, 240)
    np.testing.assert_allclose(transform_points(matrix, [(27, 39)]), [[141, 253]])


def test_invalid_or_singular_calibration_is_rejected() -> None:
    with pytest.raises(RouteTransformError):
        validate_invertible_matrix(np.zeros((3, 3)))
    with pytest.raises(RouteTransformError):
        build_template_from_route_matrix(
            locate_size=(100, 100),
            route_size=(100, 100),
            coordinate_override={"mode": "crop_box", "crop_box": [0, 0, 0, 10]},
        )
    with pytest.raises(RouteTransformError):
        build_template_from_route_matrix(
            locate_size=(100, 100),
            route_size=(100, 100),
            clean_to_route_affine=[[1, 2], [3, 4]],
        )


def test_live_match_adds_only_uniform_scale_and_translation() -> None:
    calibrated = np.array([[1.0, 0.2, 3.0], [0.1, 1.1, 4.0], [0.0, 0.0, 1.0]])
    geometry = CaptureGeometry(
        capture_rect=(0, 0, 100, 100),
        map_roi=(0, 0, 100, 100),
        reference_size=(100, 100),
        target_size=(100, 100),
    )
    result = compose_screen_from_route_matrix(
        template_from_route=calibrated,
        geometry=geometry,
        observation_bbox=(0, 0, 50, 50),
        template_crop_offset=(0, 0),
        best_position=(5, 7),
        best_scale=2.0,
    )

    np.testing.assert_allclose(result[:2, :2], calibrated[:2, :2] / 2.0)
