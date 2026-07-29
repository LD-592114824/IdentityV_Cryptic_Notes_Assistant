from __future__ import annotations

import cv2
import numpy as np

from src.fast_motion_tracker import FastMotionTracker


def _feature_image() -> np.ndarray:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    rng = np.random.default_rng(42)
    for x, y in rng.integers([30, 30], [610, 450], size=(180, 2)):
        cv2.rectangle(image, (int(x - 3), int(y - 3)), (int(x + 3), int(y + 3)), (220, 220, 220), 1)
    cv2.line(image, (40, 80), (590, 390), (255, 255, 255), 2)
    cv2.rectangle(image, (120, 110), (500, 350), (180, 180, 180), 2)
    return image


def test_tracks_uniform_scale_and_translation_without_rotation() -> None:
    first = _feature_image()
    expected_scale = 1.025
    expected_tx, expected_ty = 7.0, -5.0
    matrix = np.array(
        [[expected_scale, 0.0, expected_tx], [0.0, expected_scale, expected_ty]],
        dtype=np.float32,
    )
    second = cv2.warpAffine(first, matrix, (first.shape[1], first.shape[0]))
    tracker = FastMotionTracker(downscale=0.5, min_points=12)

    tracker.update(first)
    result = tracker.update(second)

    assert result.trusted
    assert abs(result.delta[0, 0] - expected_scale) < 0.012
    assert abs(result.delta[1, 1] - expected_scale) < 0.012
    assert abs(result.delta[0, 2] - expected_tx) < 2.0
    assert abs(result.delta[1, 2] - expected_ty) < 2.0
    assert result.delta[0, 1] == 0.0
    assert result.delta[1, 0] == 0.0


def test_rejects_rotation_and_starts_a_new_motion_epoch() -> None:
    first = _feature_image()
    matrix = cv2.getRotationMatrix2D((320, 240), 5.0, 1.0)
    second = cv2.warpAffine(first, matrix, (first.shape[1], first.shape[0]))
    tracker = FastMotionTracker(downscale=0.5, min_points=12, max_rotation_degrees=1.0)

    initial = tracker.update(first)
    result = tracker.update(second)

    assert not result.trusted
    assert result.epoch == initial.epoch + 1
    np.testing.assert_allclose(result.cumulative, np.eye(3))
