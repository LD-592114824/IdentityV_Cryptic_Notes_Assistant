from __future__ import annotations

import numpy as np

from deep_learning.data.multitask_dataset import build_distance_channel, letterbox_image


def test_letterbox_label_uses_ignore_fill() -> None:
    label = np.zeros((2, 4), dtype=np.uint8)
    out = letterbox_image(label, (4, 4), interpolation=0, fill=255)
    assert out.shape == (4, 4)
    assert out[0, 0] == 255
    assert out[-1, -1] == 255


def test_distance_channel_is_zero_on_structure_and_clipped_elsewhere() -> None:
    structure = np.zeros((5, 5), dtype=np.uint8)
    structure[2, 2] = 255
    distance = build_distance_channel(structure, clip=2.0)
    assert distance[2, 2] == 0.0
    assert distance[1, 1] == 0.0
    assert distance.max() <= 1.0
    assert distance[0, 0] > 0.0


def test_distance_channel_can_disable_safe_dilation_for_legacy_behavior() -> None:
    structure = np.zeros((5, 5), dtype=np.uint8)
    structure[2, 2] = 255
    distance = build_distance_channel(structure, clip=2.0, safe_dilate_iterations=0)
    assert distance[2, 2] == 0.0
    assert distance[0, 0] == 1.0
