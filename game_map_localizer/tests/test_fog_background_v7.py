import cv2
import numpy as np

from src.fog_background_v7 import segment_fog_background_v7


def _scene(background=(35, 35, 35)):
    image = np.full((96, 144, 3), background, dtype=np.uint8)
    room = np.zeros(image.shape[:2], np.uint8)
    corridor = np.zeros_like(room)
    cv2.rectangle(corridor, (48, 28), (96, 68), 255, -1)
    image[corridor > 0] = (120, 95, 80)
    return image, room, corridor


def test_v7_dark_fog_core_never_becomes_background():
    image, room, corridor = _scene()
    hsv = np.full(image.shape, (106, 120, 45), np.uint8)
    hsv[corridor > 0] = (110, 45, 150)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    result = segment_fog_background_v7(image, room, corridor, None)
    assert cv2.countNonZero(result.fog_core) > 0
    assert cv2.countNonZero(result.bg_hard_mask) == 0


def test_v7_has_no_forced_thin_fog_shell_next_to_stable_background():
    image, room, corridor = _scene()
    result = segment_fog_background_v7(image, room, corridor, None)
    # M_safe ends at x=97. The two-pixel wall halo is not converted into a
    # fixed fog shell; the stable background immediately beyond it is BG.
    assert result.bg_hard_mask[48, 99] == 255
    assert result.fog_mask[48, 99] == 0


def test_v7_wall_aa_edge_can_recover_to_background():
    image, room, corridor = _scene()
    image[:, 97] = (48, 48, 48)
    image[:, 98] = (40, 40, 40)
    result = segment_fog_background_v7(image, room, corridor, None)
    assert result.bg_full_mask[48, 100] == 255
    assert result.bg_hard_mask[48, 100] == 255


def test_v7_isolated_dark_island_without_structure_anchor_is_rejected():
    image, room, corridor = _scene(background=(80, 80, 80))
    image[2:18, 2:18] = (25, 25, 25)
    result = segment_fog_background_v7(image, room, corridor, None)
    assert result.bg_hard_mask[8, 8] == 0
    # An unanchored dark island is neutral, not a forced Fog classification.
    assert result.fog_mask[8, 8] == 0


def test_v7_structure_associated_stable_background_is_kept():
    image, room, corridor = _scene()
    result = segment_fog_background_v7(image, room, corridor, None)
    assert cv2.countNonZero(result.bg_core_seed) >= 12
    assert cv2.countNonZero(result.bg_hard_mask) > 24


def test_v7_ignore_is_never_fog_or_background():
    image, room, corridor = _scene()
    ignore = np.zeros(room.shape, np.uint8)
    ignore[40:55, 100:115] = 255
    result = segment_fog_background_v7(image, room, corridor, ignore)
    assert np.count_nonzero(result.fog_mask[ignore > 0]) == 0
    assert np.count_nonzero(result.bg_hard_mask[ignore > 0]) == 0
