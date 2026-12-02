import cv2
import numpy as np

from src.color_segmenter import segment_fog_background_v6


def _cfg(**overrides):
    cfg = {"fog_background_v6": {"enabled": True}}
    cfg["fog_background_v6"].update(overrides)
    return cfg


def _scene(bg=(35, 35, 35)):
    image = np.full((80, 120, 3), bg, dtype=np.uint8)
    structure = np.zeros((80, 120), dtype=np.uint8)
    cv2.rectangle(structure, (35, 25), (85, 55), 255, -1)
    image[structure > 0] = (120, 95, 80)
    return image, structure


def test_thin_shell_is_excluded_but_stable_dark_region_is_hard_background():
    image, structure = _scene()
    fog, full, confidence, debug = segment_fog_background_v6(image, structure, None, _cfg())
    assert debug["fog_shell_hard"][40, 87] == 255
    assert debug["bg_hard"][40, 92] == 255
    assert fog[40, 87] == 255
    assert full[40, 92] == 255
    assert confidence[40, 92] > 0.0


def test_dark_high_saturation_fog_is_vetoed():
    image, structure = _scene()
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[:, :, :] = (106, 120, 45)
    hsv[structure > 0] = (110, 45, 150)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    fog, full, _confidence, debug = segment_fog_background_v6(image, structure, None, _cfg())
    assert cv2.countNonZero(full) == 0
    assert debug["fog_core"].sum() > 0
    assert cv2.countNonZero(fog) > 0


def test_isolated_dark_island_cannot_form_background():
    image, structure = _scene()
    image[2:10, 2:10] = (20, 20, 20)
    _fog, full, _confidence, _debug = segment_fog_background_v6(image, structure, None, _cfg())
    assert full[5, 5] == 0


def test_ignore_mask_is_excluded_from_all_v6_outputs():
    image, structure = _scene()
    ignore = np.zeros(structure.shape, np.uint8)
    ignore[35:45, 40:50] = 255
    fog, full, confidence, debug = segment_fog_background_v6(image, structure, ignore, _cfg())
    for value in (fog, full, confidence, debug["bg_hard"], debug["bg_full"]):
        assert np.count_nonzero(value[ignore > 0]) == 0


def test_v6_component_requires_anchor_pixels():
    image, structure = _scene()
    cfg = _cfg(bg_component_min_area=1, bg_component_min_anchor_pixels=12)
    _fog, full, _confidence, _debug = segment_fog_background_v6(image, structure, None, cfg)
    assert full[40, 92] == 255
