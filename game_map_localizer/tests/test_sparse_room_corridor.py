import cv2
import numpy as np
from pathlib import Path

from src.color_segmenter import filter_sparse_room_corridor


def _scene():
    hsv = np.full((100, 140, 3), (110, 40, 75), np.uint8)
    room = np.zeros(hsv.shape[:2], np.uint8)
    room[15:85, 35:120] = 255
    corridor = np.zeros_like(room)
    corridor[15:82, 28:34] = 255  # weak transition, connected to true corridor
    corridor[81:87, 28:70] = 255
    corridor[86:96, 55:85] = 255
    hsv[86:96, 55:85] = (110, 75, 100)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return image, hsv, corridor, room


def test_sparse_filter_removes_connected_transition_without_erasing_corridor_core():
    image, hsv, corridor, room = _scene()
    assert cv2.connectedComponentsWithStats(corridor, 8)[0] == 2
    before = corridor.copy()
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image, {"sparse_room_corridor_enabled": True}, hsv=hsv
    )
    assert review["applied"] and review["total_components"] == 2
    assert np.count_nonzero(filtered[15:70, 28:34]) == 0
    assert np.all(filtered[86:96, 55:85] == 255)
    assert np.array_equal(corridor, before)
    assert np.count_nonzero(filtered & cv2.bitwise_not(corridor)) == 0


def test_complex_room_scene_is_pixel_identical():
    image, hsv, corridor, room = _scene()
    corridor[5:13, 110:122] = 255
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image, {"sparse_room_corridor_enabled": True}, hsv=hsv
    )
    assert review["total_components"] == 3
    assert review["reason"] == "semantic_components_outside_scope"
    assert filtered is corridor


def test_corridor_dominant_scene_is_pixel_identical():
    image, hsv, corridor, room = _scene()
    room[:] = 0
    room[20:30, 40:50] = 255
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image, {"sparse_room_corridor_enabled": True}, hsv=hsv
    )
    assert review["reason"] == "room_fraction_below_threshold"
    assert filtered is corridor


def test_dark_corridor_without_reliable_seed_is_not_cleared():
    image, hsv, corridor, room = _scene()
    hsv[:, :, 2] = 75
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image, {"sparse_room_corridor_enabled": True}, hsv=hsv
    )
    assert review["scene_triggered"]
    assert review["reason"] == "no_reliable_seed_preserve_corridor"
    assert filtered is corridor


def test_ignored_colored_icon_cannot_act_as_a_corridor_seed():
    image, hsv, corridor, room = _scene()
    ignore = np.zeros_like(corridor)
    ignore[86:96, 55:85] = 255
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image, {"sparse_room_corridor_enabled": True}, hsv=hsv,
        ignore_mask=ignore,
    )
    assert review["seed_pixels"] == 0
    assert filtered is corridor


def test_disabled_and_no_room_paths_do_not_touch_corridor():
    image, hsv, corridor, room = _scene()
    disabled, review = filter_sparse_room_corridor(corridor, room, image, {}, hsv=hsv)
    assert disabled is corridor and review["reason"] == "disabled"
    room[:] = 0
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image, {"sparse_room_corridor_enabled": True}, hsv=hsv
    )
    assert filtered is corridor and review["reason"] == "no_meaningful_room"


def _two_core_scene():
    image = np.full((170, 180, 3), (65, 45, 35), np.uint8)
    room = np.zeros(image.shape[:2], np.uint8)
    room[25:135, 50:125] = 255
    image[room > 0] = (85, 95, 110)
    corridor = np.zeros_like(room)
    core = np.zeros_like(room)
    core[8:23, 75:103] = 255
    core[138:157, 75:103] = 255
    corridor[core > 0] = 255
    image[core > 0] = (105, 80, 65)
    # Weak gray edge of a real component must remain even far from a seed.
    image[138:157, 75:84] = (100, 88, 88)
    blend = np.zeros_like(room)
    blend[60:78, 30:42] = 255
    blend[120:136, 40:50] = 255
    blend[110:130, 128:139] = 255
    corridor[blend > 0] = 255
    image[blend > 0] = (73, 65, 65)
    return image, corridor, room, core, blend


def test_core_scene_removes_isolated_blends_preserving_full_real_components():
    image, corridor, room, core, blend = _two_core_scene()
    before = corridor.copy()
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image,
        {"sparse_room_corridor_enabled": True, "sparse_room_corridor_core_scene_enabled": True},
    )
    assert review["total_components"] == 6
    assert review["protected_core_components"] == 2
    assert review["confirmed_blend_components"] == 3
    assert np.all(filtered[core > 0] == 255)
    assert not np.any(filtered[blend > 0])
    assert np.array_equal(corridor, before)
    assert not np.any(filtered & cv2.bitwise_not(corridor))


def test_core_scene_preserves_unsupported_gray_without_positive_blend_evidence():
    image, corridor, room, core, blend = _two_core_scene()
    image[blend > 0] = (100, 88, 88)
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image,
        {"sparse_room_corridor_enabled": True, "sparse_room_corridor_core_scene_enabled": True},
    )
    assert review["reason"] == "no_confirmed_room_fog_blend_preserve_corridor"
    assert filtered is corridor


def test_core_scene_without_warm_room_evidence_preserves_fragments():
    image, corridor, room, core, blend = _two_core_scene()
    image[room > 0] = (100, 88, 88)
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image,
        {"sparse_room_corridor_enabled": True, "sparse_room_corridor_core_scene_enabled": True},
    )
    assert not review["applied"]
    assert filtered is corridor


def test_core_scene_three_reliable_corridors_is_not_simple():
    image, corridor, room, core, blend = _two_core_scene()
    corridor[70:90, 145:158] = 255
    image[70:90, 145:158] = (105, 80, 65)
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image,
        {"sparse_room_corridor_enabled": True, "sparse_room_corridor_core_scene_enabled": True},
    )
    assert review["reason"] == "reliable_corridor_components_outside_scope"
    assert filtered is corridor


def test_core_scene_no_reliable_seed_preserves_all_corridor():
    image, corridor, room, core, blend = _two_core_scene()
    image[core > 0] = (75, 60, 55)
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image,
        {"sparse_room_corridor_enabled": True, "sparse_room_corridor_core_scene_enabled": True},
    )
    assert review["reason"] == "no_reliable_seed_preserve_corridor"
    assert filtered is corridor


def test_ignored_player_colors_do_not_provide_core_support_in_extended_scene():
    image, corridor, room, core, blend = _two_core_scene()
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image,
        {"sparse_room_corridor_enabled": True, "sparse_room_corridor_core_scene_enabled": True},
        ignore_mask=core,
    )
    assert review["seed_pixels"] == 0
    assert filtered is corridor


def _dim_chest_scene():
    fixtures = Path(__file__).parent / "fixtures"
    image = cv2.imread(str(fixtures / "nightmare24_b1_gold_cone.png"))
    corridor = cv2.imread(str(fixtures / "nightmare24_b1_corridor_before_cleanup.png"), 0)
    room = cv2.imread(str(fixtures / "nightmare24_b1_room.png"), 0)
    ignore = cv2.imread(str(fixtures / "nightmare24_b1_ignore.png"), 0)
    assert image is not None and corridor is not None and room is not None and ignore is not None
    return image, cv2.cvtColor(image, cv2.COLOR_BGR2HSV), corridor, room, ignore


def test_real_dim_chest_seed_does_not_protect_room_fog_blend():
    image, hsv, corridor, room, ignore = _dim_chest_scene()
    before = corridor.copy()
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image, {"sparse_room_corridor_enabled": True}, hsv=hsv, ignore_mask=ignore,
    )
    assert review["reason"] == "icon_seed_room_fog_blend_removed"
    assert review["seed_pixels"] == 12
    assert review["icon_seed_rejected_components"] == 1
    assert cv2.countNonZero(filtered) == 0
    assert np.array_equal(before, corridor)


def test_icon_guard_can_be_disabled_and_reproduces_old_228_pixels():
    image, hsv, corridor, room, ignore = _dim_chest_scene()
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image,
        {"sparse_room_corridor_enabled": True, "sparse_room_corridor_icon_seed_guard_enabled": False},
        hsv=hsv, ignore_mask=ignore,
    )
    assert review["reason"] == "bounded_seed_support"
    assert cv2.countNonZero(filtered) == 228


def test_thin_seed_without_positive_blend_is_not_rejected():
    image, hsv, corridor, room, ignore = _dim_chest_scene()
    image[room > 0] = (100, 88, 88)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image, {"sparse_room_corridor_enabled": True}, hsv=hsv, ignore_mask=ignore,
    )
    assert review.get("icon_seed_rejected_components", 0) == 0
    assert cv2.countNonZero(filtered) == 228


def test_thin_seed_with_blend_but_without_bright_glyph_is_not_rejected():
    image, hsv, corridor, room, ignore = _dim_chest_scene()
    patch = hsv[118:143, 30:59]
    patch[:, :, 2] = np.minimum(patch[:, :, 2], 120)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image, {"sparse_room_corridor_enabled": True}, hsv=hsv, ignore_mask=ignore,
    )
    assert review.get("icon_seed_rejected_components", 0) == 0
    assert cv2.countNonZero(filtered) > 0


def test_two_dimensional_corridor_core_is_protected_even_near_a_glyph():
    image, hsv, corridor, room, ignore = _dim_chest_scene()
    hsv[126:134, 44:47] = (110, 75, 100)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    filtered, review = filter_sparse_room_corridor(
        corridor, room, image, {"sparse_room_corridor_enabled": True}, hsv=hsv, ignore_mask=ignore,
    )
    assert review.get("icon_seed_rejected_components", 0) == 0
    assert np.all(filtered[126:134, 44:47] == 255)
