import cv2
import numpy as np

from src.visualization import (
    STRUCTURE_OVERLAY_BGR,
    TRANSITION_OVERLAY_BGR,
    _mask_on_canvas,
    draw_fog_background_overlay,
)


def test_final_masks_are_rebased_onto_original_roi() -> None:
    original = np.full((30, 40, 3), 80, dtype=np.uint8)
    fog_local = np.zeros((6, 8), dtype=np.uint8)
    background_local = np.zeros_like(fog_local)
    map_local = np.zeros_like(fog_local)
    transition_local = np.zeros_like(fog_local)
    fog_local[:, :3] = 255
    background_local[:, 3:6] = 255
    map_local[:, 6:] = 255
    transition_local[0:3, 4:6] = 255

    offset = (12, 9)
    fog = _mask_on_canvas(fog_local, original.shape[:2], offset)
    background = _mask_on_canvas(background_local, original.shape[:2], offset)
    visible = _mask_on_canvas(map_local, original.shape[:2], offset)
    transition = _mask_on_canvas(transition_local, original.shape[:2], offset)
    overlay = draw_fog_background_overlay(
        original,
        fog,
        background,
        map_mask=visible,
        transition_mask=transition,
    )

    assert overlay.shape == original.shape
    assert np.array_equal(overlay[5, 5], original[5, 5])
    assert not np.array_equal(overlay[10, 13], original[10, 13])
    assert not np.array_equal(overlay[10, 16], original[10, 16])
    assert not np.array_equal(overlay[10, 19], original[10, 19])
    assert not np.array_equal(overlay[10, 13], overlay[10, 16])
    assert not np.array_equal(overlay[10, 16], overlay[10, 19])
    assert not np.array_equal(overlay[9, 16], overlay[10, 15])


def test_structure_and_transition_colors_match_viewer_legend(tmp_path) -> None:
    original = np.zeros((1, 2, 3), dtype=np.uint8)
    empty = np.zeros((1, 2), dtype=np.uint8)
    structure = empty.copy()
    transition = empty.copy()
    structure[0, 0] = 255
    transition[0, 1] = 255

    overlay = draw_fog_background_overlay(
        original,
        empty,
        empty,
        map_mask=structure,
        transition_mask=transition,
    )
    output_path = tmp_path / "overlay.png"
    assert cv2.imwrite(str(output_path), overlay)

    saved_bgr = cv2.imread(str(output_path), cv2.IMREAD_COLOR)
    expected_structure = np.rint(np.asarray(STRUCTURE_OVERLAY_BGR) * 0.42).astype(np.uint8)
    expected_transition = np.rint(np.asarray(TRANSITION_OVERLAY_BGR) * 0.42).astype(np.uint8)
    assert np.allclose(saved_bgr[0, 0], expected_structure, atol=1)
    assert np.allclose(saved_bgr[0, 1], expected_transition, atol=1)

    structure_rgb = saved_bgr[0, 0][::-1]
    transition_rgb = saved_bgr[0, 1][::-1]
    assert structure_rgb[0] > structure_rgb[1] > structure_rgb[2]
    assert transition_rgb[2] > transition_rgb[1] > transition_rgb[0]
