from __future__ import annotations

import cv2
import numpy as np

from annotation_tool.core.annotation_state import AnnotationState
from annotation_tool.core.undo_redo import UndoRedo
from annotation_tool.repair.transition_hole_repair import (
    apply_transition_hole_repair,
    detect_transition_holes,
)


def _zero(shape=(50, 50)):
    return np.zeros(shape, np.uint8)


def _detect(unpainted, bg=None, fog=None, transition=None, ignore=None, **kwargs):
    shape = unpainted.shape
    return detect_transition_holes(
        unpainted,
        _zero(shape) if bg is None else bg,
        _zero(shape) if fog is None else fog,
        _zero(shape) if transition is None else transition,
        _zero(shape) if ignore is None else ignore,
        **kwargs,
    )


def test_one_pixel_transition_hole_repairs_as_t1():
    transition = _zero()
    transition[20:31, 20:31] = 255
    transition[25, 25] = 0
    unpainted = _zero()
    unpainted[25, 25] = 255

    result = _detect(unpainted, transition=transition)

    assert result["num_components"] == 1
    assert result["repair_mask"][25, 25] == 255
    assert any(c["matched_rule"] == "T1" for c in result["components"])


def test_three_by_three_transition_hole_repairs_as_t1():
    transition = _zero()
    transition[18:33, 18:33] = 255
    transition[24:27, 24:27] = 0
    unpainted = _zero()
    unpainted[24:27, 24:27] = 255

    result = _detect(unpainted, transition=transition)

    assert result["num_components"] == 1
    assert np.count_nonzero(result["repair_mask"][24:27, 24:27]) == 9


def test_fog_bg_boundary_near_transition_repairs_as_t2():
    fog = _zero()
    bg = _zero()
    transition = _zero()
    fog[18:33, 15:25] = 255
    bg[18:33, 26:36] = 255
    transition[22:24, 24:27] = 255
    unpainted = _zero()
    unpainted[24:26, 25] = 255

    result = _detect(unpainted, bg=bg, fog=fog, transition=transition)

    assert result["num_components"] == 1
    assert result["components"][0]["matched_rule"] == "T2"


def test_high_unpainted_structure_support_is_not_repaired():
    transition = _zero()
    transition[21:30, 21:30] = 255
    transition[25, 25] = 0
    unpainted = _zero()
    unpainted[25, 25] = 255
    support = _zero()
    support[24:27, 24:27] = 255
    support[25, 25] = 0

    result = _detect(unpainted, transition=transition, confirmed_structure_mask=support)

    assert result["num_components"] == 0
    assert np.count_nonzero(result["repair_mask"]) == 0


def test_elongated_narrow_component_is_not_repaired():
    transition = _zero()
    transition[18:34, 18:34] = 255
    transition[25, 20:30] = 0
    unpainted = _zero()
    unpainted[25, 20:30] = 255

    result = _detect(unpainted, transition=transition)

    assert result["num_components"] == 0
    assert any(c["skip_reason"] == "elongated" for c in result["components"])


def test_component_larger_than_max_area_is_not_repaired():
    transition = _zero()
    transition[10:35, 10:35] = 255
    transition[20:26, 20:26] = 0
    unpainted = _zero()
    unpainted[20:26, 20:26] = 255

    result = _detect(unpainted, transition=transition)

    assert result["num_components"] == 0
    assert any(c["skip_reason"] == "too_large" for c in result["components"])


def test_component_touching_roi_border_is_not_repaired():
    transition = _zero()
    transition[0:8, 0:8] = 255
    transition[0, 4] = 0
    unpainted = _zero()
    unpainted[0, 4] = 255

    result = _detect(unpainted, transition=transition)

    assert result["num_components"] == 0
    assert any(c["skip_reason"] == "touch_roi_border" for c in result["components"])


def test_high_ignore_context_is_not_repaired():
    transition = _zero()
    ignore = _zero()
    transition[20:31, 20:31] = 255
    transition[25, 25] = 0
    ignore[24:27, 24:27] = 255
    ignore[25, 25] = 0
    unpainted = _zero()
    unpainted[25, 25] = 255

    result = _detect(unpainted, transition=transition, ignore=ignore)

    assert result["num_components"] == 0
    assert any(c["skip_reason"] == "high_ignore_context" for c in result["components"])


def test_large_unpainted_structure_is_not_repaired():
    transition = _zero((100, 100))
    transition[10:90, 10:90] = 255
    transition[35:65, 35:65] = 0
    unpainted = _zero((100, 100))
    unpainted[35:65, 35:65] = 255

    result = _detect(unpainted, transition=transition)

    assert result["num_components"] == 0
    assert np.count_nonzero(result["repair_mask"]) == 0


def test_preview_does_not_modify_inputs():
    transition = _zero()
    transition[20:31, 20:31] = 255
    transition[25, 25] = 0
    unpainted = _zero()
    unpainted[25, 25] = 255
    before_transition = transition.copy()
    before_unpainted = unpainted.copy()

    _detect(unpainted, transition=transition)

    assert np.array_equal(transition, before_transition)
    assert np.array_equal(unpainted, before_unpainted)


def test_apply_only_changes_repair_mask_pixels():
    transition = _zero()
    transition[10, 10] = 255
    repair = _zero()
    repair[20, 20] = 255

    after = apply_transition_hole_repair(transition, repair)

    assert after[10, 10] == 255
    assert after[20, 20] == 255
    assert np.count_nonzero(after != transition) == 1


def test_undo_restores_full_transition_repair():
    state = AnnotationState(np.zeros((30, 30, 3), np.uint8), _zero((30, 30)), _zero((30, 30)))
    history = UndoRedo(5)
    repair = _zero((30, 30))
    repair[12:15, 12:15] = 255
    history.push(state.snapshot())
    state.transition = apply_transition_hole_repair(state.transition, repair)

    assert np.count_nonzero(state.transition) == 9
    assert history.undo(state)
    assert np.count_nonzero(state.transition) == 0


def test_existing_bg_fog_ignore_are_not_candidate_or_overwritten():
    transition = _zero()
    transition[20:31, 20:31] = 255
    transition[25, 25] = 0
    bg = _zero()
    fog = _zero()
    ignore = _zero()
    bg[25, 24] = 255
    fog[25, 26] = 255
    ignore[24, 25] = 255
    unpainted = _zero()
    unpainted[25, 25] = 255
    unpainted[25, 24] = 255
    unpainted[25, 26] = 255
    unpainted[24, 25] = 255

    result = _detect(unpainted, bg=bg, fog=fog, transition=transition, ignore=ignore)
    after = apply_transition_hole_repair(transition, result["repair_mask"])

    assert result["repair_mask"][25, 24] == 0
    assert result["repair_mask"][25, 26] == 0
    assert result["repair_mask"][24, 25] == 0
    assert after[25, 25] == 255
    assert after[25, 24] == transition[25, 24]


def test_existing_transition_remains_unchanged():
    transition = _zero()
    transition[15, 15] = 255
    repair = _zero()
    repair[20, 20] = 255

    after = apply_transition_hole_repair(transition, repair)

    assert after[15, 15] == 255
