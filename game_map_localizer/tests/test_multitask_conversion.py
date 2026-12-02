from __future__ import annotations

import numpy as np

from deep_learning.tools.convert_annotations_to_multitask import (
    IGNORE,
    OLD_BG,
    OLD_FOG,
    SEM_BG,
    SEM_STRUCTURE,
    VIS_CLEAR,
    VIS_FOG,
    VIS_TRANSITION,
    AnnotationArrays,
    build_multitask_labels,
)


def test_transition_is_visibility_class_and_semantic_depends_on_structure() -> None:
    label = np.full((3, 4), IGNORE, dtype=np.uint8)
    weight = np.zeros((3, 4), dtype=np.uint8)
    label[0, 0] = OLD_BG
    label[0, 1] = OLD_FOG
    label[0, 2] = OLD_FOG
    weight[0, :3] = 255
    transition = np.zeros_like(label)
    transition[1, 0] = 255
    transition[1, 1] = 255
    structure = np.zeros_like(label)
    structure[0, 2] = 255
    structure[1, 1] = 255
    structure[2, 0] = 255

    arrays = AnnotationArrays(
        label=label,
        weight=weight,
        probability=None,
        manual_fog=np.zeros_like(label),
        manual_bg=np.zeros_like(label),
        transition=transition,
        auto_fog=np.zeros_like(label),
        auto_bg=np.zeros_like(label),
        auto_erase=np.zeros_like(label),
    )
    semantic, semantic_w, visibility, visibility_w, audit = build_multitask_labels(
        arrays,
        structure,
        np.zeros_like(label),
        transition_weight=180,
    )

    assert semantic[0, 0] == SEM_BG
    assert visibility[0, 0] == VIS_CLEAR
    assert semantic[0, 1] == IGNORE
    assert visibility[0, 1] == VIS_FOG
    assert semantic[0, 2] == SEM_STRUCTURE
    assert visibility[0, 2] == VIS_FOG
    assert semantic[1, 0] == IGNORE
    assert visibility[1, 0] == VIS_TRANSITION
    assert semantic[1, 1] == SEM_STRUCTURE
    assert visibility[1, 1] == VIS_TRANSITION
    assert visibility_w[1, 1] == 180
    assert semantic[2, 0] == SEM_STRUCTURE
    assert visibility[2, 0] == VIS_CLEAR
    assert semantic_w[0, 1] == 0
    assert audit["unpainted_structure_promoted"] == 1


def test_auto_erase_removes_supervision() -> None:
    label = np.array([[OLD_BG, OLD_FOG]], dtype=np.uint8)
    weight = np.array([[255, 255]], dtype=np.uint8)
    auto_erase = np.array([[255, 0]], dtype=np.uint8)
    arrays = AnnotationArrays(
        label=label,
        weight=weight,
        probability=None,
        manual_fog=np.zeros_like(label),
        manual_bg=np.zeros_like(label),
        transition=np.zeros_like(label),
        auto_fog=np.zeros_like(label),
        auto_bg=np.zeros_like(label),
        auto_erase=auto_erase,
    )
    semantic, semantic_w, visibility, visibility_w, _ = build_multitask_labels(
        arrays,
        np.zeros_like(label),
        np.zeros_like(label),
    )
    assert semantic[0, 0] == IGNORE
    assert semantic_w[0, 0] == 0
    assert visibility[0, 0] == IGNORE
    assert visibility_w[0, 0] == 0


def test_external_ignore_does_not_remove_supervised_manual_pixels() -> None:
    label = np.array([[OLD_BG, OLD_FOG, IGNORE]], dtype=np.uint8)
    weight = np.array([[255, 255, 0]], dtype=np.uint8)
    transition = np.array([[0, 0, 255]], dtype=np.uint8)
    external_ignore = np.array([[255, 255, 255]], dtype=np.uint8)
    structure = np.array([[0, 255, 255]], dtype=np.uint8)
    arrays = AnnotationArrays(
        label=label,
        weight=weight,
        probability=None,
        manual_fog=np.zeros_like(label),
        manual_bg=np.zeros_like(label),
        transition=transition,
        auto_fog=np.zeros_like(label),
        auto_bg=np.zeros_like(label),
        auto_erase=np.zeros_like(label),
    )

    semantic, semantic_w, visibility, visibility_w, _ = build_multitask_labels(
        arrays,
        structure,
        external_ignore,
        transition_weight=180,
    )

    assert semantic[0, 0] == SEM_BG
    assert semantic_w[0, 0] == 255
    assert visibility[0, 0] == VIS_CLEAR
    assert visibility_w[0, 0] == 255
    assert semantic[0, 1] == SEM_STRUCTURE
    assert semantic_w[0, 1] == 255
    assert visibility[0, 1] == VIS_FOG
    assert visibility_w[0, 1] == 255
    assert semantic[0, 2] == SEM_STRUCTURE
    assert semantic_w[0, 2] == 255
    assert visibility[0, 2] == VIS_TRANSITION
    assert visibility_w[0, 2] == 180
