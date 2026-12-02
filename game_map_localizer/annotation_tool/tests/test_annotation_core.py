from pathlib import Path

import cv2
import numpy as np
import pytest

from annotation_tool.core.annotation_io import annotation_status, load_annotation, save_annotation
from annotation_tool.core.annotation_state import AnnotationState
from annotation_tool.core.random_walker_refiner import refine
from annotation_tool.core.sample_index import parse_map_floor
from annotation_tool.core.trimap_generator import build_trimap
from annotation_tool.core.undo_redo import UndoRedo
from annotation_tool.core.segformer_prelabel_adapter import (
    SegformerPrelabelResult,
    accept_segformer_pilot_seeds,
    run_segformer_pilot_prelabel,
)
from annotation_tool.core.v7_prelabel_adapter import accept_v7_seeds, run_v7


def _state(shape=(48, 64)):
    image = np.zeros((*shape, 3), np.uint8)
    image[:, : shape[1] // 2] = (70, 60, 50)
    image[:, shape[1] // 2 :] = (25, 25, 25)
    return AnnotationState(image, np.zeros(shape, np.uint8), np.zeros(shape, np.uint8))


def test_fog_bg_scribbles_produce_clean_manual_boundary():
    state = _state()
    state.paint("fog", 10, 20, 1); state.paint("background", 52, 20, 1)
    result = refine(state.image, state.manual_fog, state.manual_bg, state.ignore, margin=48)
    assert result.probability_bg[20, 10] == 0
    assert result.probability_bg[20, 52] == 1


def test_probability_gradient_creates_transition():
    probability = np.tile(np.linspace(0, 1, 64, dtype=np.float32), (48, 1))
    zero = np.zeros(probability.shape, np.uint8)
    label, weight = build_trimap(probability, zero, zero, zero, zero, zero)
    assert np.any(label == 255)
    assert np.all(weight[label == 255] == 0)


def test_one_and_three_pixel_brush_can_edit_thin_bg_strip():
    state = _state()
    state.paint("background", 20, 20, 0)
    assert np.count_nonzero(state.manual_bg) == 1
    state.paint("background", 24, 20, 1)
    assert state.manual_bg[20, 24] == 255


def test_three_pixel_brush_line_keeps_three_pixel_width():
    state = _state((16, 24))
    state.paint_line("background", 4, 8, 18, 8, 1)
    rows = np.where(np.any(state.manual_bg > 0, axis=1))[0]
    assert rows.tolist() == [7, 8, 9]
    assert not np.any(state.manual_bg[6] > 0)
    assert not np.any(state.manual_bg[10] > 0)


def test_structure_ignore_does_not_block_trimap_probability():
    probability = np.ones((10, 10), np.float32)
    zero = np.zeros((10, 10), np.uint8); structure = zero.copy(); structure[2:8, 2:8] = 255
    label, weight = build_trimap(probability, zero, zero, zero, structure, zero)
    assert np.all(label[structure > 0] == 1)
    assert np.all(weight[structure > 0] == 255)


def test_manual_correction_can_override_automatic_structure_ignore():
    probability = np.full((10, 10), 0.5, np.float32)
    zero = np.zeros((10, 10), np.uint8); structure = zero.copy(); structure[2:8, 2:8] = 255
    manual_bg = zero.copy(); manual_bg[4:6, 4:6] = 255
    label, weight = build_trimap(probability, zero, manual_bg, zero, structure, zero)
    assert np.all(label[4:6, 4:6] == 1)
    assert np.all(weight[4:6, 4:6] == 255)


def test_manual_labels_override_other_ignore_in_trimap():
    probability = np.full((8, 8), 0.5, np.float32)
    zero = np.zeros((8, 8), np.uint8)
    other_ignore = zero.copy()
    other_ignore[2, 2] = 255
    other_ignore[3, 3] = 255
    manual_fog = zero.copy()
    manual_bg = zero.copy()
    manual_fog[2, 2] = 255
    manual_bg[3, 3] = 255

    label, weight = build_trimap(probability, manual_fog, manual_bg, zero, zero, other_ignore)

    assert label[2, 2] == 0
    assert weight[2, 2] == 255
    assert label[3, 3] == 1
    assert weight[3, 3] == 255


def test_eraser_clears_auto_v7_and_releases_structure_ignore():
    state = _state()
    state.auto_fog[10, 10] = 255
    state.auto_bg[10, 11] = 255
    state.structure_ignore[10, 10] = 255
    state.paint("eraser", 10, 10, 0)
    assert state.auto_fog[10, 10] == 0
    assert state.auto_bg[10, 11] == 255
    assert state.ignore[10, 10] == 0
    assert state.auto_erase[10, 10] == 255


def test_eraser_clears_probability_so_build_trimap_does_not_restore_auto_label():
    state = _state()
    state.auto_bg[10, 10] = 255
    state.probability_bg[10, 10] = 1.0
    state.label[10, 10] = 1
    state.weight[10, 10] = 255
    state.paint("eraser", 10, 10, 0)
    assert state.probability_bg[10, 10] == 0.5
    assert state.label[10, 10] == 255
    assert state.weight[10, 10] == 0


def test_accept_v7_seeds_keeps_only_validated_bg_and_wall_edge_bg():
    from src.fog_background_v7 import FogBackgroundV7Result
    state = _state()
    shape = state.image.shape[:2]
    zero = np.zeros(shape, np.uint8)
    safe = zero.copy(); safe[20:25, 20:25] = 255
    core = zero.copy(); core[5, 5] = 255
    result = FogBackgroundV7Result(
        fog_mask=core, bg_full_mask=zero, bg_hard_mask=zero,
        bg_confidence_map=np.zeros(shape, np.float32), fog_core=core,
        fog_blend=zero, bg_core_seed=zero, bg_edge_candidate=zero,
        debug_features={"M_safe": safe, "bg_edge_candidate": zero}, timings_ms={"total": 0.0},
    )
    accept_v7_seeds(state, result)
    assert state.auto_fog[5, 5] == 255
    assert state.auto_bg[10, 10] == 0
    assert state.auto_bg[22, 22] == 0
    assert state.probability_bg[10, 10] == 0.5


def test_accept_v7_does_not_promote_unvalidated_weak_fog_to_bg():
    from src.fog_background_v7 import FogBackgroundV7Result
    state = _state(); shape = state.image.shape[:2]; zero = np.zeros(shape, np.uint8)
    weak = zero.copy(); weak[10:15, 10:15] = 255
    result = FogBackgroundV7Result(
        fog_mask=zero, bg_full_mask=zero, bg_hard_mask=zero,
        bg_confidence_map=np.zeros(shape, np.float32), fog_core=zero,
        fog_blend=zero, bg_core_seed=zero, bg_edge_candidate=zero,
        debug_features={"M_safe": zero, "bg_edge_candidate": zero}, timings_ms={"total": 0.0},
    )
    accept_v7_seeds(state, result)
    assert np.count_nonzero(state.auto_bg) == 0
    assert state.probability_bg[12, 12] == 0.5


def test_accept_v7_preserves_user_painted_and_erased_pixels():
    from src.fog_background_v7 import FogBackgroundV7Result
    state = _state(); shape = state.image.shape[:2]; zero = np.zeros(shape, np.uint8)
    state.manual_fog[1, 1] = 255
    state.manual_bg[1, 2] = 255
    state.transition[1, 3] = 255
    state.auto_erase[1, 4] = 255
    state.auto_transition[1, 5] = 255
    state.auto_bg[1, 1:5] = 255
    state.auto_fog[1, 1:5] = 0
    state.probability_bg[1, 1:5] = 0.25
    fog = zero.copy(); fog[1, 1:6] = 255
    bg = zero.copy(); bg[2, 1:6] = 255
    result = FogBackgroundV7Result(
        fog_mask=fog, bg_full_mask=bg, bg_hard_mask=bg,
        bg_confidence_map=np.zeros(shape, np.float32), fog_core=fog,
        fog_blend=zero, bg_core_seed=zero, bg_edge_candidate=zero,
        debug_features={"M_safe": zero, "bg_edge_candidate": zero}, timings_ms={"total": 0.0},
    )
    accept_v7_seeds(state, result)
    assert np.all(state.probability_bg[1, 1:5] == 0.25)
    assert np.all(state.auto_bg[1, 1:5] == 255)
    assert state.auto_transition[1, 5] == 0
    assert state.auto_fog[1, 5] == 255
    assert state.probability_bg[1, 5] == 0.0
    assert state.auto_bg[2, 1] == 255
    assert state.probability_bg[2, 1] == 1.0


def test_accept_v7_rejects_candidates_on_effective_ignore():
    from src.fog_background_v7 import FogBackgroundV7Result
    state = _state(); shape = state.image.shape[:2]; zero = np.zeros(shape, np.uint8)
    effective_ignore = zero.copy(); effective_ignore[3, 3] = 255; effective_ignore[4, 4] = 255
    fog = zero.copy(); fog[3, 3] = 255
    bg = zero.copy(); bg[4, 4] = 255
    result = FogBackgroundV7Result(
        fog_mask=fog, bg_full_mask=bg, bg_hard_mask=bg,
        bg_confidence_map=np.zeros(shape, np.float32), fog_core=fog,
        fog_blend=zero, bg_core_seed=zero, bg_edge_candidate=zero,
        debug_features={"M_safe": zero, "bg_edge_candidate": zero, "v7_effective_ignore_mask": effective_ignore},
        timings_ms={"total": 0.0},
    )
    accept_v7_seeds(state, result)
    assert state.auto_fog[3, 3] == 0
    assert state.auto_bg[4, 4] == 0
    assert state.probability_bg[3, 3] == 0.5
    assert state.probability_bg[4, 4] == 0.5


def test_segformer_pilot_prelabel_subtracts_structure_and_ignore(monkeypatch):
    import annotation_tool.core.segformer_prelabel_adapter as adapter

    state = _state((8, 8))
    room = np.zeros((8, 8), np.uint8); room[1, 1] = 255
    corridor = np.zeros((8, 8), np.uint8); corridor[2, 2] = 255
    ignore = np.zeros((8, 8), np.uint8); ignore[3, 3] = 255
    raw_bg = np.zeros((8, 8), np.uint8); raw_bg[1, 1] = 255; raw_bg[4, 4] = 255
    raw_fog = np.zeros((8, 8), np.uint8); raw_fog[2, 2] = 255; raw_fog[3, 3] = 255; raw_fog[5, 5] = 255

    class FakePrediction:
        probability = np.ones((8, 8), np.float32)
        background_mask = raw_bg
        fog_mask = raw_fog
        fog_probability = np.zeros((8, 8), np.float32)
        transition_probability = np.zeros((8, 8), np.float32)
        model_family = "multitask"

    monkeypatch.setattr(adapter, "_infer_segformer_background", lambda *args, **kwargs: FakePrediction())
    result = run_segformer_pilot_prelabel(state.image, room, corridor, ignore)
    assert result.background_mask[1, 1] == 0
    assert result.background_mask[4, 4] == 255
    assert result.fog_mask[2, 2] == 0
    assert result.fog_mask[3, 3] == 0
    assert result.fog_mask[5, 5] == 255
    assert result.probability_bg[1, 1] == 0.5
    assert result.probability_bg[3, 3] == 0.5


def test_accept_segformer_pilot_prelabel_imports_editable_auto_layers():
    state = _state((8, 8))
    bg = np.zeros((8, 8), np.uint8); bg[2, 2] = 255; bg[4, 4] = 255
    fog = np.zeros((8, 8), np.uint8); fog[3, 3] = 255; fog[5, 5] = 255
    transition = np.zeros((8, 8), np.uint8); transition[1, 1] = 255; transition[5, 5] = 255
    state.manual_bg[4, 4] = 255
    state.auto_erase[5, 5] = 255
    result = SegformerPrelabelResult(
        background_mask=bg,
        fog_mask=fog,
        transition_mask=transition,
        probability_bg=np.full((8, 8), 0.5, np.float32),
        fog_probability=None,
        transition_probability=None,
        model_family="multitask",
        debug_features={},
    )
    accept_segformer_pilot_seeds(state, result)
    assert state.auto_bg[2, 2] == 255
    assert state.probability_bg[2, 2] == 1.0
    assert state.auto_fog[3, 3] == 255
    assert state.probability_bg[3, 3] == 0.0
    assert state.auto_transition[1, 1] == 255
    assert state.auto_bg[4, 4] == 0
    assert state.auto_fog[5, 5] == 0
    assert state.auto_transition[5, 5] == 0
    state.paint("eraser", 2, 2, 0)
    assert state.auto_bg[2, 2] == 0
    state.paint("eraser", 1, 1, 0)
    assert state.auto_transition[1, 1] == 0
    state.paint("fog", 2, 2, 0)
    assert state.manual_fog[2, 2] == 255


def test_auto_transition_builds_trimap_ignore_but_manual_can_override():
    state = _state((8, 8))
    state.probability_bg[:] = 1.0
    state.auto_transition[2, 2] = 255
    state.auto_transition[3, 3] = 255
    state.manual_bg[3, 3] = 255
    label, weight = build_trimap(
        state.probability_bg,
        state.manual_fog,
        state.manual_bg,
        state.transition,
        state.structure_ignore,
        state.other_ignore,
        auto_transition=state.auto_transition,
    )
    assert label[2, 2] == 255
    assert weight[2, 2] == 0
    assert label[3, 3] == 1
    assert weight[3, 3] == 255


def test_run_v7_adds_runtime_icon_ignore(monkeypatch, tmp_path: Path):
    from src.fog_background_v7 import FogBackgroundV7Result
    import annotation_tool.core.v7_prelabel_adapter as adapter
    shape = (8, 8)
    image = np.zeros((*shape, 3), np.uint8)
    zero = np.zeros(shape, np.uint8)
    base_ignore = zero.copy(); base_ignore[0, 0] = 255
    player = zero.copy(); player[1, 1] = 255
    door = zero.copy(); door[2, 2] = 255
    exit_icon = zero.copy(); exit_icon[3, 3] = 255
    monster = zero.copy(); monster[4, 4] = 255
    captured = {}

    monkeypatch.setattr(adapter, "fast_player_marker_ignore_mask", lambda _image, _cfg: player)
    monkeypatch.setattr(adapter, "fast_yellow_door_ignore_mask", lambda _image, _cfg: door)
    monkeypatch.setattr(adapter, "fast_exit_icon_ignore_mask", lambda _image, _cfg: exit_icon)
    monkeypatch.setattr(adapter, "fast_monster_chest_ignore_mask", lambda _image, _cfg: monster)

    def fake_segment(_image, _room, _corridor, ignore, _cfg):
        captured["ignore"] = ignore.copy()
        return FogBackgroundV7Result(
            fog_mask=zero.copy(), bg_full_mask=zero.copy(), bg_hard_mask=zero.copy(),
            bg_confidence_map=np.zeros(shape, np.float32), fog_core=zero.copy(),
            fog_blend=zero.copy(), bg_core_seed=zero.copy(), bg_edge_candidate=zero.copy(),
            debug_features={}, timings_ms={"total": 0.0},
        )

    monkeypatch.setattr(adapter, "segment_fog_background_v7", fake_segment)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("fog_background_v7: {}\n", encoding="utf-8")
    result = run_v7(image, zero, zero, base_ignore, config_path)

    expected = base_ignore.copy()
    for mask in (player, door, exit_icon, monster):
        expected = cv2.bitwise_or(expected, mask)
    assert np.array_equal(captured["ignore"], expected)
    assert np.array_equal(result.debug_features["runtime_icon_ignore_mask"], cv2.bitwise_or(cv2.bitwise_or(cv2.bitwise_or(player, door), exit_icon), monster))
    assert np.array_equal(result.debug_features["v7_effective_ignore_mask"], expected)


def test_trimap_does_not_force_blank_rectangle_from_reapplied_static_ignore():
    probability = np.full((12, 16), 0.5, np.float32)
    zero = np.zeros((12, 16), np.uint8)
    # A crop-only sample has no original-ROI static rectangle. Manual BG must
    # remain visible in the upper-right area.
    manual_bg = zero.copy(); manual_bg[1:5, 11:15] = 255
    label, weight = build_trimap(probability, zero, manual_bg, zero, zero, zero)
    assert np.all(label[1:5, 11:15] == 1)
    assert np.all(weight[1:5, 11:15] == 255)


def test_manual_override_beats_random_walker_probability():
    probability = np.ones((8, 8), np.float32)
    fog = np.zeros((8, 8), np.uint8); fog[3, 3] = 255; zero = np.zeros_like(fog)
    label, _ = build_trimap(probability, fog, zero, zero, zero, zero)
    assert label[3, 3] == 0


def test_manual_override_beats_v7_auto_probability():
    probability = np.ones((8, 8), np.float32)
    fog = np.zeros((8, 8), np.uint8); fog[2, 2] = 255; zero = np.zeros_like(fog)
    label, _ = build_trimap(probability, fog, zero, zero, zero, zero)
    assert label[2, 2] == 0


def test_explicit_transition_is_ignore():
    probability = np.ones((8, 8), np.float32)
    transition = np.zeros((8, 8), np.uint8); transition[4, 4] = 255; zero = np.zeros_like(transition)
    label, weight = build_trimap(probability, zero, zero, transition, zero, zero)
    assert label[4, 4] == 255 and weight[4, 4] == 0


def test_only_one_random_walker_class_refuses_refinement():
    state = _state(); state.manual_fog[10, 10] = 255
    with pytest.raises(ValueError):
        refine(state.image, state.manual_fog, state.manual_bg, state.ignore)


def test_save_reload_is_lossless(tmp_path: Path):
    state = _state(); state.paint("fog", 10, 10, 1); state.paint("background", 50, 10, 1)
    state.probability_bg[:] = np.linspace(0, 1, state.probability_bg.size).reshape(state.probability_bg.shape)
    state.label, state.weight = build_trimap(state.probability_bg, state.manual_fog, state.manual_bg,
                                             state.transition, state.structure_ignore, state.other_ignore)
    save_annotation(tmp_path, "sample", state)
    restored = _state()
    assert load_annotation(tmp_path, "sample", restored)
    for name in ("manual_fog", "manual_bg", "transition", "probability_bg", "label", "weight"):
        assert np.array_equal(getattr(state, name), getattr(restored, name))


def test_local_refinement_preserves_probability_outside_bbox():
    state = _state((80, 100)); state.manual_fog[35, 40] = 255; state.manual_bg[35, 60] = 255
    previous = np.full((80, 100), 0.123, np.float32)
    result = refine(state.image, state.manual_fog, state.manual_bg, state.ignore,
                    bbox=(35, 30, 65, 45), margin=5, previous_probability=previous)
    x0, y0, x1, y1 = result.used_bbox
    outside = np.ones(previous.shape, bool); outside[y0:y1, x0:x1] = False
    assert np.all(result.probability_bg[outside] == previous[outside])


def test_undo_redo_restores_stroke():
    state = _state(); history = UndoRedo(50); history.push(state.snapshot())
    state.paint("fog", 10, 10, 1)
    assert history.undo(state) and state.manual_fog[10, 10] == 0
    assert history.redo(state) and state.manual_fog[10, 10] == 255


def test_annotation_status_defaults_and_reads_saved_metadata(tmp_path: Path):
    assert annotation_status(tmp_path, "missing") == "unlabelled"
    state = _state()
    state.status = "review"
    save_annotation(tmp_path, "sample", state)
    assert annotation_status(tmp_path, "sample") == "review"


def test_sample_index_parses_normal_and_nightmare_map_floor():
    assert parse_map_floor("20260806_010153_840_map_01_1st") == ("map_01", "1st")
    assert parse_map_floor("20260822_023113_382_nightmare_08_b1") == ("nightmare_08", "b1")
