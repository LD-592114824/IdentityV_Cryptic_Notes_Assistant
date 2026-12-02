"""Locked-map continuity is independent of UI request cancellation tokens."""
from types import SimpleNamespace

import cv2
import numpy as np

from src.phosphorosis_joint import JointMatcher, Observation
from src.phosphorosis_runtime import JointController
from src.phosphorosis_shared_cv import shared_localizer
from test_phosphorosis_joint import ROOT, backend


def test_completed_g_reuses_anchor_but_interrupt_and_round_reset_do_not():
    b = backend()
    b._replay_alignment_roi_provider = lambda: None
    j = JointController(b)
    j.select_difficulty('nightmare')
    j.session.locked_map = '02'
    roi = np.zeros((80, 100, 3), np.uint8)
    j._capture_roi = lambda: (roi, (0, 0, 100, 80))
    keys = []
    def match(image, **kwargs):
        keys.append(kwargs['session_key'])
        return Observation((), 'empty', 0, 'empty')
    j._engines['nightmare'] = SimpleNamespace(match=match)
    def run_g():
        j.observe()
        while not j._outstanding:
            b.scheduled.pop(0)()
        payload = j._queue.get(timeout=3)
        j._queue.put(payload)
        j.drain()
        return j.session.generation
    try:
        gen1 = run_g()
        gen2 = run_g()
        assert gen2 != gen1 and keys[0] == keys[1]
        j.busy = True
        j.cancel()
        run_g()
        assert keys[-1] != keys[-2]
        j._failed('capture failed')
        run_g()
        assert keys[-1] != keys[-2]
        j.new_round(show=False)
        j.session.locked_map = '02'
        run_g()
        assert keys[-1] != keys[-2]
    finally:
        j.close()


def test_fast_predictor_translation_and_blank_rejection():
    localizer, _, _ = shared_localizer(ROOT)
    edge = np.zeros((900, 1200), np.uint8)
    rng = np.random.default_rng(45)
    for x, y in rng.integers((150, 150), (900, 700), size=(60, 2)):
        cv2.rectangle(edge, (int(x), int(y)), (int(x+23), int(y+31)), 255, 2)
    shifted = cv2.warpAffine(edge, np.float32([[1, 0, 72], [0, 1, -43]]), (1200, 900))
    result = localizer._estimate_temporal_translation_fast(edge, shifted, max_shift_px=200)
    assert result is not None and result[2] > .08
    assert np.allclose(result[:2], (72, -43), atol=2)
    assert localizer._estimate_temporal_translation_fast(edge, shifted, max_shift_px=20) is None
    assert localizer._estimate_temporal_translation_fast(edge, np.zeros_like(edge), max_shift_px=200) is None


def test_predictor_opt_in_keeps_old_mode_estimator(monkeypatch):
    localizer, _, _ = shared_localizer(ROOT)
    seen = []
    monkeypatch.setattr(localizer, 'temporal_candidate', lambda **kw: seen.append(kw['estimate']))
    for cfg in ({}, {'temporal_alignment_fast_prediction': True}):
        localizer._temporal_alignment_candidate(state=None, current_edge=None, map_id='x', fixed_scale=1.49, cfg=cfg)
    assert seen == [localizer._estimate_temporal_translation, localizer._estimate_temporal_translation_fast]


def test_structure_failure_invalidates_previous_anchor(monkeypatch):
    from src.phosphorosis_shared_cv import InsufficientStructure
    engine = JointMatcher(ROOT, 'nightmare')
    engine.shared.last_lock = '02'
    state = engine.shared.localizer._TEMPORAL_ALIGNMENT_STATE
    state['previous'] = {'score': .95}
    monkeypatch.setattr(engine.shared, 'template', lambda _: None)
    def fail(*args, **kwargs):
        raise InsufficientStructure()
    monkeypatch.setattr(engine.shared.localizer, 'localize_image', fail)
    result = engine.match(np.zeros((120, 160, 3), np.uint8), locked_map='02', floor_hint=-3, game_view=True)
    assert result.reason and not result.candidates
    assert not state
