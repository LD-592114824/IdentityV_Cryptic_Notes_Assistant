"""Both confirmation states share misfortune CV; only search scope changes."""
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import json

import cv2
import numpy as np
import pytest

from src.phosphorosis_joint import JointMatcher, SearchCancelled
from src.phosphorosis_floor import read_floor_tabs
from src.phosphorosis_runtime import JointController
from src.utils import imread_unicode

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/fixtures/phosphorosis_observations'


def frame(name):
    raw = imread_unicode(FIXTURES / f'{name}.png')
    reading = read_floor_tabs(raw)
    image = raw.copy()
    x, y, w, h = reading.excluded_rect
    image[y:y+h, x:x+w] = 0
    return raw, image, reading


@pytest.fixture(scope='module')
def engine():
    return JointMatcher(ROOT, 'nightmare')


def test_confirmation_never_switches_masks_or_uses_grabcut(engine, monkeypatch):
    _, image, _ = frame('wide_entry_b1')
    def forbidden(*args, **kwargs):
        pytest.fail('neither confirmation state may call GrabCut or the old phosphorosis preprocessor')
    monkeypatch.setattr(cv2, 'grabCut', forbidden)
    from src.phosphorosis_preprocess import GamePreprocessor
    monkeypatch.setattr(GamePreprocessor, 'process', forbidden)
    engine.match(image, floor_hint=-1, game_view=True)
    before = engine.last_preprocess
    engine.match(image, locked_map='12', floor_hint=-1, game_view=True)
    after = engine.last_preprocess
    assert before.bounds == after.bounds
    for name in ('room','corridor','edges'):
        assert np.array_equal(getattr(before,name),getattr(after,name))
    assert after.weak_corridor is None and after.strong_corridor is None
    assert engine.last_details['mask_strategy'] == 'misfortune_shared'


def test_real_worker_confirm_and_new_round_switch_cached_engine(tmp_path, engine, monkeypatch):
    from test_phosphorosis_joint import backend
    b = backend()
    b.project_config = SimpleNamespace(root_dir=tmp_path, app={'semantic_cv_development_roi_capture_enabled': True})
    b._replay_alignment_game_view = True
    joint = JointController(b)
    joint.difficulty = 'nightmare'
    joint.catalog = engine.catalog
    joint._engines['nightmare'] = engine
    raw, _, reading = frame('nightmare12_b1')
    original_gc = cv2.grabCut
    gc_calls = []
    def track(*args, **kwargs):
        gc_calls.append(True)
        return original_gc(*args, **kwargs)
    monkeypatch.setattr(cv2, 'grabCut', track)

    def observe():
        joint._cancel = Event()
        joint.busy = True
        joint.floor_reading = reading
        joint.screen_roi = (830, 41, raw.shape[1], raw.shape[0])
        joint.map_open = True
        joint._start_worker(joint.session.generation, raw, joint._cancel)
        payload = joint._queue.get(timeout=30)
        assert payload[3] is None
        joint._queue.put(payload)
        joint.drain()
        assert not joint.busy
        assert joint.session.best.template.map_id == '12'
        return engine.last_details['mask_strategy']

    assert observe() == 'misfortune_shared'
    assert not gc_calls and joint.session.locked_map is None
    assert b.cheatsheet.state.actions[0][1].startswith('锁定地图')
    joint.confirm(joint.confirm_token())
    assert joint.session.locked_map == '12'
    before = len(gc_calls)
    assert observe() == 'misfortune_shared'
    assert len(gc_calls) == before
    assert b.cheatsheet.state.actions[0][1].startswith('新的一局')
    stale_generation = joint.session.generation
    stale_observation = joint.session.observation
    joint.new_round()
    joint._queue.put((stale_generation, stale_observation, (None, None), None, None))
    joint.drain()
    assert joint.session.best is None and joint.session.locked_map is None
    assert observe() == 'misfortune_shared'
    assert len(gc_calls) == before == 0 and joint.session.locked_map is None
    joint.close()
    captures = sorted(tmp_path.glob('assets/debug/semantic_cv_location/phosphorosis/*'))
    assert len(captures) == 3
    records = [json.loads((p/'result.json').read_text(encoding='utf-8')) for p in captures]
    assert [r['preprocess']['mask_strategy'] for r in records] == [
        'misfortune_shared', 'misfortune_shared', 'misfortune_shared']
    assert [(p/'weak_corridor_mask.png').exists() for p in captures] == [False, False, False]


def test_cancellation_after_shared_match_does_not_offer_a_result(engine, monkeypatch):
    _, image, _ = frame('nightmare12_b1')
    cancel = Event()
    original = engine.shared.localizer._run_scale_search
    def cancel_after(**kwargs):
        result = original(**kwargs)
        cancel.set()
        return result
    monkeypatch.setattr(engine.shared.localizer, '_run_scale_search', cancel_after)
    with pytest.raises(SearchCancelled):
        engine.match(image, locked_map='12', floor_hint=-1, game_view=True, cancel=cancel)
    assert cancel.is_set()
