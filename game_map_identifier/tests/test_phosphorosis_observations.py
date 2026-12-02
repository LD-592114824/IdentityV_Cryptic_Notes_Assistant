"""Real screenshots exercise the same game-view preprocessing used by G."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.phosphorosis_joint import JointMatcher, JointSession
from src.phosphorosis_floor import read_floor_tabs
from src.phosphorosis_diagnostics import ObservationTrace
from src.phosphorosis_runtime import JointController
from src.utils import imread_unicode

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/fixtures/phosphorosis_observations'


@pytest.fixture(scope='module')
def engine():
    return JointMatcher(ROOT, 'nightmare')


def screenshot(name, scale=1.):
    image = imread_unicode(FIXTURES / (name + '.png'))
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    reading = read_floor_tabs(image)
    x, y, w, h = reading.excluded_rect
    image[y:y+h, x:x+w] = 0
    return image, reading


@pytest.mark.parametrize('floor,translation', [(-1, (236.38, 316.56)), (-2, (-5.4, 74.63))])
@pytest.mark.parametrize('canvas_scale', [1., .75, .5])
def test_real_explored_frames_recover_user_confirmed_map_and_measured_pose(engine, floor, translation, canvas_scale):
    image, reading = screenshot(f'nightmare12_b{-floor}', canvas_scale)
    result = engine.match(image, locked_map='12' if floor==-2 else None,
                          floor_hint=reading.game_floor, canvas_scale=canvas_scale, game_view=True)
    assert not result.reason
    best = result.candidates[0]
    assert (best.template.map_id, best.template.game_floor) == ('12', floor)
    assert best.score > .8
    if floor==-1:
        assert best.score > result.candidates[1].score
    assert best.scale == pytest.approx(canvas_scale / 1.49)
    assert abs(best.tx - translation[0]*canvas_scale) < 3
    assert abs(best.ty - translation[1]*canvas_scale) < 3
    assert engine.last_details['pipeline'] == 'misfortune_localize_image'
    assert engine.last_details['mask_strategy'] == 'misfortune_shared'
    assert engine.last_details['adaptive_corridor_enabled'] is False
    session = JointSession()
    for _ in range(5):
        session.accept(session.generation, result)
    assert session.locked_map is None


def test_entry_sample_uses_shared_cv_and_never_auto_confirms(engine):
    image, reading = screenshot('entrance_unknown_b1')
    result = engine.match(image, floor_hint=reading.game_floor, game_view=True)
    assert engine.last_details['pipeline'] == 'misfortune_localize_image'
    session = JointSession()
    session.accept(session.generation, result)
    assert session.locked_map is None


def test_gradient_fog_does_not_become_corridor_evidence(engine):
    gradient = np.linspace(43, 74, 1474, dtype=np.uint8)[None, :].repeat(1332, axis=0)
    image = np.stack((gradient, (gradient*.85).astype(np.uint8), (gradient*.72).astype(np.uint8)), axis=2)
    result = engine.match(image, game_view=True)
    assert result.reason and not result.candidates
    assert engine.last_details['support_pixels'] == 0


def test_developer_trace_saves_exact_input_and_match_crop(tmp_path, engine):
    image, reading = screenshot('nightmare12_b1')
    result = engine.match(image, floor_hint=-1, game_view=True)
    trace = ObservationTrace(tmp_path, True, image, difficulty='nightmare')
    trace.finish(engine, result)
    assert np.array_equal(imread_unicode(trace.directory / 'input_roi.png'), image)
    x, y, w, h = engine.last_preprocess.bounds
    assert np.array_equal(imread_unicode(trace.directory / 'cropped_roi.png'), image[y:y+h, x:x+w])
    metadata = json.loads((trace.directory / 'result.json').read_text(encoding='utf-8'))
    assert metadata['candidates'][0]['map_id'] == '12'
    assert metadata['preprocess']['match_bounds'] == [x,y,w,h]
    disabled = ObservationTrace(tmp_path/'disabled', False, image, difficulty='nightmare')
    disabled.finish(engine, result)
    assert not (tmp_path/'disabled').exists()


def test_actual_runtime_worker_uses_shared_pipeline_and_saves_result(tmp_path, engine):
    from test_phosphorosis_joint import backend
    b = backend()
    b.project_config = SimpleNamespace(root_dir=tmp_path, app={'semantic_cv_development_roi_capture_enabled': True})
    joint = JointController(b)
    joint.difficulty = 'nightmare'
    joint.catalog = engine.catalog
    joint._engines['nightmare'] = engine
    roi = imread_unicode(FIXTURES / 'entrance_unknown_b1.png')
    joint.floor_reading = read_floor_tabs(roi)
    joint.screen_roi = (830,41,1474,1332)
    joint._start_worker(joint.session.generation, roi, joint._cancel)
    payload = joint._queue.get(timeout=10)
    assert payload[3] is None
    assert engine.last_details['game_view'] is True
    assert not list(tmp_path.glob('assets/debug/semantic_cv_location/phosphorosis/*'))
    joint._queue.put(payload)
    joint.drain()
    joint.close()
    captures = list(tmp_path.glob('assets/debug/semantic_cv_location/phosphorosis/*'))
    assert len(captures) == 1 and (captures[0]/'result.json').exists()
    assert np.array_equal(imread_unicode(captures[0]/'input_roi.png'), roi)


@pytest.mark.parametrize('previous_map_state', [True, False])
def test_g_sends_open_key_once_without_probing(monkeypatch, previous_map_state):
    from src import phosphorosis_runtime
    from test_phosphorosis_joint import backend
    b = backend()
    sent = []
    b._send_game_map_toggle = lambda: sent.append(True)
    monkeypatch.setattr(phosphorosis_runtime, 'focus_game', lambda app: 1)
    joint = JointController(b)
    try:
        joint.select_difficulty('nightmare')
        joint.map_open = previous_map_state
        joint._capture_roi = lambda: pytest.fail('unexpected capture before opening')
        joint.observe()
        assert sent == [True]
        assert joint.busy and joint.map_open and len(b.scheduled) == 1
    finally:
        joint.close()


def test_real_capture_replay_keeps_floor_detection():
    from test_phosphorosis_joint import backend
    b = backend()
    roi = imread_unicode(FIXTURES/'nightmare12_b2.png')
    b._replay_alignment_roi_provider = lambda: roi
    b._replay_alignment_game_view = True
    joint = JointController(b)
    captured, _ = joint._capture_roi()
    assert captured is roi and joint.floor_reading.game_floor == -2
