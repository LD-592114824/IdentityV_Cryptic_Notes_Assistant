import json
from threading import Event, current_thread
from types import SimpleNamespace

import numpy as np

from src.phosphorosis_diagnostics import ObservationTrace
from src.phosphorosis_joint import Observation
from src.phosphorosis_runtime import JointController
from src.utils import imread_unicode
from test_phosphorosis_joint import backend, observation


def test_disabled_capture_skips_result_copy_and_writer_dispatch(tmp_path):
    class CannotCopy:
        def __deepcopy__(self, memo):
            raise AssertionError('Disabled diagnostics must not copy matching results')
    trace = ObservationTrace(tmp_path, False, np.zeros((24,32,3),np.uint8), difficulty='difficulty')
    trace.snapshot(SimpleNamespace(last_details=CannotCopy()))
    assert trace.roi is None and trace.payload == {}
    trace.save()
    controller = object.__new__(JointController)
    def forbidden(*args):
        raise AssertionError('Disabled diagnostics must not dispatch disk work')
    controller._writer = SimpleNamespace(submit=forbidden)
    controller._archive_after_display(trace, True)
    assert not list(tmp_path.iterdir())


def test_consecutive_observations_new_round_and_close_drain_private_samples(tmp_path, monkeypatch):
    b = backend()
    b.project_config.root_dir = tmp_path
    b.project_config.app['semantic_cv_development_roi_capture_enabled'] = True
    joint = JointController(b)
    joint.catalog = object()
    b.after = lambda delay, callback: callback() if delay == 0 else None
    source = np.zeros((48, 64, 3), np.uint8)
    b._replay_alignment_roi_provider = lambda: source
    mask = np.zeros((6, 7), np.uint8)
    details = {}
    engine = SimpleNamespace()
    candidate = observation(other=False).candidates[0]
    def match(image, **kwargs):
        value = int(image[0, 0, 0])
        mask[:] = value
        details['frame'] = [value]
        engine.last_details = details
        engine.last_preprocess = SimpleNamespace(bounds=(2, 3, 7, 6), room=mask, edges=mask, corridor=mask)
        return Observation((candidate,), str(value), 1.)
    engine.match = match
    joint._engines[joint.difficulty] = engine
    monkeypatch.setattr('src.phosphorosis_runtime.CandidateImages',
                        lambda _c, shape: (np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)))
    monkeypatch.setattr('src.phosphorosis_routes.display_images', lambda root,cat,c,base,app,players,**kw: (*base, ''))
    published = []
    def publish():
        assert b.overlay_images and b.cheatsheet.state.visible
        published.append(joint.session.generation)
    b._presentation_state_hook = publish
    receipts = []
    b._phosphorosis_display_receipt = receipts.append
    started, release = Event(), Event()
    original_write = ObservationTrace._write
    def slow_writer(trace):
        if not started.is_set():
            assert trace.metadata['generation'] in published
            started.set()
            assert release.wait(15)
        assert current_thread().name.startswith('phosphorosis-save')
        return original_write(trace)
    monkeypatch.setattr(ObservationTrace, '_write', slow_writer)

    expected = {}
    try:
        for value in range(1, 8):
            if value == 4:
                joint.new_round()
            source[:] = value
            joint.observe()
            gen = joint.session.generation
            expected[gen] = (joint._round_id, value)
            joint._matcher.submit(lambda: None).result(timeout=5)
            if value != 7:  # Leave the last completion for close(), without its UI poll.
                joint.drain()
                assert joint.session.best and not joint.busy
                if value == 1:
                    assert not started.is_set()  # State published; Qt has not confirmed paint.
                if value in (1, 4, 5):
                    joint.hud_displayed(receipts[-1])
                if value == 4:
                    # Two late receipts from the previous round, one delivered twice.
                    for observation_id in (receipts[2], receipts[1], receipts[2]):
                        joint.hud_displayed(observation_id)
            if value == 1:
                assert started.wait(5)
        assert len(published) == 6
        assert not list(tmp_path.glob('assets/debug/semantic_cv_location/phosphorosis/*'))
    finally:
        release.set()
        joint.close()
    files = list(tmp_path.glob('assets/debug/semantic_cv_location/phosphorosis/*'))
    assert len(files) == len(expected) == 7
    assert len({v[0] for v in expected.values()}) == 2
    ids = set()
    for folder in files:
        meta = json.loads((folder/'capture.json').read_text(encoding='utf8'))
        result = json.loads((folder/'result.json').read_text(encoding='utf8'))
        rid, value = expected.pop(meta['generation'])
        assert rid == meta['round_id'] == result['round_id']
        assert meta['observation_id'] == result['observation_id']
        ids.add(meta['observation_id'])
        assert result['preprocess']['frame'] == [value]
        assert result['candidates'][0]['map_id'] == candidate.template.map_id
        for name in ('input_roi','cropped_roi','masked_roi','room_mask','corridor_mask','edge_mask'):
            assert np.all(imread_unicode(folder/(name+'.png')) == value)
    assert not expected and len(ids) == 7


def test_new_round_before_match_preserves_cancelled_roi_and_discards_stale_ui(tmp_path):
    b = backend()
    b.project_config.root_dir = tmp_path
    b.project_config.app['semantic_cv_development_roi_capture_enabled'] = True
    joint = JointController(b)
    gate = Event()
    joint._matcher.submit(gate.wait, 5)
    roi = np.full((32, 48, 3), 105, np.uint8)
    old_round = joint._round_id
    joint._start_worker(joint.session.generation, roi, joint._cancel)
    roi[:] = 10
    joint.new_round()
    gate.set()
    joint.close()
    folder, = tmp_path.glob('assets/debug/semantic_cv_location/phosphorosis/*')
    result = json.loads((folder/'result.json').read_text(encoding='utf8'))
    assert result['round_id'] == old_round != joint._round_id
    assert result['error'] == 'cancelled' and result['preprocess'] == {}
    assert not result['candidates'] and not (folder/'room_mask.png').exists()
    assert np.all(imread_unicode(folder/'input_roi.png') == 105)
    assert not b.overlay_images and joint.session.best is None


def test_transient_write_retries_without_exposing_partial_sample(tmp_path, monkeypatch):
    from src import phosphorosis_diagnostics as diagnostics
    roi = np.full((32, 48, 3), 77, np.uint8)
    trace = ObservationTrace(tmp_path, True, roi, difficulty='nightmare', round_id='round-1')
    trace.snapshot(error='cancelled')
    write = diagnostics.imwrite_unicode
    attempts = []
    def fail_once(path, image):
        assert not trace.directory.exists()
        attempts.append(path)
        if len(attempts) == 1:
            raise OSError('transient write failure')
        return write(path, image)
    monkeypatch.setattr(diagnostics, 'imwrite_unicode', fail_once)
    trace.save()
    assert len(attempts) == 2
    assert {p.name for p in trace.directory.iterdir()} == {'input_roi.png','capture.json','result.json'}


def test_bridge_returns_observation_id_only_after_qt_paints():
    from multiprocessing import Pipe
    from src.ui_adapter.bridge import run_backend_bridge
    from src.presentation.qt.main_window import MainWindow
    from test_qt_ui_adapter import backend_state

    ui_pipe, backend_pipe = Pipe()
    events, scheduled = [], []
    b = backend_state()
    b.after = lambda _delay, callback: scheduled.append(callback)
    b.winfo_exists = lambda: True
    b._phosphorosis = SimpleNamespace(hud_displayed=lambda token: events.append(('saved', token)))
    window = SimpleNamespace(_closing=False, _connection_lost=False, _last_state=None, remote=ui_pipe,
        hud=SimpleNamespace(set_state=lambda state: events.append(('shown', state)),
                            paint_visible=lambda: events.append(('painted', None))))
    try:
        run_backend_bridge(b, backend_pipe)
        backend_pipe.send(('hud_state', 'preview'))
        b._phosphorosis_display_receipt('observation-id')
        MainWindow.refresh_state(window)
        assert events == [('shown','preview'), ('painted',None)]
        scheduled.pop(0)()
        assert events[-1] == ('saved','observation-id')
    finally:
        ui_pipe.close()
        backend_pipe.close()

