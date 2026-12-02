from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from src.phosphorosis_joint import JointMatcher, render_candidate
from src.phosphorosis_runtime import JointController
from src.utils import imread_unicode
from test_phosphorosis_joint import ROOT, backend, observation


@pytest.mark.parametrize('floor,locked', [(-1,False),(-2,True)])
def test_real_g_overlay_then_player_on_correct_floor(monkeypatch, floor, locked):
    b = backend()
    b.project_config.app['semantic_cv_development_roi_capture_enabled'] = False
    joint = JointController(b)
    joint.select_difficulty('nightmare')
    engine = JointMatcher(ROOT, 'nightmare')
    joint._engines['nightmare'] = engine
    if locked:
        joint.session.locked_map = '12'
    roi = imread_unicode(ROOT/f'tests/fixtures/phosphorosis_observations/nightmare12_b{-floor}.png')
    b._replay_alignment_roi_provider = lambda: roi
    b._replay_alignment_game_view = True
    events = []
    submit_overlay = b.route_overlay.show_image
    def show(*args):
        submit_overlay(*args)
        events.append('overlay visible')
    b.route_overlay.show_image = show
    original = engine.shared.localizer.detect_player_icon
    def detect(*args):
        assert events == ['overlay visible']
        events.append('detect')
        return original(*args)
    monkeypatch.setattr(engine.shared.localizer, 'detect_player_icon', detect)
    try:
        joint.observe()
        b.scheduled.pop(0)()
        joint._matcher.submit(lambda: None).result(timeout=20)
        assert events == []
        joint.drain()
        joint._player_worker.submit(lambda: None).result(timeout=20)
        joint.drain()
        assert events == ['overlay visible','detect']
        candidate = joint.session.best
        assert candidate.template.map_id == '12' and candidate.template.game_floor == floor
        marker, = joint._players
        assert marker['player_id'] == '1'
        x,y = np.rint(marker['template']).astype(int)
        clean = imread_unicode(candidate.template.path)
        assert np.array_equal(joint._base_images[0], clean)
        assert list(joint.hud_image[y,x]) == marker['color_bgr'] == [0,255,255]
        # No viewport box or any other drawing outside the player dot/label.
        changed_y, changed_x = np.where(np.any(joint.hud_image != clean,axis=2))
        assert max(abs(changed_y-y)) < 120 and max(abs(changed_x-x)) < 220
        assert len(b.overlay_images) == 1
        controls = b.project_config.app.setdefault('phosphorosis_routes',{})
        controls['nightmare'] = {'layout':'four','source':'clean_template'}
        joint.refresh_display()
        marked = joint.hud_image.copy()
        joint._players = []
        joint.refresh_display()
        dy,dx = np.where(np.any(marked != joint.hud_image,axis=2))
        assert marked.shape==(852,380,3)
        assert len(dx) and set(dx//380) == {0} and set(dy//284) == {-floor-1}
        assert events.count('detect') == 1
    finally:
        joint.close()


@pytest.mark.parametrize('change', ['different_candidate','new_round','map_closed'])
def test_late_marker_result_cannot_replace_current_selection(change):
    b = backend()
    joint = JointController(b)
    joint.select_difficulty('difficulty')
    obs = observation()
    joint.session.accept(joint.session.generation, obs)
    joint.map_open = True
    joint.roi = np.zeros((160,200,3),np.uint8)
    joint.screen_roi = (10,10,200,160)
    joint._base_images = render_candidate(obs.candidates[0],joint.roi.shape)
    started, release = Event(), Event()
    def detect(image, candidate, report, scale, excluded):
        if candidate == obs.candidates[0]:
            started.set()
            assert release.wait(10)
        return [dict(player_id='1',color_bgr=[0,255,255],template=[100*int(candidate.template.map_id),100])]
    joint._engines[joint.difficulty] = SimpleNamespace(
        players_after_alignment=detect, last_details={'shared_results':{c.template.key:{} for c in obs.candidates}})
    try:
        joint.refresh_display()
        assert started.wait(5)
        if change == 'new_round':
            joint.new_round()
        elif change == 'map_closed':
            b.down.add(0x1B)
            joint.poll_hotkeys()
            assert not joint.map_open
        else:
            joint.confirm(joint.confirm_token(),obs.candidates[1].template.map_id)
        release.set()
        joint._player_worker.submit(lambda: None).result(timeout=5)
        joint.drain()
        if change == 'new_round':
            assert joint.hud_image is None and joint._players == []
        elif change == 'map_closed':
            assert joint._players[0]['template'] == [100,100]
            assert len(b.overlay_images) == 1
        else:
            assert joint.session.locked_map == '02'
            assert joint._players[0]['template'] == [200,100]
    finally:
        release.set()
        joint.close()
