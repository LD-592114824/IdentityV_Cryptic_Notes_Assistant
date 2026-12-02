
import numpy as np
import pytest

from src.phosphorosis_joint import JointMatcher
from src.phosphorosis_runtime import JointController
from src.phosphorosis_floor import read_floor_tabs
from src.utils import imread_unicode
from test_phosphorosis_joint import ROOT, backend, observation


def click(joint, label):
    b=joint.backend
    action=next(key for key,text in b.cheatsheet.state.actions if text.startswith(label))
    b.cheatsheet.invoke(b.cheatsheet.state.revision,action)
    b.scheduled.pop()()


@pytest.mark.parametrize('has_candidate',[True,False])
def test_manual_selection_covers_every_available_map_and_invalidates_old_pose(has_candidate):
    b=backend(); j=JointController(b); j.select_difficulty('difficulty')
    if has_candidate:
        obs=observation(other=False)
        j.session.accept(j.session.generation,obs)
        j.hud_image=np.zeros((80,120,3),np.uint8)
    j.present_hud()
    if has_candidate:
        assert [text for _,text in b.cheatsheet.state.actions]==['锁定地图  Enter','手动选图']
    click(j,'手动选图')
    assert {mid for mid,_,_ in b.cheatsheet.state.choices}==set(j.catalog.map_ids)
    assert '06' not in j.catalog.map_ids
    click(j,'12')
    assert j.session.locked_map=='12' and j.session.best is None
    assert j.hud_image is None and b.cheatsheet.state.actions[0][1].startswith('新的一局')
    j.close()


def test_real_unlocked_progress_comes_from_each_candidate_locked_search_has_no_progress():
    b=backend();j=JointController(b);j.select_difficulty('nightmare')
    roi=imread_unicode(ROOT/'tests/fixtures/phosphorosis_observations/nightmare12_b1.png')
    b._replay_alignment_roi_provider=lambda:roi
    b._replay_alignment_game_view=True
    b.project_config.app['semantic_cv_development_roi_capture_enabled']=False
    b.after=lambda delay,cb: cb() if delay==0 else None
    engine=JointMatcher(ROOT,'nightmare');j._engines['nightmare']=engine
    progress=[]
    match=engine.match
    def record(*args,**kwargs):
        callback=kwargs.get('progress')
        if callback:
            def update(n,total):
                progress.append((n,total))
                callback(n,total)
            kwargs['progress']=update
        return match(*args,**kwargs)
    engine.match=record
    try:
        j.observe()
        assert b.cheatsheet.state.title=='磷光症 · 地图搜索'
        j._matcher.submit(lambda:None).result(timeout=30);j.drain()
        count=len(engine.catalog.map_ids)
        assert progress==[(i,count) for i in range(1,count+1)]
        assert j._progress is None and b.overlay_images
        assert [text for _,text in b.cheatsheet.state.actions]==['锁定地图  Enter','手动选图']
        j.confirm(j.confirm_token())
        progress.clear();j.observe()
        assert not b.cheatsheet.state.visible
        j._matcher.submit(lambda:None).result(timeout=30);j.drain()
        assert not progress and j._progress is None
        assert b.cheatsheet.state.actions[0][1].startswith('新的一局')
    finally:
        j.close()


def test_open_zoom_search_close_and_locked_reopen(monkeypatch):
    from src import phosphorosis_runtime as live
    b=backend(); j=JointController(b); j.select_difficulty('nightmare')
    monkeypatch.setattr(live,'focus_game',lambda cfg:7)
    monkeypatch.setattr(live,'game_has_focus',lambda hwnd:True)
    frame=imread_unicode(ROOT/'tests/fixtures/phosphorosis_observations/nightmare12_b1.png')
    game={'open':False};events=[]
    def capture():
        roi=frame if game['open'] else np.zeros_like(frame)
        j.floor_reading=read_floor_tabs(roi);events.append('capture')
        return roi,(10,10,frame.shape[1],frame.shape[0])
    def open_game():
        events.append('open'); game['open']=not game['open']
    def match(*args):
        assert game['open'];events.append('match');j.busy=False
    j._capture_roi=capture;b._send_game_map_toggle=open_game;j._start_worker=match
    b._send_game_map_zoom_out_step=lambda:events.append('wheel')
    def press_g():
        j.observe()
        while b.scheduled:b.scheduled.pop(0)()
    try:
        press_g()
        assert events==['open']+['wheel']*6+['capture','match']
        assert j.map_open
        # Short manual map-key press while the UI thread cannot poll.
        game['open']=False;b.down.add(2)
        assert j._close_signal.wait(1)
        b.down.remove(2);j.poll_hotkeys()
        assert not j.map_open
        j.confirm(map_id='12')
        events.clear();press_g()
        assert events==['open','capture','match']
        assert j._progress is None
    finally:j.close()

def test_qt_capture_waits_for_hidden_progress_receipt_and_ignores_cancelled_receipts(monkeypatch):
    from src import phosphorosis_runtime as live
    b=backend();j=JointController(b); j.select_difficulty('nightmare')
    monkeypatch.setattr(live,'focus_game',lambda cfg:7)
    monkeypatch.setattr(live,'game_has_focus',lambda hwnd:True)
    receipt=[]; matched=[]
    b._phosphorosis_display_receipt=receipt.append
    b._presentation_state_hook=lambda:None
    b._send_game_map_zoom_out_step=lambda:None
    small=np.zeros((40,60,3),np.uint8)
    def capture():
        assert not b.cheatsheet.state.visible
        return small,(0,0,60,40)
    j._capture_roi=capture
    j._start_worker=lambda *args:matched.append(args[0])
    try:
        j.observe();assert b.cheatsheet.state.title=='磷光症 · 地图搜索'
        while b.scheduled:b.scheduled.pop(0)()
        assert receipt and not matched and not b.cheatsheet.state.visible
        key=receipt.pop();j.new_round();j.hud_displayed(key)
        assert not matched
        j.observe()
        while b.scheduled:b.scheduled.pop(0)()
        j.hud_displayed(receipt.pop())
        assert matched==[j.session.generation]
    finally:j.close()


def test_qt_lock_button_and_manual_map_tiles_are_visible_and_clickable(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM','offscreen')
    from PySide6.QtWidgets import QApplication,QPushButton
    from src.presentation.qt.hud_window import HUDHost
    from types import SimpleNamespace
    app=QApplication.instance() or QApplication([])
    b=backend();j=JointController(b);j.select_difficulty('nightmare')
    host=HUDHost(SimpleNamespace(hud_action=b.cheatsheet.invoke))
    try:
        j.session.accept(j.session.generation,observation(other=False))
        j.hud_image=np.zeros((220,340,3),np.uint8)
        j.present_hud();host.set_state(b.cheatsheet.state);app.processEvents();host.place_controls()
        buttons=[w.findChild(QPushButton) for w,_,_ in host.controls]
        assert [btn.text() for btn in buttons]==['锁定地图  Enter','手动选图','下一层 · -2楼    F6']
        assert all(btn.isVisible() for btn in buttons)
        buttons[1].click();b.scheduled.pop()()
        host.set_state(b.cheatsheet.state);app.processEvents();host.place_controls()
        assert len(b.cheatsheet.state.choices)==20
        tile=next(w.findChild(QPushButton) for w,_,rect in host.controls if rect and w.findChild(QPushButton).accessibleName()=='选择 12')
        assert tile.isVisible();tile.click();b.scheduled.pop()()
        assert j.session.locked_map=='12'
        assert b.cheatsheet.state.actions[0][1].startswith('新的一局')
    finally:
        host.close();j.close()
