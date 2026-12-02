"""Template replay and explicit-lock lifecycle; no real-game accuracy claim."""
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.phosphorosis_joint import JointMatcher,JointSession,Candidate,Observation,SearchCancelled,render_candidate
from src.phosphorosis_runtime import JointController,HOTKEY_DEFAULTS
from src.phosphorosis_templates import load_catalog
from src.ui_adapter.hud_adapter import QtHUDAdapter
from src.ui_adapter.settings_adapter import SettingsAdapter
from src.utils import imread_unicode

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def matcher():return JointMatcher(ROOT,'nightmare')


@pytest.mark.parametrize('map_id,floor,scale,tx,ty',[
    ('03',-1,.35,85,-60),('09',-2,.22,-30,60),('14',-3,.29,-120,-80),
])
def test_partial_template_replay_recovers_map_floor_and_affine(matcher,map_id,floor,scale,tx,ty):
    source=imread_unicode(matcher.catalog.floor(map_id,floor).path)
    affine=np.float32([[scale,0,tx],[0,scale,ty]])
    roi=cv2.warpAffine(source,affine,(720,640))
    # A colored HUD icon and a hidden patch must not become map identity evidence.
    cv2.rectangle(roi,(15,20),(25,30),(0,255,255),-1)
    roi[:35,:150]=0
    result=matcher.match(roi,canvas_scale=scale*1.49);best=result.candidates[0]
    assert not result.reason
    assert best.template.map_id==map_id and best.template.game_floor==floor
    assert abs(best.scale-scale)<.008
    assert abs(best.tx-tx)<6 and abs(best.ty-ty)<6
    # All templates are searched; smaller maps may have no feasible pose at the
    # fixed scale (they previously appeared only after changing their scale).
    assert 0<len(result.candidates)<=len(matcher.catalog.map_ids)
    sheet,overlay=render_candidate(best,roi.shape)
    assert overlay.shape==roi.shape and sheet.shape==source.shape
    session=JointSession();session.accept(session.generation,result)
    assert session.locked_map is None  # Even a near-exact template never auto-locks.


def test_blank_and_cancelled_search_never_emit_alignment(matcher):
    result=matcher.match(np.zeros((400,600,3),np.uint8))
    assert not result.candidates and result.reason
    cancel=Event();cancel.set()
    with pytest.raises(SearchCancelled):
        matcher.match(imread_unicode(matcher.catalog.floor('01',-1).path),cancel=cancel)


def test_native_locked_floor_keeps_edge_rooms_and_transparent_ghost():
    engine=JointMatcher(ROOT,'difficulty')
    floor=engine.catalog.floor('16',-3)
    rgba=cv2.imdecode(np.frombuffer(floor.path.read_bytes(),np.uint8),cv2.IMREAD_UNCHANGED)
    source=rgba[:,:,:3].copy()
    source[rgba[:,:,3]==0]=(41,31,23)
    scale=1/1.2665
    tx,ty=(1200-scale*floor.width)/2,(940-scale*floor.height)/2
    matrix=np.float32([[scale,0,tx],[0,scale,ty]])
    roi=cv2.warpAffine(source,matrix,(1200,940),borderValue=(41,31,23))
    result=engine.match(roi,locked_map='16',floor_hint=-3,game_view=True)
    candidate,=result.candidates
    assert np.hypot(candidate.tx-tx,candidate.ty-ty)<2
    _,overlay=render_candidate(candidate,roi.shape)
    visible=overlay.max(axis=2)>10
    expected=cv2.warpAffine(rgba[:,:,3],matrix,(1200,940))>127
    assert np.sum(visible & expected)/np.sum(visible | expected)>.97


def observation(map_id='01',score=.9,hash='frame',other=True):
    catalog=load_catalog(ROOT,'difficulty')
    a=Candidate(catalog.floor(map_id,-1),score,.3,20.,30.,1000)
    b=Candidate(catalog.floor('02',-1),score-.001,.3,22.,30.,1000)
    return Observation((a,b) if other else (a,),hash,12.)


def test_similar_entrances_duplicate_frames_manual_lock_and_new_round():
    session=JointSession();result=observation()
    generation=session.generation
    for _ in range(30):assert session.accept(generation,result)
    assert session.observation_count==1 and session.locked_map is None
    assert len(session.observation.candidates)==2
    assert session.confirm() and session.locked_map=='01'
    assert not session.accept(generation,observation('03',hash='wrong locked map',other=False))
    assert session.accept(generation,observation('01',hash='new frame',other=False))
    session.reset()
    assert session.locked_map is None and session.best is None and session.observation_count==0
    assert not session.accept(generation,result)


def backend():
    from test_qt_ui_adapter import backend_state
    b=backend_state();b.project_config=SimpleNamespace(root_dir=ROOT,app={},maps={})
    b._qt_preview_game_mode='phosphorosis'
    b.scheduled=[];b.after=lambda delay,cb:b.scheduled.append(cb);b.after_idle=lambda cb:b.scheduled.append(cb)
    b.winfo_screenheight=lambda:1080;b.winfo_screenwidth=lambda:1920
    b.cheatsheet=QtHUDAdapter(b,b.project_config)
    b.overlay_images=[];b.route_overlay.hide=lambda:setattr(b.route_overlay,'_visible',False)
    b.route_overlay.show_image=lambda image,rect:b.overlay_images.append((image,rect))
    b.down=set();b._is_global_key_down=lambda key:key in b.down;b._is_game_map_toggle_down=lambda:2 in b.down
    b._send_game_map_toggle=lambda:None
    return b


def seed(controller,result=None):
    result=result or observation()
    controller.session.accept(controller.session.generation,result)
    controller.hud_image=np.zeros((180,240,3),np.uint8)
    controller.preview=controller.hud_image;controller.present_hud()


def test_hud_confirmation_replaced_by_new_round_and_stale_callback_rejected():
    b=backend();joint=JointController(b);b._phosphorosis=joint;joint.select_difficulty('difficulty');seed(joint)
    revision=b.cheatsheet.state.revision
    assert b.cheatsheet.state.actions[0][1].startswith('锁定地图')
    b.cheatsheet.invoke(revision,'0');b.scheduled.pop(0)()
    assert joint.session.locked_map=='01'
    assert b.cheatsheet.state.actions[0][1].startswith('新的一局')
    assert '锁定地图' not in str(b.cheatsheet.state.actions)
    b.cheatsheet.invoke(b.cheatsheet.state.revision,'0');b.scheduled.pop(0)()
    assert joint.session.best is None and joint.session.locked_map is None
    assert not b.cheatsheet.state.actions
    seed(joint);b.cheatsheet.invoke(b.cheatsheet.state.revision,'0')
    joint.new_round();seed(joint,observation('03',hash='next round'))
    b.scheduled.pop(0)()
    assert joint.session.locked_map is None


def test_old_worker_result_cannot_reopen_overlay_after_reset_and_best_overlay_is_used():
    b=backend();joint=JointController(b);joint.select_difficulty('difficulty')
    generation=joint.session.generation;joint.new_round();joint.map_open=True
    image=np.ones((100,100,3),np.uint8);joint.screen_roi=(20,30,100,100)
    joint._queue.put((generation,observation(),(image,image),None,None));joint.drain()
    assert not b.overlay_images and joint.session.best is None
    joint._queue.put((joint.session.generation,observation(),(image,image),None,None));joint.drain()
    assert b.overlay_images[-1][0] is image and joint.session.best.template.map_id=='01'
    assert joint.session.locked_map is None


def test_confirm_token_rejects_changed_candidate():
    b=backend();joint=JointController(b);joint.select_difficulty('difficulty');seed(joint)
    token=joint.confirm_token();seed(joint,observation('03',hash='changed'))
    joint.confirm(token);assert joint.session.locked_map is None
    joint.confirm(joint.confirm_token());assert joint.session.locked_map=='03'


def test_mode_hotkeys_obey_focus_edges_and_reset():
    b=backend();joint=JointController(b);events=[]
    joint.observe=lambda:events.append('observe');joint.confirm=lambda:events.append('confirm');joint.new_round=lambda:events.append('reset')
    b.down={71};joint.poll_hotkeys(False);joint.poll_hotkeys(True);assert not events
    b.down=set();joint.poll_hotkeys();b.down={71};joint.poll_hotkeys();joint.poll_hotkeys()
    b.down={13};joint.poll_hotkeys();b.down={90};joint.poll_hotkeys()
    assert events==['observe','confirm','reset']
    b._program_paused=True;b.down={13};joint.poll_hotkeys();assert events[-1]=='reset'


def test_joint_bindings_are_persisted_separately_and_reject_conflicts(tmp_path,monkeypatch):
    from src.ui_adapter import settings_adapter
    app={'hotkeys':{'recognize':'Z'},'game_map_toggle_button':'right','keep':'data'}
    path=tmp_path/'config.json';path.write_text('{}')
    b=SimpleNamespace(project_config=SimpleNamespace(app=app,app_config_path=path))
    adapter=SettingsAdapter(b)
    values={**HOTKEY_DEFAULTS,'new_round':'key:88:X'};adapter.save_phosphorosis_hotkeys(values)
    assert app['phosphorosis_hotkeys']==values and app['hotkeys']=={'recognize':'Z'}
    with pytest.raises(ValueError):adapter.save_phosphorosis_hotkeys({**values,'confirm_map':'key:71:G'})
    with pytest.raises(ValueError):adapter.save_phosphorosis_hotkeys({**values,'confirm_map':'mouse:right'})
    def fail(*a):raise OSError('disk full')
    monkeypatch.setattr(settings_adapter,'save_app_config',fail)
    with pytest.raises(OSError):adapter.save_phosphorosis_hotkeys(HOTKEY_DEFAULTS)
    assert app['phosphorosis_hotkeys']==values


def test_confirmed_map_search_keeps_four_floors_but_excludes_other_maps(matcher):
    source=imread_unicode(matcher.catalog.floor('09',-2).path)
    roi=cv2.resize(source,None,fx=.27,fy=.27)
    result=matcher.match(roi,locked_map='09',canvas_scale=.27*1.49)
    assert len(result.candidates)==1
    assert result.candidates[0].template.map_id=='09' and result.candidates[0].template.game_floor==-2


def test_missing_game_never_sends_toggle_or_starts_capture(monkeypatch):
    from src import capture
    monkeypatch.setattr(capture, '_find_game_client_window', lambda app: None)
    b=backend();sent=[];b._send_game_map_toggle=lambda:sent.append(True)
    joint=JointController(b);joint.observe()
    assert not sent and not b.scheduled and not joint.busy
    assert joint.phase=='error' and '未找到游戏窗口' in joint.message


@pytest.mark.parametrize('can_focus', [True,False])
def test_game_focus_must_be_verified_before_sending_input(monkeypatch,can_focus):
    import ctypes
    from src import capture
    from src.phosphorosis_runtime import focus_game
    config={};seen=[];foreground=[12]
    def find(app):
        seen.append(app)
        return capture.CaptureTarget(0,0,1920,1080,'game_client',hwnd=34)
    monkeypatch.setattr(capture, '_find_game_client_window', find)
    def current():return foreground[0]
    def activate(hwnd):
        if can_focus:foreground[0]=hwnd.value
    monkeypatch.setattr(ctypes.windll,'user32',SimpleNamespace(GetForegroundWindow=current,SetForegroundWindow=activate))
    if can_focus:assert focus_game(config)==34
    else:
        with pytest.raises(RuntimeError,match='请切回游戏窗口'):focus_game(config)
    assert config=={} and '摸金助手' in seen[0]['game_window_excluded_title_fragments']
