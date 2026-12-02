from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.gui import HOTKEY_DEFAULTS
from src.ui_adapter.settings_adapter import SettingsAdapter,cache_stats
from src.ui_adapter.hud_adapter import QtHUDAdapter


class Value:
    def __init__(self,value=''):self.value=value
    def set(self,value):self.value=value
    def get(self):return self.value


@pytest.fixture
def backend(tmp_path):
    from src.scale_store import scale_profile_app_config
    config={'hotkeys':dict(HOTKEY_DEFAULTS),'game_map_toggle_button':'right','unrelated_setting':{'protected':123}}
    path=tmp_path/'config.json';path.write_text(json.dumps(config),encoding='utf-8')
    b=SimpleNamespace(project_config=SimpleNamespace(root_dir=tmp_path,app_config_path=path,app=config,maps={}),
        _hotkeys=dict(HOTKEY_DEFAULTS),game_map_toggle_var=Value(),status_var=Value(),recognition_profile=SimpleNamespace(key='difficulty'),
        _semantic_cv_image_cache={'old':1},_semantic_cv_route_crop_cache={'old':1},_semantic_cv_affine_cache={'old':1},_semantic_cv_piecewise_route_cache={'old':1},
        _semantic_cv_scale_cache={'old':1},_semantic_cv_device_multiplier_cache={'old':1},_side_door_structure_confirmed=False,
        _refresh_hotkey_dependent_ui=lambda:None,_reset_route_overlay_for_route_version_change=lambda:None,
        _render_main_window_controls=lambda:None,_active_route_layout_id=lambda:None)
    b._scale_storage_app_config=lambda profile:scale_profile_app_config(b.project_config.app,profile)
    return b


@pytest.mark.parametrize('binding',['F2','F3','key:27:Escape','key:71:G','mouse:right'])
def test_hotkey_conflicts_reject_before_persistence(backend,binding):
    adapter=SettingsAdapter(backend);original=dict(backend.project_config.app)
    with pytest.raises(ValueError):adapter.save_hotkeys({**backend._hotkeys,'recognize':binding})
    assert backend.project_config.app==original
    assert json.loads(backend.project_config.app_config_path.read_text())==original


def test_save_failure_preserves_runtime_and_file(backend,monkeypatch):
    adapter=SettingsAdapter(backend);original=dict(backend._hotkeys)
    def fail(*args):raise OSError('disk full')
    monkeypatch.setattr('src.ui_adapter.settings_adapter.save_app_config',fail)
    with pytest.raises(OSError):adapter.save_hotkeys({**original,'recognize':'key:65:A'})
    assert backend._hotkeys==original
    assert backend.project_config.app['hotkeys']==original


def test_config_updates_preserve_other_fields_and_refresh_runtime(backend):
    adapter=SettingsAdapter(backend)
    adapter.save_hotkeys({**backend._hotkeys,'recognize':'key:65:A'})
    adapter.save_map_key('key:77:M')
    adapter.save_route({'nightmare_route_map_version':'lianghapi','route_map_version':'zhanshi'})
    persisted=json.loads(backend.project_config.app_config_path.read_text())
    assert persisted['unrelated_setting']=={'protected':123}
    assert backend._hotkeys['recognize']=='key:65:A'
    assert backend.game_map_toggle_var.get().endswith('M')
    assert not backend._semantic_cv_image_cache
    assert persisted['nightmare_route_map_version']=='lianghapi'


def test_scale_profile_isolation_identity_and_stale_delete(backend):
    adapter=SettingsAdapter(backend)
    identity=adapter.save_scale('nightmare',None,'nightmare_01_b1','1106×999',1.2)
    assert len(adapter.snapshot('nightmare')['records'])==1
    assert adapter.snapshot('difficulty')['records']==[]
    adapter.save_scale('nightmare',identity,'ignored','ignored',1.3)
    record=adapter.snapshot('nightmare')['records'][0]
    assert record['map_id']=='nightmare_01_b1' and record['scale']==1.3
    adapter.delete_scale('nightmare',identity)
    with pytest.raises(ValueError):adapter.delete_scale('nightmare',identity)


@pytest.mark.parametrize('value',[0,-1,float('nan'),float('inf')])
def test_scale_invalid_values_do_not_write(backend,value):
    with pytest.raises(ValueError):SettingsAdapter(backend).save_scale('nightmare',None,'nightmare_01_b1','1106x999',value)
    assert not (backend.project_config.root_dir/'config/nightmare_confirmed_semantic_cv_scales.json').exists()


def test_cache_count_matches_deletion_scope(tmp_path):
    root=tmp_path/'assets/debug';root.mkdir(parents=True)
    (root/'a.png').write_bytes(b'1234');(root/'.gitkeep').write_bytes(b'x')
    logs=root/'runtime_diagnostics';logs.mkdir();(logs/'keep.log').write_bytes(b'keep')
    assert cache_stats(tmp_path)=={'count':1,'bytes':4}


def hud_backend():
    pending=[]
    owner=SimpleNamespace(project_config=SimpleNamespace(app={'cheatsheet_width':532,'cheatsheet_height':336},maps={}),
        winfo_screenwidth=lambda:1920,winfo_screenheight=lambda:1080,after_idle=pending.append,
        _ambiguous_cheatsheet_click_regions=[('map_01',(0,0,20,20))])
    return owner,pending


def test_hud_stale_and_double_clicks_are_single_shot():
    owner,queue=hud_backend();hud=QtHUDAdapter(owner,owner.project_config);calls=[]
    hud.show_confirmation('align?',title='SCALE',yes_text='yes',no_text='no',on_yes=lambda:calls.append('yes'),on_no=lambda:calls.append('no'))
    old=hud.state.revision
    hud.show_message('new content')
    hud.invoke(old,'0');assert not queue
    hud.show_action_button('working',title='SCALE',button_text='stop',on_click=lambda:calls.append('stop'))
    rev=hud.state.revision;hud.invoke(rev,'0');hud.invoke(rev,'0')
    assert len(queue)==1
    queue.pop()();assert calls==['stop']


def test_hud_restore_retains_confirmation_callbacks_and_candidate_coordinates():
    owner,queue=hud_backend();hud=QtHUDAdapter(owner,owner.project_config);calls=[]
    image=np.zeros((100,200,3),np.uint8)
    hud.show_image_confirmation_with_choices(image,'check',image,[('map_01',(0,0,100,100))],title='confirm',yes_text='yes',no_text='no',on_yes=lambda:None,on_no=lambda:None,on_choice=calls.append)
    content=hud._last_content;hud.show_message('search');hud.restore_content(content)
    assert hud.state.choices==(('map_01',(0,0,100,100),'2'),)
    hud.invoke(hud.state.revision,'2');queue.pop()();assert calls==['map_01']
    hud.show_image(image,'preview');hud.set_click_handler(lambda point:calls.append(point));hud.show_interactive_image(image,'choice')
    assert hud.state.image_regions==(('map_01',(0,0,20,20)),)
    hud.click_image(hud.state.revision,10,12);assert calls[-1]==(10.,12.)


def test_hud_geometry_alpha_and_collapse_follow_backend_config():
    owner,_queue=hud_backend();hud=QtHUDAdapter(owner,owner.project_config)
    hud.set_position(20,30);hud.set_alpha(.6);hud.set_size(600,380);hud.show_message('test');hud.set_collapsed(True)
    assert (hud.state.x,hud.state.y,hud.state.alpha,hud.state.width,hud.state.height)==(20,30,.6,600,380)
    assert not hud.window.winfo_viewable()
    hud.expand_on_next_show();assert hud.window.winfo_viewable()


@pytest.fixture
def qapp():
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_keyboard_capture_preserves_windows_vk(qapp):
    from PySide6.QtCore import QEvent,Qt
    from PySide6.QtGui import QKeyEvent
    from src.presentation.qt.settings_window import key_binding
    event=QKeyEvent(QEvent.Type.KeyPress,Qt.Key.Key_G,Qt.KeyboardModifier.NoModifier)
    assert key_binding(event)=='key:71:G'
    event=QKeyEvent(QEvent.Type.KeyPress,Qt.Key.Key_Return,Qt.KeyboardModifier.NoModifier)
    assert key_binding(event)=='key:13:Return'


def test_settings_minimum_layout_assets_and_draft_scope(qapp,backend):
    from PySide6.QtWidgets import QMainWindow,QWidget
    from src.presentation.qt.settings_window import SettingsWindow,MANIFEST,asset
    sent=[]
    commands=SimpleNamespace(settings_request=lambda *args:sent.append(args),settings_focus=lambda _:None)
    parent=QMainWindow();window=SettingsWindow(parent,commands);window.resize(900,640);window.show()
    data=SettingsAdapter(backend).snapshot('difficulty')
    window.data=data;window.hotkey_draft=data['hotkeys'];window.map_draft='key:77:M';window.scale_profile='difficulty'
    for page in ('hotkeys','map_key','cache','route'):
        window.select_page(page,request=False);qapp.processEvents()
        assert window.content.width()>=600
        assert window.footer.isVisible()
        assert window.scroll.horizontalScrollBar().maximum()==0
        for widget in window.findChildren(QWidget):
            slot=widget.property('figmaSlot')
            if slot and widget.isVisible():
                assert any(slot in slots for slots in MANIFEST.values())
                assert widget.width()>0 and widget.height()>0
    request_id=window.request('snapshot')
    window.on_result(dict(request_id=request_id,action='snapshot',ok=True,data={'settings':data},message=''))
    assert window.map_draft=='key:77:M' # Visiting another setting must preserve the draft.
    window.close();parent.close()


def test_passive_hud_separates_input_surfaces_and_collapse(qapp):
    from PySide6.QtCore import Qt
    from src.presentation.qt.hud_window import HUDHost
    from src.ui_adapter.hud_adapter import HUDState
    commands=SimpleNamespace(hud_action=lambda *args:None,hud_collapse=lambda *args:None,hud_position=lambda *args:None)
    hud=HUDHost(commands)
    hud.set_state(HUDState(revision=1,visible=True,actions=(('0','stop'),),message='search',width=532,height=336))
    qapp.processEvents();hud.place_controls()
    assert hud.body.windowFlags() & Qt.WindowType.WindowTransparentForInput
    assert not hud.header.windowFlags() & Qt.WindowType.WindowTransparentForInput
    assert len(hud.controls)==1 and hud.controls[0][0].isVisible()
    hud.set_state(HUDState(revision=2,visible=True,collapsed=True))
    assert not hud.body.isVisible() and hud.header.isVisible()
    hud.close()


def test_candidate_image_buttons_are_transparent_full_area_and_select_correct_map(qapp):
    from PySide6.QtCore import Qt,QPoint
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QPushButton
    from src.presentation.qt.hud_window import HUDHost
    owner,queue=hud_backend();adapter=QtHUDAdapter(owner,owner.project_config);selected=[]
    image=np.full((120,180,3),80,np.uint8)
    sheet=np.full((220,400,3),90,np.uint8)
    regions=[('nightmare_17',(0,0,190,100)),('nightmare_18',(210,0,400,100)),('nightmare_21',(0,120,190,220))]
    adapter.show_image_confirmation_with_choices(image,'choose',sheet,regions,title='请选择地图',yes_text='yes',no_text='no',on_yes=lambda:None,on_no=lambda:None,on_choice=selected.append)
    commands=SimpleNamespace(hud_action=adapter.invoke,hud_collapse=lambda *args:None,hud_position=lambda *args:None)
    hud=HUDHost(commands)
    try:
        for index,(map_id,_rect) in enumerate(regions):
            if index:
                adapter.restore_content(adapter._last_content)
            hud.set_state(adapter.state);qapp.processEvents();hud.place_controls();qapp.processEvents()
            candidates=[item for item in hud.controls if item[2] is not None]
            for window,_image,_region in candidates:
                button=window.findChild(QPushButton)
                assert button.geometry()==window.rect(), 'choice hit area must fill the example'
                button.clearFocus()
                alpha=button.grab().toImage().pixelColor(button.width()//2,button.height()//2).alpha()
                assert 0 < alpha <= 2, 'Windows hit surface must be nearly invisible, not an opaque bar'
            window=candidates[index][0];button=window.findChild(QPushButton)
            # Click well above the old centered button strip.
            QTest.mouseClick(button,Qt.MouseButton.LeftButton,pos=QPoint(button.width()//2,max(3,button.height()//5)))
            assert len(queue)==1
            queue.pop()()
            assert selected[-1]==map_id
    finally:
        hud.close()


def test_image_region_click_keeps_bound_source_coordinates(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QPushButton
    from src.presentation.qt.hud_window import HUDHost
    from src.ui_adapter.hud_adapter import HUDState
    calls=[]
    commands=SimpleNamespace(hud_action=lambda *args:None,hud_image_click=lambda *args:calls.append(args),hud_collapse=lambda *args:None,hud_position=lambda *args:None)
    hud=HUDHost(commands)
    try:
        hud.set_state(HUDState(revision=7,visible=True,image=np.zeros((200,300,3),np.uint8),image_regions=(('nightmare_17',(40,60,160,180)),),width=532,height=336))
        qapp.processEvents();hud.place_controls();qapp.processEvents()
        button=hud.controls[0][0].findChild(QPushButton)
        QTest.mouseClick(button,Qt.MouseButton.LeftButton)
        assert calls==[(7,100.0,120.0)]
    finally:
        hud.close()


def test_real_cache_clear_only_removes_temporary_scope(backend):
    from src.gui import GameMapIdentifierGUI
    root=backend.project_config.root_dir/'assets'/'debug'
    (root/'runtime_diagnostics').mkdir(parents=True)
    (root/'nested').mkdir()
    (root/'nested'/'capture.png').write_bytes(b'qa')
    (root/'runtime_diagnostics'/'log.json').write_text('keep')
    (root/'.gitkeep').write_text('keep')
    backend._debug_cleanup_running=False;backend._presentation_mode='qt'
    GameMapIdentifierGUI.clear_recognition_cache(backend)
    assert not (root/'nested'/'capture.png').exists()
    assert (root/'runtime_diagnostics'/'log.json').read_text()=='keep'
    assert (root/'.gitkeep').read_text()=='keep'
    assert not backend._debug_cleanup_running
    assert '已清理 1' in backend.status_var.get()
