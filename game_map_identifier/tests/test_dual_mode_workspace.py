"""Approved UI integration: mode isolation, native settings and state feedback."""
import os
from dataclasses import replace
from types import SimpleNamespace
import pytest

from test_qt_ui_adapter import backend_state
from src.ui_adapter.app_state import snapshot
from src.ui_adapter.ui_commands import UICommands
from src.ui_adapter.settings_adapter import ROUTE_OPTIONS


class MemoryRemote:
    def __init__(self):self.incoming=[];self.sent=[]
    def poll(self):return bool(self.incoming)
    def recv(self):return self.incoming.pop(0)
    def send(self,value):self.sent.append(value)


@pytest.fixture
def view():
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    from PySide6.QtWidgets import QApplication
    from src.presentation.qt.main_window import MainWindow
    app=QApplication.instance() or QApplication([])
    remote=MemoryRemote();window=MainWindow(remote=remote)
    state=snapshot(backend_state());remote.incoming.append(('state',state));window.show();window.refresh_state();app.processEvents()
    yield window,remote,state,app
    window.close();app.processEvents()


def settings_data():
    from src.gui import HOTKEY_DEFAULTS
    return dict(profile='difficulty',hotkeys=dict(HOTKEY_DEFAULTS),defaults=dict(HOTKEY_DEFAULTS),
                map_binding='right',map_name='鼠标右键',route={k:v[0] for k,v in ROUTE_OPTIONS.items()},records=[])


def deliver_settings(window,data):
    s=window.settings_window
    number=max(s.pending)
    s.on_result(dict(request_id=number,action='snapshot',ok=True,data={'settings':data},message=''))


def test_preview_ack_never_changes_runtime_profile_or_reuses_legacy_actions(view):
    w,remote,state,app=view
    w.mode_selector.buttons['phosphorosis'].click()
    assert remote.sent[-1]==('preview_mode',('phosphorosis',))
    assert w.selected_game_mode=='misfortune' # Backend acknowledgment is authoritative.
    remote.incoming.append(('state',replace(state,preview_game_mode='phosphorosis')));w.refresh_state()
    assert w.mode_pages.currentIndex()==1 and not w.joint_button.isEnabled()
    assert not w.recognize_button.isVisible() and not w.locate_button.isVisible()
    before=list(remote.sent);w.profile_buttons['nightmare'].click()
    assert w.reserved_difficulty=='difficulty'
    assert remote.sent[-1]==('set_mode_selection',('phosphorosis','nightmare'))
    assert w._last_state.recognition_profile==state.recognition_profile
    assert 'CNN' not in w.status_message.text()
    w.mode_selector.buttons['misfortune'].click();assert remote.sent[-1]==('preview_mode',('misfortune',))


def test_busy_runtime_disables_mode_switch_and_rejects_preview_backend():
    b=backend_state();b._recognition_running=True;errors=[]
    UICommands(b,errors.append).preview_mode('phosphorosis')
    assert errors and getattr(b,'_qt_preview_game_mode','misfortune')=='misfortune'


def test_joint_mode_routes_hotkeys_separately_and_blocks_legacy_commands():
    from src.gui import GameMapIdentifierGUI
    from pathlib import Path
    b=backend_state();calls=[];errors=[]
    b.project_config=SimpleNamespace(root_dir=Path(__file__).resolve().parents[1],app={})
    b.route_overlay.hide=lambda:calls.append('route_hide');b.cheatsheet.hide=lambda:calls.append('hud_hide')
    b.request_recognition_start=lambda *_:calls.append('cnn')
    commands=UICommands(b,errors.append);commands.preview_mode('phosphorosis')
    assert calls[-2:]==['route_hide','hud_hide']
    assert GameMapIdentifierGUI._global_hotkey_events_enabled(b)
    commands.recognize();assert 'cnn' not in calls and errors
    assert snapshot(b).preview_game_mode=='phosphorosis'
    commands.preview_mode('misfortune');assert GameMapIdentifierGUI._global_hotkey_events_enabled(b)


def test_settings_route_scoping_and_unavailable_mode_no_write(view):
    w,remote,state,app=view;w.navigate('route');deliver_settings(w,settings_data());s=w.settings_window
    s.set_route_difficulty('nightmare');s.route_choices['zhanshi'].click()
    command,(number,action,payload)=remote.sent[-1]
    assert command=='settings_request' and action=='route'
    assert payload['game_mode']=='misfortune' and payload['profile']=='nightmare'
    assert payload['changes']=={'nightmare_route_map_version':'zhanshi'}
    s.set_settings_mode('phosphorosis');before=len(remote.sent)
    assert number in s.pending
    saved=settings_data();saved['route']['nightmare_route_map_version']='zhanshi'
    s.on_result(dict(request_id=number,action='route',ok=True,data={'settings':saved},message='已保存'))
    assert s.data['route']['nightmare_route_map_version']=='zhanshi'
    assert s.request('route',{'changes':{'route_map_version':'zhanshi'}}) is None
    assert len(remote.sent)==before
    w.open_settings('scale');assert s.page=='hotkeys' and 'scale' not in w.nav_buttons


def test_display_controls_use_real_values_and_save_command(view):
    w,remote,state,app=view;w.navigate('display');s=w.settings_window
    assert [row.slider.value() for row in s.display_rows]==[round(state.cheatsheet_alpha*100),round(state.cheatsheet_size*100),round(state.route_overlay_alpha*100)]
    s.display_rows[0].slider.setValue(72);assert remote.sent[-1]==('set_cheatsheet_alpha',(0.72,))
    s.update_app_state(replace(state,status_message='显示设置已保存：测试'))
    assert s.display_status.text()=='显示设置已保存'
    w.resize(900,640);app.processEvents()
    assert s.scroll.horizontalScrollBar().maximum()==0
    w.navigate('workbench');app.processEvents();assert w.workbench.isVisible()
    assert remote.sent[-1]==('settings_focus',(False,))


def test_binding_capture_validates_then_updates_draft_and_saves_scoped(view):
    w,remote,state,app=view;w.navigate('hotkeys');deliver_settings(w,settings_data());s=w.settings_window
    s.begin_capture('recognize');s.assign_binding('key:65:A')
    _,(number,action,payload)=remote.sent[-1];assert action=='validate'
    original=s.hotkey_draft['recognize']
    s.on_result(dict(request_id=number,action=action,ok=False,data={},message='按键冲突'))
    assert s.hotkey_draft['recognize']==original
    s.assign_binding('key:65:A');_,(number,action,payload)=remote.sent[-1]
    s.on_result(dict(request_id=number,action=action,ok=True,data={'action':'recognize','binding':'key:65:A'},message=''))
    assert s.hotkey_draft['recognize']=='key:65:A' and s.capture is None
    s.save_button.click();_,(_,action,payload)=remote.sent[-1]
    assert action=='hotkeys' and payload['game_mode']=='misfortune'
    assert payload['hotkeys']['recognize']=='key:65:A'


def test_settings_mode_switch_discards_stale_validation(view):
    w,remote,state,app=view;w.navigate('hotkeys');deliver_settings(w,settings_data());s=w.settings_window
    s.begin_capture('recognize');s.assign_binding('key:65:A');_,(number,action,payload)=remote.sent[-1]
    old=dict(s.hotkey_draft);s.set_settings_mode('phosphorosis')
    s.on_result(dict(request_id=number,action=action,ok=True,data={'action':'recognize','binding':'key:65:A'},message=''))
    assert 'recognize' not in s.hotkey_draft
    assert s.hotkey_draft['observe']=='key:71:G'


def test_cache_reports_idle_scanning_and_completed_states(view):
    w,remote,state,app=view;w.navigate('cache');deliver_settings(w,settings_data());s=w.settings_window
    assert s.cache_count.text()=='未统计' and not s.clear_button.isEnabled()
    s.refresh_cache();_,(number,action,payload)=remote.sent[-1]
    assert action=='cache_stats' and s.cache_count.text()=='统计中…'
    s.on_result(dict(request_id=number,action=action,ok=True,data={'cache':{'count':2,'bytes':1024}},message=''))
    assert s.cache_count.text()=='2' and s.clear_button.isEnabled()


def test_phosphorosis_resources_show_actual_difficulty_counts_without_enabling_recognition(view):
    from pathlib import Path
    from src.phosphorosis_templates import resource_summary
    w,remote,state,app=view;w.navigate('route')
    data=settings_data();data['phosphorosis_templates']=resource_summary(Path(__file__).resolve().parents[1])
    deliver_settings(w,data);s=w.settings_window;s.set_settings_mode('phosphorosis')
    s.set_route_difficulty('difficulty')
    assert '14 套' in s.template_summary.text() and '56 张' in s.template_summary.text()
    assert '06' in s.template_missing.text()
    s.set_route_difficulty('nightmare')
    assert '15 套' in s.template_summary.text() and '60 张' in s.template_summary.text()
    assert '-1楼 → -2楼 → -3楼 → -4楼' in s.template_floors.text()
    assert not w.joint_button.isEnabled()


def test_joint_workbench_ack_confirm_token_and_new_round_actions(view):
    w,remote,state,app=view
    joint=dict(difficulty='nightmare',phase='provisional',busy=False,message='候选03，尚未确定',
        locked_map=None,can_confirm=True,confirm_token='epoch:frame:03',map_count=15,
        candidates=(('03',-1,.91),('02',-1,.90)),hotkeys={'observe':'G','confirm_map':'Enter','new_round':'Z'})
    current=replace(state,preview_game_mode='phosphorosis',joint_state=joint)
    remote.incoming.append(('state',current));w.refresh_state()
    assert w.joint_button.isEnabled() and w.joint_confirm_button.isVisible() and not w.joint_round_button.isVisible()
    w.joint_confirm_button.click();assert remote.sent[-1]==('confirm_joint_map',('epoch:frame:03',))
    remote.incoming.append(('state',replace(current,joint_state={**joint,'locked_map':'03','can_confirm':False})));w.refresh_state()
    assert not w.joint_confirm_button.isVisible() and w.joint_round_button.isVisible()
    w.joint_round_button.click();assert remote.sent[-1]==('new_joint_round',())


def test_joint_hotkey_editor_saves_mode_scoped_values(view):
    from src.phosphorosis_runtime import HOTKEY_DEFAULTS
    w,remote,state,app=view;w.navigate('hotkeys');data=settings_data()
    data['phosphorosis_hotkeys']=dict(HOTKEY_DEFAULTS);deliver_settings(w,data);s=w.settings_window
    s.set_settings_mode('phosphorosis')
    assert set(s.binding_buttons)=={'observe','confirm_map','new_round','cycle_sheet_floor'}
    s.begin_capture('confirm_map');s.assign_binding('key:67:C')
    _,(number,action,payload)=remote.sent[-1]
    assert payload['game_mode']=='phosphorosis'
    s.on_result(dict(request_id=number,action=action,ok=True,data={'action':'confirm_map','binding':'key:67:C'},message=''))
    s.save_button.click();_,(number,action,payload)=remote.sent[-1]
    assert payload['game_mode']=='phosphorosis' and payload['hotkeys']['confirm_map']=='key:67:C'
    assert data['hotkeys']==settings_data()['hotkeys']


def test_installed_phosphorosis_authors_use_mode_scoped_switches(view):
    from test_phosphorosis_joint import backend
    from src.ui_adapter.settings_adapter import SettingsAdapter
    w,remote,state,app=view
    adapter=SettingsAdapter(backend())
    data=settings_data()
    data['phosphorosis_routes']={d:adapter.phosphorosis_route(d) for d in ('difficulty','nightmare')}
    data['phosphorosis_templates']=adapter.phosphorosis_resources()
    w.navigate('route');deliver_settings(w,data)
    s=w.settings_window;s.set_settings_mode('phosphorosis');app.processEvents()
    assert set(s.phos_source_buttons)=={'clean_template','lianghapi','zhanshi'}
    assert all(button.isEnabled() for button in s.phos_source_buttons.values())
    s.phos_source_buttons['zhanshi'].click()
    _,(number,action,payload)=remote.sent[-1]
    assert action=='route' and payload=={'changes':{'source':'zhanshi'},
        'game_mode':'phosphorosis','profile':'difficulty'}
    data['phosphorosis_routes']['difficulty']['source']='zhanshi'
    s.on_result(dict(request_id=number,action=action,ok=True,data={'settings':data},message=''))
    assert s.phos_source_buttons['zhanshi'].text()=='已选用'
    assert not s.phos_layout_buttons['single'].isEnabled()
    assert '09、14' in s.template_missing.text()
    s.set_route_difficulty('nightmare')
    assert '路线待补' not in s.template_missing.text()
    assert s.phos_layout_buttons['single'].isEnabled()
