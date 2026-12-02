import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from types import SimpleNamespace
import numpy as np
import pytest
from src.gui import HOTKEY_DEFAULTS
from src.ui_adapter.hud_adapter import QtHUDAdapter
from src.hotkey_text import capture,render
from test_custom_route_library import project
from test_qt_dialogs import setup,run_dialog


def owner():
    b=SimpleNamespace(project_config=SimpleNamespace(app={},maps={},root_dir='.'),_hotkeys=dict(HOTKEY_DEFAULTS),
        winfo_screenwidth=lambda:1920,winfo_screenheight=lambda:1080,after_idle=lambda cb:cb())
    b.cheatsheet=QtHUDAdapter(b,b.project_config);return b


def test_shortcut_slots_swap_without_touching_maps_or_scores():
    values={'a':'1','b':'G'}
    s=capture('地图 01 · 1楼 · SCALE 1.490 · 按1识别；再次按 G 定位',values)
    assert render(s,{'a':'G','b':'鼠标侧键1'})=='地图 01 · 1楼 · SCALE 1.490 · 按G识别；再次按 鼠标侧键1 定位'


def test_live_confirmation_refresh_preserves_pixels_actions_and_restore():
    b=owner();h=b.cheatsheet;called=[];image=np.zeros((30,40,3),np.uint8)
    h.show_image_confirmation(image,'请按G定位，或按F8重新识别',title='地图 01',yes_text='是，结构正确（F4）',no_text='否',on_yes=lambda:called.append(True),on_no=lambda:None)
    saved=h._last_content;previous=h.state.revision;pixels=h.state.image
    b._hotkeys.update(confirm_structure='key:65:A',recognize='mouse:x1',locate_current_floor='key:76:L')
    h.refresh_bindings()
    assert h.state.image is pixels and h.state.actions[0][1]=='是，结构正确（A）'
    assert h.state.message=='请按L定位，或按鼠标侧键1重新识别'
    h.invoke(previous,'0');assert not called
    h.invoke(h.state.revision,'0');assert called==[True]
    h.restore_content(saved)
    assert h.state.actions[0][1]=='是，结构正确（A）' and '鼠标侧键1' in h.state.message


def test_floor_navigation_and_rebinding_leave_actual_pixels_and_context(monkeypatch):
    import src.sheet_floor_navigation as nav
    b=owner();b._active_floor_suffix='1st';h=b.cheatsheet
    current=np.zeros((30,40,3),np.uint8);current[10,10]=[0,255,255];other=np.full_like(current,20)
    monkeypatch.setattr(nav,'load_other_floor',lambda *a,**k:other)
    h.show_image_with_bottom_action(current,'地图01',button_text='按G重新定位',on_click=lambda:None)
    h.enable_floor_browsing('misfortune','difficulty','map_01','1st',1,1)
    h.cycle_floor();assert np.array_equal(h.state.image,other) and b._active_floor_suffix=='1st'
    assert '定位在 1楼' in h.state.floor_status
    b._hotkeys['cycle_sheet_floor']='mouse:x1';h.refresh_bindings()
    assert '鼠标侧键1' in h.state.floor_caption and np.array_equal(h.state.image,other)
    # Late marker receipt belongs to the same observation and must not jump back.
    h.show_image(current,'地图01');h.enable_floor_browsing('misfortune','difficulty','map_01','1st',1,1)
    assert np.array_equal(h.state.image,other)
    # A new successful location resets the browsing floor.
    h.show_image(current,'地图01');h.enable_floor_browsing('misfortune','difficulty','map_01','1st',1,2)
    assert np.array_equal(h.state.image,current)
    h.hide();h.cycle_floor();assert np.array_equal(h.state.image,current)
    b.project_config.app['lianghapi_cheatsheet_mode']='dual'
    h.show_image(current,'地图01');h.enable_floor_browsing('misfortune','difficulty','map_01','1st',1,2)
    assert not h.state.floor_caption


def test_editor_window_text_properties_undo_draft_and_assets(project):
    from PySide6.QtWidgets import QApplication,QWidget
    from src.presentation.qt.route_studio import RouteStudio
    from src.presentation.qt.route_editor_window import RouteEditorWindow
    from src.presentation.qt import theme
    from src.route_editor import RouteEditor,load_draft
    root,_,_=project;app=QApplication.instance() or QApplication([])
    host=QWidget();host.commands=SimpleNamespace(settings_request=lambda *a:None,settings_focus=lambda *a:None)
    studio=RouteStudio(root,host,lambda:None)
    e=RouteEditor(root,'phosphorosis-nightmare','09','-2');w=RouteEditorWindow(studio,e)
    w.show();app.processEvents()
    assert all(not b.icon().isNull() for b in w.tools.values())
    w.choose_tool('text');w.text_edit.setPlainText('先开机关\nExit');w.font_spin.setValue(24)
    assert w.canvas.command(lambda:w.canvas._add('text',[(80,90)],w.style_values()))
    w.choose_tool('select');w.text_edit.setPlainText('再去出口');w.apply_properties()
    assert e.operations[0]['text']=='再去出口' and w.dirty
    w.history(False);assert e.operations[0]['text']=='先开机关\nExit'
    w.history(True);assert e.operations[0]['text']=='再去出口'
    w.clean.setChecked(True);assert np.array_equal(w.canvas.array,e._template)
    w.clean.setChecked(False);assert np.array_equal(w.canvas.array,e.render())
    assert w.save_draft();restored=load_draft(root,w.draft_folder)
    assert np.array_equal(restored.render(),e.render())
    assert w.draft_folder in studio.editor_drafts()
    w._allow_close=True;w.close();studio.close();host.close();app.processEvents()


def test_supplement_merge_ui_keeps_duplicates_and_preserves_other_floors(setup,project,monkeypatch):
    from src.custom_routes import library
    from PySide6.QtWidgets import QCheckBox
    v,app,r,_=setup;_,_,build=project
    before=library(v.root);old=r['floors']['-2'];v.jobs+=build(f='-3');v.reviewed={'-2','-3'}
    v.target_route_id=r['id'];titles=[]
    def accept(d):
        titles.append(d.windowTitle())
        if '重复楼层' in d.windowTitle():
            checks=d.findChildren(QCheckBox)
            assert checks[0].isChecked() and not checks[1].isChecked()
        d.confirm_button.click()
    run_dialog(monkeypatch,accept);v.show_save();data=library(v.root)
    assert len(data['routes'])==1 and set(data['routes'][0]['floors'])=={'-2','-3'}
    assert data['routes'][0]['floors']['-2']==old and data['active']==before['active']
    assert len(titles)==2 and v.work is None


def test_merge_revision_changed_after_review_rejects_write(setup,monkeypatch):
    from src.custom_routes import library,manage
    v,app,r,_=setup;v.target_route_id=r['id'];before=library(v.root)['routes'][0]['floors']
    def attempt(d):
        if '重复楼层' in d.windowTitle():d.confirm_button.click()
        else:
            manage(v.root,r['id'],'rename',name='已在其他窗口改名')
            d.confirm_button.click();assert '补充未保存' in d.error.text();d.reject()
    run_dialog(monkeypatch,attempt);v.show_save()
    assert library(v.root)['routes'][0]['floors']==before and v.work is not None
    v.persist_draft()
    from src.presentation.qt.route_studio import RouteStudio
    reopened=RouteStudio(v.root,v.host,lambda:None)
    assert reopened.restore_draft(v.work/'draft.json') and reopened.target_route_id==r['id']
    assert reopened.merge_revision==v.merge_revision
    reopened.close();reopened.deleteLater()


def test_editor_mouse_coordinates_and_pending_text_save(project):
    from PySide6.QtWidgets import QApplication,QWidget
    from PySide6.QtTest import QTest
    from PySide6.QtCore import Qt,QPointF
    from src.presentation.qt.route_studio import RouteStudio
    from src.presentation.qt.route_editor_window import RouteEditorWindow
    from src.route_editor import RouteEditor,load_draft
    root,_,_=project;app=QApplication.instance() or QApplication([])
    host=QWidget();host.commands=SimpleNamespace(settings_request=lambda *a:None,settings_focus=lambda *a:None)
    studio=RouteStudio(root,host,lambda:None);e=RouteEditor(root,'phosphorosis-nightmare','09','-2');w=RouteEditorWindow(studio,e)
    w.show();app.processEvents();c=w.canvas;c.zoom=1.4;c.pan=QPointF(7,9)
    def point(x,y):
        scale,origin=c.transform_info();return (origin+QPointF(x*scale,y*scale)).toPoint()
    w.choose_tool('polyline')
    for xy in [(120,140),(170,140),(170,200)]:QTest.mouseClick(c,Qt.MouseButton.LeftButton,pos=point(*xy))
    QTest.keyClick(c,Qt.Key.Key_Return)
    assert np.allclose(e.operations[0]['points'],[(120,140),(170,140),(170,200)],atol=2)
    w.choose_tool('text');w.text_edit.setPlainText('出口');w.font_spin.setValue(20)
    QTest.mouseClick(c,Qt.MouseButton.LeftButton,pos=point(140,220))
    w.choose_tool('select');w.text_edit.setPlainText('更新后的出口')
    assert w.has_pending_properties() and w.save_draft()
    restored=load_draft(root,w.draft_folder)
    assert restored.operations[-1]['text']=='更新后的出口'
    assert np.allclose(restored.operations[-1]['points'],[(140,220)],atol=2)
    w._allow_close=True;w.close();studio.close();host.close()


@pytest.mark.parametrize('merge',[False,True])
def test_editor_save_dialog_commits_current_floor_only(setup,monkeypatch,merge):
    from PySide6.QtWidgets import QComboBox
    from src.presentation.qt.route_editor_window import RouteEditorWindow
    from src.route_editor import RouteEditor
    from src.custom_routes import library
    v,app,r,_=setup;before=library(v.root)
    e=RouteEditor(v.root,r['mode'],'09','-3');e.add('text',[(110,120)],text='后续楼层',font_size=22)
    w=RouteEditorWindow(v,e);w.show();app.processEvents()
    def save(d):
        if merge:
            combo=d.findChild(QComboBox);combo.setCurrentIndex(combo.findData(r['id']))
        d.confirm_button.click()
    run_dialog(monkeypatch,save);w.save_route_dialog();after=library(v.root)
    assert w._allow_close and after['active']==before['active']
    if merge:
        assert len(after['routes'])==1 and set(after['routes'][0]['floors'])=={'-2','-3'}
        assert after['routes'][0]['floors']['-2']==r['floors']['-2']
    else:
        assert len(after['routes'])==2 and set(after['routes'][-1]['floors'])=={'-3'}
