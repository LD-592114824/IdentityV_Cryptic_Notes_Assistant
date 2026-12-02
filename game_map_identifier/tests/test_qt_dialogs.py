"""Integration of approved dialogs with real route persistence and failure paths."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import json
import threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from PySide6.QtCore import Qt,QPoint,QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication,QWidget,QDialog,QLineEdit,QPushButton,QCheckBox,QSlider
from test_custom_route_library import project
from src.presentation.qt.route_studio import RouteStudio,ImageCanvas
from src.presentation.qt.dialogs import AppDialog,notice,backend_notice
from src.presentation.qt import route_studio as module,theme
from src.custom_routes import save_route,library,manage
from src.route_reconstruction import read_image

@pytest.fixture
def setup(project):
    root,source,build=project;app=QApplication.instance() or QApplication([])
    host=QWidget();host.resize(1120,800);focus=[];host.commands=SimpleNamespace(settings_request=lambda *a:None,settings_focus=focus.append)
    view=RouteStudio(root,host,lambda:None);view.setStyleSheet(theme.QSS);view.resize(900,760);host.show();view.show()
    jobs=build();record=save_route(root,'我的路线','phosphorosis-nightmare','09',source,jobs,{'-2'})
    view.original=read_image(source);view.source_path=source;view.source_name=source.name;view.jobs=jobs;view.reviewed={'-2'};view.work=root/'user_routes/drafts/test';view.work.mkdir(parents=True)
    view.candidate=dict(mode='phosphorosis-nightmare',map_id='09',floors=[dict(floor='-2',template_file=str(root/'templates/phosphorosis-nightmare/-2.png'))]);view.report={'status':'manual'};view.persist_draft();app.processEvents()
    yield view,app,record,focus
    if view.worker:view.worker.cancelled.set();view.worker.wait(5000);app.processEvents()
    for d in host.findChildren(QDialog):d.setProperty('busy',False);d.done(0)
    host.close();host.deleteLater();app.processEvents()

def run_dialog(monkeypatch,callback):
    def execute(dialog):
        dialog.show();QApplication.processEvents();callback(dialog);return dialog.result()
    monkeypatch.setattr(AppDialog,'exec',execute)

def test_delete_cancel_default_and_commit(setup,monkeypatch):
    v,app,r,focus=setup;before=library(v.root)
    def cancel(d):
        assert d.cancel_button.isDefault() and d.cancel_button.hasFocus()
        assert '小抄和虚像' in '\n'.join(x.text() for x in d.findChildren(__import__('PySide6.QtWidgets',fromlist=['QLabel']).QLabel))
        QTest.keyClick(d,Qt.Key.Key_Escape)
    run_dialog(monkeypatch,cancel);v.delete(r);assert library(v.root)==before
    run_dialog(monkeypatch,lambda d:d.confirm_button.click());v.delete(r)
    assert not library(v.root)['routes'];assert not any(library(v.root)['active'].get(r['mode'],{}).get('09',{}).values())
    assert True in focus

def test_delete_write_failure_keeps_selection_and_dialog(setup,monkeypatch):
    v,app,r,_=setup;before=library(v.root)
    import src.custom_routes as routes
    monkeypatch.setattr(routes,'atomic_json',lambda *a:(_ for _ in ()).throw(PermissionError('read-only test')))
    def fail(d):
        d.confirm_button.click();assert d.isVisible() and '删除未完成' in d.error.text();d.failure_toggle.click();d.failure_copy.click();assert 'read-only' in app.clipboard().text();d.reject()
    run_dialog(monkeypatch,fail);v.delete(r);assert library(v.root)==before

def test_rename_empty_duplicate_and_success(setup,monkeypatch):
    v,app,r,_=setup;other=save_route(v.root,'已存在',r['mode'],'09',v.source_path,v.jobs,{'-2'});active=library(v.root)['active']
    def edit(d):
        name=d.findChild(QLineEdit);name.clear();assert not d.confirm_button.isEnabled() and '请输入' in d.error.text()
        name.setText('已存在');d.confirm_button.click();assert d.isVisible() and '同名' in d.error.text()
        name.setText('入口快跑');d.confirm_button.click()
    run_dialog(monkeypatch,edit);v.rename(r);data=library(v.root);assert data['routes'][0]['name']=='入口快跑' and data['active']==active

def test_rename_io_failure_preserves_input(setup,monkeypatch):
    v,app,r,_=setup
    monkeypatch.setattr(module,'manage',lambda *a,**k:(_ for _ in ()).throw(OSError('disk test')))
    def edit(d):
        name=d.findChild(QLineEdit);name.setText('保留我的输入');d.confirm_button.click();assert name.text()=='保留我的输入' and d.isVisible();d.reject()
    run_dialog(monkeypatch,edit);v.rename(r);assert library(v.root)['routes'][0]['name']==r['name']

def test_restore_reopened_widget_and_corrupt_draft_transaction(setup):
    v,app,r,_=setup;mask=np.zeros(v.original.shape[:2],np.uint8);mask[40:50,30:40]=255
    v.corrections={'-2':dict(threshold=19,margin=180,include=mask)};v.persist_draft();path=v.work/'draft.json'
    reopened=RouteStudio(v.root,v.host,lambda:None);assert reopened.restore_draft(path)
    assert reopened.reviewed=={'-2'} and np.array_equal(reopened.corrections['-2']['include'],mask)
    previous=reopened.original.copy();bad=v.work/'broken.json';bad.write_text('{',encoding='utf-8')
    assert not reopened.restore_draft(bad);assert np.array_equal(reopened.original,previous) and reopened.source_path==v.source_path
    reopened._last_dialog.reject();reopened.close();reopened.deleteLater()

def test_draft_picker_displays_and_restores(setup,monkeypatch):
    v,app,r,_=setup
    def restore(d):
        assert d.windowTitle()=='从上次停下的地方继续'
        assert any(b.property('role')=='draft' and b.isChecked() for b in d.findChildren(QPushButton))
        d.confirm_button.click()
    run_dialog(monkeypatch,restore);v.resume_draft();assert v.jobs and v.reviewed=={'-2'}

def test_export_cancel_failure_and_atomic_success(setup,monkeypatch,tmp_path):
    v,app,r,_=setup;monkeypatch.setattr(module.QFileDialog,'getSaveFileName',lambda *a:('',''));assert v.export(r) is False
    target=tmp_path/'routes.zip';target.write_bytes(b'keep-existing')
    original=module.os.replace
    monkeypatch.setattr(module.os,'replace',lambda *a:(_ for _ in ()).throw(PermissionError('export denied')))
    assert not v.export_to(r,target) and target.read_bytes()==b'keep-existing';assert not list(tmp_path.glob('*.tmp'));v._last_dialog.reject()
    monkeypatch.setattr(module.os,'replace',original);assert v.export_to(r,target)
    import zipfile
    with zipfile.ZipFile(target) as z:assert 'route.json' in z.namelist() and len(z.namelist())>1

def test_save_failure_retains_inputs_and_channel_selection(setup,monkeypatch):
    v,app,r,_=setup;before=library(v.root)
    monkeypatch.setattr(module,'save_route',lambda *a,**kw:(_ for _ in ()).throw(PermissionError('save denied')))
    def attempt(d):
        name=d.findChild(QLineEdit);name.setText('我的新版本');checks=d.findChildren(QCheckBox);checks[0].setChecked(False);d.confirm_button.click()
        assert d.isVisible() and name.text()=='我的新版本' and not checks[0].isChecked() and '尚未保存' in d.error.text();d.reject()
    run_dialog(monkeypatch,attempt);v._show_save_new();assert library(v.root)==before

def test_save_committed_once_even_when_draft_finalization_fails(setup,monkeypatch):
    v,app,r,_=setup
    monkeypatch.setattr(v,'remember_mode',lambda:(_ for _ in ()).throw(PermissionError('metadata denied')))
    run_dialog(monkeypatch,lambda d:(d.findChild(QLineEdit).setText('只保存一次'),d.confirm_button.click()))
    v._show_save_new();assert len(library(v.root)['routes'])==2 and v.work is None
    assert '已保存' in v._last_dialog.windowTitle();v._last_dialog.reject()

def test_notice_expand_copy_and_busy_escape(setup):
    v,app,_,focus=setup;d=notice(v,'无法导入','请选择可读图片','technical test');app.processEvents()
    assert not d.detail.isVisible();d.detail_toggle.click();d.copy_button.click();assert app.clipboard().text()=='technical test'
    d.reject();app.processEvents();busy=AppDialog(v,'正在停止','pending');busy.set_busy();busy.show();app.processEvents();QTest.keyClick(busy,Qt.Key.Key_Escape);assert busy.isVisible();busy.set_busy(False);busy.reject()

@pytest.mark.parametrize('title,message,expected', [('切换难度失败','resource missing','模式'),('没有截图','请先截图','截图'),('CV定位失败','楼层识别失败','楼层'),('保存失败','disk full','保存')])
def test_backend_friendly_failure_categories(setup,title,message,expected):
    v,app,_,_=setup;d=backend_notice(v,dict(level='error',title=title,message=message));assert expected in d.windowTitle();d.reject()

def test_manual_pair_original_and_cancel_do_not_modify_candidate(setup):
    v,app,_,_=setup;before=json.dumps(v.candidate);v.manual_pair();app.processEvents()
    canvases=[c for c in v.findChildren(ImageCanvas) if c.isVisibleTo(v)]
    assert any(np.array_equal(c.array,v.original) for c in canvases) and len(canvases)==5
    next(b for b in v.findChildren(QPushButton) if b.isVisibleTo(v) and b.text()=='取消，返回配对').click();assert json.dumps(v.candidate)==before

def test_alignment_pan_does_not_add_point_and_undo(setup):
    v,app,_,_=setup;v.manual_align();app.processEvents();canvases=[c for c in v.findChildren(ImageCanvas) if c.isVisibleTo(v)];a,b=canvases
    QTest.keyPress(a,Qt.Key.Key_Space);QTest.mouseClick(a,Qt.MouseButton.LeftButton,pos=a.rect().center());QTest.keyRelease(a,Qt.Key.Key_Space);assert not a.points
    QTest.mouseClick(a,Qt.MouseButton.LeftButton,pos=a.rect().center());QTest.mouseClick(b,Qt.MouseButton.LeftButton,pos=b.rect().center());assert len(a.points)==len(b.points)==1
    next(x for x in v.findChildren(QPushButton) if x.isVisibleTo(v) and x.text()=='撤销上一组').click();assert not a.points and not b.points

def test_adjust_cancel_preserves_masks_and_mapping(setup,monkeypatch):
    v,app,_,_=setup;assert not v.corrections;v.adjust();app.processEvents();slider=next(s for s in v.findChildren(QSlider) if s.isVisibleTo(v));slider.setValue(80)
    next(b for b in v.findChildren(QPushButton) if b.isVisibleTo(v) and b.text()=='取消调整').click();assert not v.corrections
    v.adjust();app.processEvents();calls=[];monkeypatch.setattr(v,'start_rebuild',calls.append);slider=next(s for s in v.findChildren(QSlider) if s.isVisibleTo(v));slider.setValue(80)
    next(b for b in v.findChildren(QPushButton) if b.isVisibleTo(v) and b.text()=='重新生成预览').click();assert v.corrections['-2']['threshold']==6 and calls==['-2']

def test_worker_cancel_retains_completed_jobs_and_continues_close_intent(setup,monkeypatch):
    v,app,_,_=setup;v.task_kind='rebuild';done=threading.Event();continued=[];job=v.jobs[0].copy()
    def run(t):
        # A completed result persisted before cooperative cancellation.
        from src.distribution import atomic_json
        atomic_json(v.work/'last_jobs.json',[job]);done.set()
        while not t.cancelled.wait(.01):pass
        t.check()
    v.task('正在重建路线',run,lambda _:pytest.fail('cancelled result published'))
    assert done.wait(2)
    run_dialog(monkeypatch,lambda d:d.confirm_button.click());assert v.request_stop(lambda:continued.append(True))
    for _ in range(100):
        app.processEvents();QTest.qWait(10)
        if v.worker is None:break
    app.processEvents();assert v.worker is None and continued==[True] and v.jobs[0]['output']==job['output']
    assert json.loads((v.work/'draft.json').read_text(encoding='utf-8'))['jobs']


def test_draft_cards_have_room_for_thumbnail_and_text(setup,monkeypatch):
    v,app,_,_=setup
    def check(d):
        card=next(b for b in d.findChildren(QPushButton) if b.property('role')=='draft')
        assert card.height()>=104
        for label in card.findChildren(__import__('PySide6.QtWidgets',fromlist=['QLabel']).QLabel):
            pos=label.mapTo(card,QPoint(0,0));assert pos.y()+label.height()<=card.height()
        d.reject()
    run_dialog(monkeypatch,check);v.resume_draft()

def test_qt_backend_notice_does_not_call_legacy_messagebox(monkeypatch):
    from src.gui import GameMapIdentifierGUI
    import src.gui as gui
    captured=[];backend=SimpleNamespace(_qt_message_hook=captured.append)
    monkeypatch.setattr(gui.messagebox,'showerror',lambda *a,**k:pytest.fail('legacy white dialog'))
    GameMapIdentifierGUI._notify_user(backend,'error','CV定位失败','楼层未确定')
    assert captured==[dict(level='error',title='CV定位失败',message='楼层未确定')]

def test_bridge_drains_background_notice_on_main_tick(monkeypatch):
    from src.ui_adapter import bridge
    from src.ui_adapter.app_state import snapshot
    from test_qt_ui_adapter import backend_state
    state=snapshot(backend_state());scheduled=[];sent=[]
    backend=SimpleNamespace(after=lambda delay,fn:scheduled.append(fn),winfo_exists=lambda:True,cheatsheet=SimpleNamespace(state=None))
    connection=SimpleNamespace(poll=lambda:False,send=sent.append)
    monkeypatch.setattr(bridge,'SettingsAdapter',lambda _:None);monkeypatch.setattr(bridge,'UICommands',lambda *a:None);monkeypatch.setattr(bridge,'snapshot',lambda _:state)
    bridge.run_backend_bridge(backend,connection)
    thread=threading.Thread(target=lambda:backend._qt_message_hook(dict(level='error',title='失败',message='test')));thread.start();thread.join()
    assert not sent
    scheduled.pop(0)();assert sent[0]==('notice',dict(level='error',title='失败',message='test'))

def test_adjust_route_only_keeps_coordinates(setup):
    v,app,_,_=setup;v.adjust();app.processEvents();canvas=next(c for c in v.findChildren(ImageCanvas) if c.isVisibleTo(v));shape=canvas.array.shape[:2];canvas.zoom=2.0
    next(b for b in v.findChildren(QPushButton) if b.isVisibleTo(v) and b.text()=='仅看路线').click()
    assert canvas.array.shape[:2]==shape and canvas.array.shape[2]==4 and canvas.zoom==2.0
