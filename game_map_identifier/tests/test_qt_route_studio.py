import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication,QWidget
from src.presentation.qt.route_studio import RouteStudio,ImageCanvas,Task
from src.presentation.qt import theme
from src.route_reconstruction import write_image


def send_drop(canvas,paths,app):
    from PySide6.QtCore import QMimeData,QUrl,QPoint,QPointF,Qt
    from PySide6.QtGui import QDragEnterEvent,QDropEvent
    mime=QMimeData();mime.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
    enter=QDragEnterEvent(QPoint(30,30),Qt.DropAction.CopyAction,mime,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
    app.sendEvent(canvas,enter)
    if not enter.isAccepted():return False
    drop=QDropEvent(QPointF(30,30),Qt.DropAction.CopyAction,mime,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
    app.sendEvent(canvas,drop);return drop.isAccepted()


def test_actual_drop_imports_full_source_and_enables_pairing(studio,tmp_path):
    view,app=studio;source=view.source_path;expected=view.original.copy();view.original=None;view.source_path=None
    view.show_import();view.show();app.processEvents()
    assert view.import_canvas.empty.isVisibleTo(view) and not view.pair_button.isEnabled()
    assert send_drop(view.import_canvas,[source],app)
    app.processEvents()
    assert np.array_equal(view.import_canvas.array,expected) and view.pair_button.isEnabled()
    assert view.source_path.read_bytes()==source.read_bytes()
    assert not view.import_canvas.empty.isVisibleTo(view)
    assert len(view.draft_paths())==1


def test_invalid_and_cancelled_replacement_preserve_original(studio,tmp_path,monkeypatch):
    from src.presentation.qt.dialogs import AppDialog
    from PySide6.QtWidgets import QDialog
    view,app=studio;old=view.original.copy();path=view.source_path;view.show_import()
    assert not send_drop(view.import_canvas,[path,path],app)
    assert '每次导入一张' in view.notice.text()
    bad=tmp_path/'bad.png';bad.write_bytes(b'not an image')
    assert not view.import_file(bad)
    assert np.array_equal(view.original,old) and view.source_path==path
    monkeypatch.setattr(AppDialog,'exec',lambda *a:QDialog.DialogCode.Rejected)
    assert not view.import_file(path)
    assert np.array_equal(view.original,old) and view.source_path==path
    assert not view.draft_paths()


def test_drag_hover_exit_restores_preview(studio):
    from PySide6.QtCore import QMimeData,QUrl,QPoint,Qt
    from PySide6.QtGui import QDragEnterEvent,QDragLeaveEvent
    view,app=studio;view.show_import();view.show();app.processEvents();canvas=view.import_canvas
    mime=QMimeData();mime.setUrls([QUrl.fromLocalFile(str(view.source_path))])
    event=QDragEnterEvent(QPoint(10,10),Qt.DropAction.CopyAction,mime,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
    app.sendEvent(canvas,event);assert canvas.hovering and canvas.empty.isVisibleTo(view)
    app.sendEvent(canvas,QDragLeaveEvent());assert not canvas.hovering and not canvas.empty.isVisibleTo(view)
    assert np.array_equal(canvas.array,view.original)


def test_replace_keeps_old_draft_and_resets_only_current_import(studio,tmp_path,monkeypatch):
    from src.presentation.qt.dialogs import AppDialog
    from PySide6.QtWidgets import QDialog
    view,app=studio;view.original=None;first=tmp_path/'first.png';second=tmp_path/'second.png'
    write_image(first,np.full((120,160,3),40,np.uint8));write_image(second,np.full((140,180,3),90,np.uint8))
    assert view.import_file(first);previous=view.work;view.skipped={'-4'};view.jobs=[{'floor':'-2'}]
    monkeypatch.setattr(AppDialog,'exec',lambda *a:QDialog.DialogCode.Accepted)
    view.import_mode='misfortune-nightmare';assert view.import_file(second)
    assert previous!=view.work and (previous/'draft.json').exists()
    assert view.skipped==set() and view.jobs==[] and view.mode_filter.currentData()=='misfortune-nightmare'
    assert view.original.shape==(140,180,3) and len(view.draft_paths())==2


def test_drag_rejects_remote_and_unsupported_files(studio,tmp_path):
    from PySide6.QtCore import QMimeData,QUrl
    from src.presentation.qt.route_studio import ImportCanvas
    mime=QMimeData();mime.setUrls([QUrl('https://example.org/map.png')])
    with pytest.raises(ValueError,match='本机'):ImportCanvas.dropped_path(mime)
    file=tmp_path/'notes.txt';file.write_text('hello');mime.setUrls([QUrl.fromLocalFile(str(file))])
    with pytest.raises(ValueError,match='PNG'):ImportCanvas.dropped_path(mime)


def test_library_mode_restored_for_new_widget_instance(studio,tmp_path):
    view,app=studio;view.change_mode('misfortune-nightmare')
    reopened=RouteStudio(tmp_path,view.host,lambda:None)
    assert reopened.mode=='misfortune-nightmare'
    reopened.close();reopened.deleteLater();app.processEvents()


def test_library_scroll_background_is_dark_and_completed_drafts_hidden(studio,tmp_path):
    from PySide6.QtWidgets import QScrollArea,QPushButton
    from PySide6.QtGui import QColor
    view,app=studio;draft=tmp_path/'user_routes/drafts/done';draft.mkdir(parents=True)
    (draft/'draft.json').write_text('{"completed":true}',encoding='utf-8')
    view.show_library();view.show();app.processEvents()
    area=next(a for a in view.findChildren(QScrollArea,'routeLibraryScroll') if a.isVisibleTo(view))
    assert area.widget().objectName()=='scrollContent'
    assert area.viewport().grab().toImage().pixelColor(2,2)==QColor(theme.CANVAS)
    assert area.findChild(QWidget,'routeLibraryEmpty').isVisibleTo(view)
    assert not view.draft_paths()
    assert '继续导入' not in [b.text() for b in view.findChildren(QPushButton) if b.isVisibleTo(view)]


@pytest.fixture
def studio(tmp_path):
    app=QApplication.instance() or QApplication([])
    host=QWidget();host.commands=SimpleNamespace(settings_request=lambda *a:None,settings_focus=lambda *a:None)
    view=RouteStudio(tmp_path,host,lambda:None);view.setStyleSheet(theme.QSS);view.resize(880,680)
    original=np.zeros((400,500,3),np.uint8);original[30:350,40:450]=(40,80,150)
    source=tmp_path/'original.png';write_image(source,original);view.original=original;view.source_path=source
    yield view,app
    if view.worker:view.worker.cancelled.set();view.worker.wait(10000)
    for dialog in view.findChildren(__import__('PySide6.QtWidgets',fromlist=['QDialog']).QDialog):dialog.reject()
    view.close();host.close();app.processEvents()


@pytest.mark.parametrize('count',[1,2,3,4])
def test_full_original_and_adaptive_floor_cards(studio,tmp_path,count):
    view,app=studio;template=np.full((180,200,3),90,np.uint8);path=tmp_path/'clean.png';write_image(path,template)
    entries=[dict(floor=str(-i-1),template_file=str(path),source_polygon=[[10+i,10],[110,10],[110,100],[10+i,100]]) for i in range(count)]
    candidate=dict(mode='phosphorosis-nightmare',map_id='09',region_conflict=False,candidate_id='phosphorosis-nightmare:09',floors=entries)
    view.report=dict(status='suggested',candidates=[candidate]);view.candidate=candidate;view.show_pairing();view.show();app.processEvents()
    assert np.array_equal(view.source_canvas.array,view.original)
    assert len(view.floor_buttons)==count
    view.select_pair_floor(count-1)
    assert view.source_canvas.polygon==entries[-1]['source_polygon']
    assert np.array_equal(view.source_canvas.array,view.original)
    assert view.floor_buttons[-1].property('selected')


def test_unmatched_image_keeps_source_visible(studio):
    view,app=studio;view.report={'status':'unmatched','candidates':[]};view.candidate=None;view.show_pairing()
    assert np.array_equal(view.source_canvas.array,view.original)


def test_repeated_page_changes_do_not_leave_old_controls_visible(studio):
    view,app=studio
    view.show_import();view.show_library();view.show_import();app.processEvents()
    from PySide6.QtWidgets import QPushButton
    visible=[b.text() for b in view.findChildren(QPushButton) if b.isVisibleTo(view)]
    assert visible.count('开始地图配对')==1
    assert '导入我的路线' not in visible


def test_cancelled_task_does_not_publish_results(studio):
    view,app=studio;results=[];errors=[]
    task=Task(lambda t:t.report('unreachable'),view)
    task.cancelled.set();task.result.connect(results.append);task.error.connect(errors.append)
    task.run()
    assert not results and errors and '已取消' in errors[0]


def test_main_window_route_settings_exposes_embedded_studio():
    from test_dual_mode_workspace import MemoryRemote,settings_data,deliver_settings
    from src.presentation.qt.main_window import MainWindow
    from src.ui_adapter.app_state import snapshot
    from test_qt_ui_adapter import backend_state
    app=QApplication.instance() or QApplication([]);remote=MemoryRemote();window=MainWindow(remote=remote)
    remote.incoming.append(('state',snapshot(backend_state())));window.refresh_state();window.show();window.navigate('route')
    deliver_settings(window,settings_data());window.settings_window.route_studio_button.click();app.processEvents()
    assert isinstance(window.workspace_stack.currentWidget(),RouteStudio)
    window.route_studio.leave();app.processEvents()
    assert window.workspace_stack.currentWidget() is window.settings_window
    window.close()
