"""Approved route workshop: full original, explicit pairing, reviewed native routes."""
from pathlib import Path
import json
import copy
import os
from datetime import datetime
import shutil
import threading
import uuid
import zipfile

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal, QThread, QPointF, QRectF, QEvent, QTimer
from PySide6.QtGui import QPainter, QColor, QPen, QImage, QPixmap, QPalette
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QGridLayout,QScrollArea,
    QFileDialog,QComboBox,QCheckBox,QLineEdit,QProgressBar,QDialog,QSlider,QApplication,QMenu,QFrame,QButtonGroup,QPushButton)

from ...route_reconstruction import MODES,read_image,template_catalog,reconstruct,export_result,write_image
from ...route_pairing import pair_route,export_pairing,floor_label
from ...custom_routes import library,save_route,manage,directory,asset
from ...distribution import atomic_json
from .workspace_widgets import text,control,panel,icon_label,select
from .image_arrays import display_rgb
from . import theme as t
from .dialogs import AppDialog, notice, Toast, dialog_icon, STYLE
from .route_merge_ui import RouteMergeMixin


class Cancelled(Exception):pass


class Task(QThread):
    progress=Signal(object)
    result=Signal(object)
    error=Signal(str)
    def __init__(self,fn,parent):
        super().__init__(parent);self.fn=fn;self.cancelled=threading.Event()
    def check(self):
        if self.cancelled.is_set():raise Cancelled('已取消，原图和已完成预览已保留')
    def report(self,value):self.check();self.progress.emit(value)
    def run(self):
        try:
            result=self.fn(self);self.check();self.result.emit(result)
        except Exception as exc:self.error.emit(str(exc))


class ImageCanvas(QWidget):
    clicked=Signal(object)
    view_changed=Signal(object)
    def __init__(self,parent=None):
        super().__init__(parent);self.array=None;self.pixmap=None;self.polygon=None;self.points=[]
        self.zoom=1.;self.pan=QPointF();self.drag=None;self.brush=None;self.mask=None;self.last_brush=None;self.undo_stack=[]
        self.setMinimumSize(100,100);self.setMouseTracking(True);self.point_pick=False;self.space_down=False;self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    def set_image(self,array,polygon=None):
        self.array=array;self.polygon=polygon;self.zoom=1.;self.pan=QPointF()
        if array is not None:
            rgb=display_rgb(array);fmt=QImage.Format.Format_RGBA8888 if rgb.shape[2]==4 else QImage.Format.Format_RGB888
            self.pixmap=QPixmap.fromImage(QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],fmt).copy())
        else:self.pixmap=None
        self.update()
    def transform_info(self):
        if self.pixmap is None:return 1.,QPointF()
        scale=min(self.width()/self.pixmap.width(),self.height()/self.pixmap.height())*self.zoom
        return scale,QPointF((self.width()-self.pixmap.width()*scale)/2,(self.height()-self.pixmap.height()*scale)/2)+self.pan
    def image_point(self,pos):
        scale,origin=self.transform_info();p=(pos-origin)/scale
        if self.array is not None and 0<=p.x()<self.array.shape[1] and 0<=p.y()<self.array.shape[0]:return (p.x(),p.y())
    def paintEvent(self,event):
        p=QPainter(self);p.fillRect(self.rect(),QColor(t.CANVAS));p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self.pixmap is None:return
        scale,origin=self.transform_info();p.translate(origin);p.scale(scale,scale);p.drawPixmap(0,0,self.pixmap)
        p.setPen(QPen(QColor(t.ACCENT),2/scale));p.setBrush(Qt.BrushStyle.NoBrush)
        if self.polygon is not None:
            from PySide6.QtGui import QPolygonF
            p.drawPolygon(QPolygonF([QPointF(float(x),float(y)) for x,y in self.polygon]))
        for i,(x,y) in enumerate(self.points):
            p.setBrush(QColor(t.ACCENT));p.drawEllipse(QPointF(x,y),6/scale,6/scale)
            p.drawText(QPointF(x+8/scale,y-8/scale),str(i+1))
        if self.mask is not None:
            ys,xs=np.nonzero(self.mask[::8,::8]);p.setPen(QPen(QColor('#e9a3a0' if self.brush=='exclude' else '#7dbd9b'),8))
            for x,y in zip(xs,ys):p.drawPoint(QPointF(float(x*8),float(y*8)))
    def mousePressEvent(self,event):
        self.setFocus();point=self.image_point(event.position())
        if self.space_down or event.button()==Qt.MouseButton.MiddleButton:
            self.drag=event.position();return
        if event.button()==Qt.MouseButton.LeftButton and self.brush and point:
            if self.mask is None:self.mask=np.zeros(self.array.shape[:2],np.uint8)
            self.undo_stack.append((self.mask,self.mask.copy()));self.undo_stack=self.undo_stack[-10:]
            self._stroke(point);return
        if event.button()==Qt.MouseButton.LeftButton and point:self.clicked.emit(point)
        if self.point_pick:return
        self.drag=event.position();self.last_brush=None
    def _stroke(self,point):
        if self.mask is None:self.mask=np.zeros(self.array.shape[:2],np.uint8)
        target=tuple(round(v) for v in point);scale,_=self.transform_info();radius=max(2,round(10/scale))
        cv2.line(self.mask,self.last_brush or target,target,255,radius*2);self.last_brush=target;self.update()
    def mouseMoveEvent(self,event):
        if self.brush and not self.space_down and self.drag is None and event.buttons() & Qt.MouseButton.LeftButton:
            point=self.image_point(event.position())
            if point:self._stroke(point)
        elif self.drag is not None:
            self.pan+=event.position()-self.drag;self.drag=event.position();self.update();self.view_changed.emit((self.zoom,self.pan))
    def mouseReleaseEvent(self,event):self.drag=None;self.last_brush=None
    def wheelEvent(self,event):
        self.zoom=min(12.,max(.5,self.zoom*(1.15 if event.angleDelta().y()>0 else 1/1.15)));self.update();self.view_changed.emit((self.zoom,self.pan))
    def reset_view(self):
        self.zoom=1.;self.pan=QPointF();self.update();self.view_changed.emit((self.zoom,self.pan))
    def keyPressEvent(self,event):
        if event.key()==Qt.Key.Key_Space:self.space_down=True;event.accept()
        else:super().keyPressEvent(event)
    def keyReleaseEvent(self,event):
        if event.key()==Qt.Key.Key_Space:self.space_down=False;event.accept()
        else:super().keyReleaseEvent(event)
    def focusOutEvent(self,event):
        self.space_down=False;self.drag=None;super().focusOutEvent(event)
    def sync(self,view):self.zoom,self.pan=view;self.update()
    def undo(self):
        if self.undo_stack:
            target,previous=self.undo_stack.pop();target[:]=previous;self.update()


class ImportIcon(QWidget):
    """Editable/native counterpart of the approved large tray-and-arrow icon."""
    def __init__(self,parent=None):
        super().__init__(parent);self.setFixedSize(96,96)
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen);p.setBrush(QColor(t.ACCENT_TINT));p.drawRoundedRect(self.rect(),24,24)
        p.setPen(QPen(QColor(t.ACCENT),2,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap,Qt.PenJoinStyle.RoundJoin))
        p.drawLine(48,59,48,25);p.drawLine(48,25,37,36);p.drawLine(48,25,59,36)
        p.drawLine(30,57,30,70);p.drawLine(30,70,66,70);p.drawLine(66,70,66,57)


class ImportCanvas(ImageCanvas):
    import_requested=Signal(object)
    choose_requested=Signal()
    error=Signal(str)
    EXTENSIONS={'.png','.jpg','.jpeg','.webp','.bmp'}
    def __init__(self,parent=None):
        super().__init__(parent);self.setObjectName('routeImportCanvas');self.setAcceptDrops(True);self.hovering=False
        self.empty=QWidget(self);self.empty.setObjectName('routeDropPrompt')
        layout=QVBoxLayout(self.empty);layout.setContentsMargins(12,12,12,12);layout.setSpacing(14);layout.addStretch()
        layout.addWidget(ImportIcon(),0,Qt.AlignmentFlag.AlignHCenter)
        self.heading=text('将路线图片拖到这里','sectionTitle',True);self.heading.setAlignment(Qt.AlignmentFlag.AlignCenter);layout.addWidget(self.heading)
        self.hint=text('也可以点击下方按钮选择文件','secondary',True);self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter);layout.addWidget(self.hint)
        self.choose=control('选择图片',self.choose_requested.emit,primary=True);self.choose.setFixedWidth(152);layout.addWidget(self.choose,0,Qt.AlignmentFlag.AlignHCenter);layout.addStretch()
        self.setMinimumSize(280,320)
    def resizeEvent(self,event):
        super().resizeEvent(event);self.empty.setGeometry(self.rect().adjusted(6,6,-6,-6))
    def set_image(self,array,polygon=None):
        super().set_image(array,polygon);self.empty.setVisible(array is None)
    def paintEvent(self,event):
        super().paintEvent(event)
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.hovering:p.fillRect(self.rect(),QColor(t.ACCENT_TINT))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(t.ACCENT if self.hovering else t.STROKE),2 if self.hovering else 1,Qt.PenStyle.SolidLine if self.hovering else Qt.PenStyle.DashLine))
        p.drawRoundedRect(self.rect().adjusted(2,2,-2,-2),12,12)
    @classmethod
    def dropped_path(cls,mime):
        urls=mime.urls()
        if len(urls)!=1:raise ValueError('请每次导入一张图片')
        if not urls[0].isLocalFile():raise ValueError('请从本机拖入图片文件')
        path=Path(urls[0].toLocalFile())
        if path.suffix.lower() not in cls.EXTENSIONS:raise ValueError('请选择 PNG、JPG、WebP 或 BMP 图片')
        if not path.is_file():raise ValueError('图片文件不存在或无法读取')
        return path
    def dragEnterEvent(self,event):
        try:path=self.dropped_path(event.mimeData())
        except ValueError as exc:self.error.emit(str(exc));event.ignore();return
        self.hovering=True;self.empty.show();self.heading.setText('松开鼠标，导入路线图');self.hint.setText(path.name+' · 1 张图片');self.choose.hide();self.update();event.acceptProposedAction()
    def dragMoveEvent(self,event):event.acceptProposedAction()
    def reset_drag(self):
        self.hovering=False;self.heading.setText('将路线图片拖到这里');self.hint.setText('也可以点击下方按钮选择文件');self.choose.show();self.empty.setVisible(self.array is None);self.update()
    def dragLeaveEvent(self,event):self.reset_drag();event.accept()
    def dropEvent(self,event):
        self.reset_drag()
        try:path=self.dropped_path(event.mimeData())
        except ValueError as exc:self.error.emit(str(exc));event.ignore();return
        event.acceptProposedAction();self.import_requested.emit(path)


class RouteStudio(RouteMergeMixin,QWidget):
    def __init__(self,root,host,back):
        super().__init__(host);self.setObjectName('canvas');self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground,True)
        tick=(t.ASSETS/'modes/route-tick-mono.svg').as_posix()
        self.setStyleSheet(f'QCheckBox {{spacing:6px;}} QCheckBox::indicator {{width:16px;height:16px;border:1px solid {t.STROKE};border-radius:4px;background:{t.CANVAS};}} QCheckBox::indicator:checked {{background:{t.ACCENT};border-color:{t.ACCENT};image:url("{tick}");}}')
        self.root=Path(root);self.host=host;self.back=back;self.worker=None
        self._after_stop=None;self._stopping_dialog=None;self._last_dialog=None;self._task_outcome=None
        self.source_path=None;self.original=None;self.candidate=None;self.jobs=[];self.reviewed=set();self.skipped=set();self.corrections={}
        self.mode='phosphorosis-nightmare';self.current=0;self.work=None
        try:
            saved_mode=json.loads((directory(self.root)/'ui.json').read_text(encoding='utf-8')).get('mode')
            if saved_mode in MODES:self.mode=saved_mode
        except (OSError,ValueError,AttributeError):pass
        self.import_mode=None;self.source_name=''
        self.target_route_id=None;self.merge_revision=None;self.merge_decisions={};self.editor_page=None
        self.outer=QVBoxLayout(self);self.outer.setContentsMargins(28,24,28,20);self.outer.setSpacing(14)
        self.notice=text('','secondary',True);self.show_library()
        QApplication.instance().installEventFilter(self)
    def eventFilter(self,watched,event):
        if self.isVisible() and event.type() in (QEvent.Type.ApplicationActivate,QEvent.Type.ApplicationDeactivate,QEvent.Type.WindowActivate,QEvent.Type.WindowDeactivate):
            def update():
                active=QApplication.activeWindow()
                self.host.commands.settings_focus(bool(QApplication.activeModalWidget()) or (self.isVisible() and (active is self.host or (active is not None and self.isAncestorOf(active)))))
            QTimer.singleShot(0,update)
        return False
    def clear(self,title,sub='',step=None):
        def clear_layout(layout):
            while layout.count():
                item=layout.takeAt(0)
                if item.widget():item.widget().hide();item.widget().deleteLater()
                elif item.layout():clear_layout(item.layout());item.layout().deleteLater()
        clear_layout(self.outer)
        header=QHBoxLayout();labels=QVBoxLayout();labels.addWidget(text(title,'pageTitle'));labels.addWidget(text(sub,'muted',True));header.addLayout(labels,1)
        header.addWidget(control('返回路线设置',self.leave,'back'));self.outer.addLayout(header)
        if step is not None:
            steps=QHBoxLayout()
            for i,label in enumerate(['选择路线','地图配对','核对重建','保存使用']):
                b=control(('' if i<step else str(i+1)+'  ')+label,icon='confirm' if i<step else None);b.setEnabled(False);select(b,i==step);steps.addWidget(b)
            self.outer.addLayout(steps)
        self.body=QWidget();self.body_layout=QVBoxLayout(self.body);self.body_layout.setContentsMargins(0,0,0,0);self.body_layout.setSpacing(12)
        self.outer.addWidget(self.body,1);self.footer=QHBoxLayout();self.outer.addLayout(self.footer)
        self.notice=text('','secondary',True);self.outer.addWidget(self.notice)
    def leave(self):
        if self.worker and self.worker.isRunning():
            self.request_stop(self.back);return
        try:self.persist_draft()
        except Exception as exc:self.problem('草稿尚未保存','请检查磁盘空间后重试。当前导入仍保留在界面中。',exc,retry=self.leave);return
        self.back()

    def problem(self,title,message,error='',retry=None,retry_label='重试'):
        self.message(message)
        self._last_dialog=notice(self,title,message,str(error),retry=retry,retry_label=retry_label)
        return self._last_dialog

    def toast(self,message,detail='',path=None):
        self.message(message+(' · '+detail if detail else ''))
        self._toast=Toast(self,message,detail,path)

    def dialog(self,title,icon='info',width=520):
        self._last_dialog=AppDialog(self,title,icon,width)
        return self._last_dialog

    def route_summary(self,record):
        card,col=panel(horizontal=True,padding=12,gap=12);card.setObjectName('dialogSummary')
        for entry in list(record['floors'].values())[:2]:
            canvas=ImageCanvas();canvas.setMinimumSize(0,0);canvas.setFixedSize(52,64)
            try:canvas.set_image(read_image(asset(self.root,entry['image'])))
            except (ValueError,OSError):canvas.setToolTip('预览文件不可用')
            col.addWidget(canvas)
        labels=QVBoxLayout();labels.addWidget(text(record['name'],'sectionTitle',True));labels.addWidget(text(MODES[record['mode']]+' '+record['map_id']+'号','secondary'));labels.addWidget(text(' / '.join(floor_label(f) for f in record['floors']),'muted',True));col.addLayout(labels,1)
        return card

    def request_stop(self,after=None):
        if self._stopping_dialog:return False
        dialog=self.dialog('暂时停止这次导入？','info')
        dialog.paragraph('任务停止后，原图和已完成结果会保留为草稿。下次可从路线工坊继续。')
        dialog.paragraph('当前正在处理的楼层可能需要重新运行。','muted')
        dialog.buttons('继续等待','停止并保留草稿')
        if dialog.exec()!=QDialog.DialogCode.Accepted:return False
        if not self.worker or not self.worker.isRunning():
            if after:after()
            return True
        self._after_stop=after or self.show_library;self.worker.cancelled.set()
        busy=self.dialog('正在收尾，请稍等','pending');busy.paragraph('正在停止当前处理并保存已完成结果，完成后将返回。');bar=QProgressBar();bar.setRange(0,0);busy.body.addWidget(bar);busy.set_busy();self._stopping_dialog=busy;busy.open();return True

    def message(self,error):self.notice.setText(str(error))
    def persist_draft(self):
        if not self.work or not self.source_path:return
        corrections={}
        for floor,options in self.corrections.items():
            saved={k:v for k,v in options.items() if k not in ('include','exclude')}
            for kind in ('include','exclude'):
                if kind in options:
                    filename=self.work/('correction_'+floor+'_'+kind+'.png');write_image(filename,options[kind]);saved[kind]=str(filename)
            corrections[floor]=saved
        atomic_json(self.work/'draft.json',dict(source=str(self.source_path),candidate=self.candidate,
            jobs=self.jobs,reviewed=list(self.reviewed),skipped=list(self.skipped),mode=self.mode,source_name=self.source_name,corrections=corrections,
            target_route_id=self.target_route_id,merge_revision=self.merge_revision,merge_decisions=self.merge_decisions))

    def draft_paths(self):
        paths=[]
        for p in (directory(self.root)/'drafts').glob('*/draft.json'):
            try:
                if not json.loads(p.read_text(encoding='utf-8')).get('completed'):paths.append(p)
            except (OSError,ValueError):paths.append(p)
        return sorted(paths,key=lambda p:p.stat().st_mtime if p.exists() else 0,reverse=True)

    def resume_draft(self):
        paths=self.draft_paths()
        if not paths:self.toast('暂无未完成的导入');return
        dialog=self.dialog('从上次停下的地方继续','folder',600)
        dialog.paragraph('选择一份未完成的导入，原图与已有结果会一起恢复。')
        area=QScrollArea();area.setWidgetResizable(True);area.setFixedHeight(min(340,130*len(paths)))
        content=QWidget();content.setObjectName('scrollContent');layout=QVBoxLayout(content);layout.setContentsMargins(0,0,0,0);layout.setSpacing(12)
        group=QButtonGroup(dialog);group.setExclusive(True);selected=[paths[0]]
        for i,path in enumerate(paths):
            try:draft=json.loads(path.read_text(encoding='utf-8'))
            except (OSError,ValueError):draft={}
            button=QPushButton();button.setProperty('role','draft');button.setAccessibleName('恢复导入草稿');button.setCheckable(True);button.setFixedHeight(106);row=QHBoxLayout(button);row.setContentsMargins(12,12,12,12);row.setSpacing(12)
            preview=ImageCanvas();preview.setMinimumSize(0,0);preview.setFixedSize(56,72);preview.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            try:preview.set_image(read_image(Path(draft['source'])))
            except Exception:pass
            row.addWidget(preview);copycol=QVBoxLayout();name=draft.get('source_name') or Path(draft.get('source','无法读取的草稿')).name
            label=text(name,'sectionTitle',True);label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents);copycol.addWidget(label)
            c=draft.get('candidate');stage='待核对重建' if draft.get('jobs') else '待核对地图' if c else '待选择地图'
            desc=(MODES.get(c.get('mode'),'')+' '+c.get('map_id','')+'号 / ' if c else '')+stage
            copycol.addWidget(text(desc,'secondary',True));copycol.addWidget(text(datetime.fromtimestamp(path.stat().st_mtime).strftime('最近保存 · %m月%d日 %H:%M'),'muted'));row.addLayout(copycol,1)
            for label in button.findChildren(QWidget):label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            group.addButton(button,i);layout.addWidget(button);button.toggled.connect(lambda on,b=button,p=path:(select(b,on),selected.__setitem__(0,p) if on else None));button.setChecked(i==0)
        area.setWidget(content);dialog.body.addWidget(area)
        def restore():
            if self.restore_draft(selected[0]):dialog.accept()
        dialog.buttons('暂不继续','继续所选草稿',restore);dialog.exec()

    def restore_draft(self,path):
        # Read and validate first: failed recovery must not mutate the current editor.
        try:
            draft=json.loads(Path(path).read_text(encoding='utf-8'));source=Path(draft['source']);original=read_image(source)
            if draft['mode'] not in MODES:raise ValueError('草稿模式已不可用')
            candidate=draft.get('candidate');jobs=draft.get('jobs',[])
            pending=Path(path).parent/'last_jobs.json'
            if pending.is_file() and candidate:
                completed=json.loads(pending.read_text(encoding='utf-8'));found={j['floor']:j for j in jobs};found.update({j['floor']:j for j in completed if not any(old.get('output')==j.get('output') and old.get('status')==j.get('status') for old in jobs if old['floor']==j['floor'])})
                changed={j['floor'] for j in completed if not any(old.get('output')==j.get('output') for old in jobs if old['floor']==j['floor'])}
                draft['reviewed']=[f for f in draft.get('reviewed',[]) if f not in changed];draft['skipped']=[f for f in draft.get('skipped',[]) if f not in changed]
                jobs=[found.get(e['floor'],dict(floor=e['floor'],status='failed',error='尚未处理，可重试此层')) for e in candidate['floors']] if found else jobs
            if jobs and not candidate:raise ValueError('草稿缺少地图配对信息')
            for job in jobs:
                if job.get('status')!='failed':
                    for name in ('rebuilt.png','aligned_source.png'):read_image(Path(job['output'])/name)
            corrections=copy.deepcopy(draft.get('corrections',{}))
            for options in corrections.values():
                for kind in ('include','exclude'):
                    if kind in options:
                        mask=read_image(Path(options[kind]));options[kind]=mask if mask.ndim==2 else mask[:,:,0]
        except Exception as exc:
            self.problem('这份草稿暂时无法打开','原图或草稿文件无法读取。可以选择其他草稿，或重新导入原图；当前导入不会被替换。',exc);return False
        self.work=Path(path).parent;self.source_path=source;self.original=original;self.candidate=candidate;self.jobs=jobs
        self.target_route_id=draft.get('target_route_id');self.merge_revision=draft.get('merge_revision');self.merge_decisions=draft.get('merge_decisions',{})
        self.reviewed=set(draft.get('reviewed',[]));self.skipped=set(draft.get('skipped',[]));self.mode=draft['mode'];self.current=0;self.corrections=corrections;self.report={'status':'manual'};self.source_name=draft.get('source_name',source.name)
        if self.jobs:self.show_review()
        elif self.candidate:self.show_pairing()
        else:self.show_import()
        return True

    def task(self,title,fn,callback):
        if self.worker and self.worker.isRunning():return
        try:
            self.persist_draft()
            if self.task_kind=='rebuild':atomic_json(self.work/'last_jobs.json',[])
        except Exception as exc:self.problem('无法准备导入任务','请检查磁盘空间后重试。当前原图和结果仍保留。',exc);return
        self.clear(title,'处理在后台进行，原图与已完成预览会保留。',1 if '配对' in title else 2)
        image=ImageCanvas();image.set_image(self.original);self.body_layout.addWidget(image,1)
        self.progress=QProgressBar();self.progress.setRange(0,0);self.body_layout.addWidget(self.progress)
        self.progress_text=text('准备中…','secondary',True);self.body_layout.addWidget(self.progress_text)
        worker=Task(fn,self);self.worker=worker;self._task_outcome=None;self._task_callback=callback
        self.footer.addWidget(control('停止并保留草稿',self.request_stop,'back'))
        def progress(value):
            if self.worker is not worker:return
            if isinstance(value,tuple):
                done,total,label=value;self.progress.setRange(0,total);self.progress.setValue(done);self.progress_text.setText(label)
            else:
                import re
                match=re.search(r'地图配对 (\d+)/(\d+)',str(value))
                if match:self.progress.setRange(0,int(match[2]));self.progress.setValue(int(match[1]))
                self.progress_text.setText(str(value))
        def outcome(ok,value):
            if self.worker is worker:self._task_outcome=(ok,value)
        worker.progress.connect(progress);worker.result.connect(lambda value:outcome(True,value));worker.error.connect(lambda error:outcome(False,error))
        worker.finished.connect(lambda:self._finished(worker));worker.start()

    def _finished(self,worker):
        if self.worker is not worker:worker.deleteLater();return
        self.worker=None;outcome=self._task_outcome or (False,'任务未返回结果');after=self._after_stop;self._after_stop=None
        if self._stopping_dialog:
            self._stopping_dialog.set_busy(False);self._stopping_dialog.accept();self._stopping_dialog.deleteLater();self._stopping_dialog=None
        try:
            if outcome[0] and not worker.cancelled.is_set():self._task_callback(outcome[1])
            else:self.failed(outcome[1],cancelled=worker.cancelled.is_set())
            self.persist_draft()
        except Exception as exc:
            self.problem('草稿尚未保存成功','已完成结果仍保留在当前会话，请检查磁盘空间后重试。',exc,retry=self.retry_draft_save);after=None
        worker.deleteLater()
        if after:QTimer.singleShot(0,after)

    def retry_draft_save(self):
        try:self.persist_draft();self.toast('导入草稿已保存')
        except Exception as exc:self.problem('草稿尚未保存成功','当前会话中的结果仍保留，请检查磁盘空间。',exc,retry=self.retry_draft_save)

    def failed(self,error,cancelled=False):
        pending=self.work/'last_jobs.json' if self.work else None
        if getattr(self,'task_kind',None)=='rebuild' and pending and pending.is_file():
            completed=json.loads(pending.read_text(encoding='utf-8'));found={j['floor']:j for j in self.jobs};found.update({j['floor']:j for j in completed});self.reviewed.difference_update(j['floor'] for j in completed);self.skipped.difference_update(j['floor'] for j in completed)
            self.jobs=[found.get(e['floor'],dict(floor=e['floor'],status='failed',error='尚未处理，可重试此层')) for e in self.candidate['floors']];self.current=0;self.show_review()
        else:self.show_import()
        self.persist_draft()
        if cancelled:self.message('任务已停止，原图和已完成结果已保留。')
        else:self.problem('本次处理未完成','已完成结果仍保留，可返回原图或重试未完成楼层。',error)

    def refresh_backend(self):
        self.host.commands.settings_request('custom-routes-'+uuid.uuid4().hex,'custom_routes_refresh',{})
    def show_library(self):
        self.clear('路线工坊','导入喜欢的路线，让每次探索更顺手。')
        try:data=library(self.root)
        except Exception as exc:
            self.body_layout.addWidget(dialog_icon('warning',40));self.body_layout.addWidget(text('路线库暂时无法打开','sectionTitle'));self.body_layout.addWidget(text('路线文件仍保留在本机，请检查后重试。','secondary'));self.body_layout.addStretch();self.footer.addWidget(control('重新读取',self.show_library));self.problem('无法读取路线库','当前文件不会被覆盖，请检查路线库文件后重试。',exc,retry=self.show_library);return
        rows=[r for r in data['routes'] if r['mode']==self.mode]
        row=QHBoxLayout();mode=QComboBox()
        for key,name in MODES.items():mode.addItem(name,key)
        mode.setCurrentIndex(mode.findData(self.mode));mode.currentIndexChanged.connect(lambda:self.change_mode(mode.currentData()))
        row.addWidget(icon_label('phosphorosis-color' if self.mode.startswith('phosphorosis') else 'misfortune-color',32));row.addWidget(mode);row.addWidget(text(str(len(rows))+' 条我的路线','muted'));row.addStretch()
        row.addWidget(control('绘制路线',self.open_editor,'route'));row.addWidget(control('导入我的路线',self.begin_import,'route-upload-mono',True));self.body_layout.addLayout(row)
        area=QScrollArea();area.setObjectName('routeLibraryScroll');area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content=QWidget();content.setObjectName('scrollContent');content.setAttribute(Qt.WidgetAttribute.WA_StyledBackground,True)
        palette=area.viewport().palette();palette.setColor(QPalette.ColorRole.Window,QColor(t.CANVAS));palette.setColor(QPalette.ColorRole.Base,QColor(t.CANVAS))
        area.viewport().setPalette(palette);area.viewport().setAutoFillBackground(True)
        content.setPalette(palette);content.setAutoFillBackground(True)
        col=QVBoxLayout(content);col.setContentsMargins(0,0,0,0);col.setSpacing(16)
        if not rows:
            card,layout=panel(padding=28,gap=14);card.setObjectName('routeLibraryEmpty');card.setStyleSheet(f'QWidget#routeLibraryEmpty {{background:{t.SURFACE};border-radius:12px;}}');card.setMinimumHeight(330)
            layout.addStretch();layout.addWidget(ImportIcon(),0,Qt.AlignmentFlag.AlignHCenter)
            for caption,role in [('收藏你的第一条路线','sectionTitle'),('放入一张路线图，自动寻找对应地图与楼层。','secondary')]:
                label=text(caption,role,True);label.setAlignment(Qt.AlignmentFlag.AlignCenter);layout.addWidget(label)
            button=control('选择路线图片',self.begin_import,primary=True);button.setFixedWidth(184);layout.addWidget(button,0,Qt.AlignmentFlag.AlignHCenter)
            label=text('支持单层图和多楼层合图','muted');label.setAlignment(Qt.AlignmentFlag.AlignCenter);layout.addWidget(label);layout.addStretch();col.addWidget(card,1)
            hints=QHBoxLayout()
            for symbol,title,sub in [('route-upload-mono','导入图片','保留完整原图'),('locate','确认地图','编号与楼层由你核对'),('confirm','保存使用','小抄与虚像分别应用')]:
                item,line=panel(horizontal=True,padding=16,gap=12);line.addWidget(icon_label(symbol,28,t.ACCENT));copy=QVBoxLayout();copy.addWidget(text(title));copy.addWidget(text(sub,'muted',True));line.addLayout(copy,1);hints.addWidget(item,1)
            col.addLayout(hints)
        for record in rows:
            card,layout=panel(padding=20,gap=16);top=QHBoxLayout();top.setSpacing(20)
            previews=QWidget();previews.setFixedSize(184,134);grid=QGridLayout(previews);grid.setContentsMargins(0,0,0,0);grid.setSpacing(4)
            for i,(floor,entry) in enumerate(record['floors'].items()):
                thumb=ImageCanvas();thumb.setMinimumSize(0,0)
                try:thumb.set_image(read_image(asset(self.root,entry['image'])))
                except (ValueError,OSError):thumb.setToolTip('预览文件不可用，请重新导入')
                thumb.setToolTip(floor_label(floor));grid.addWidget(thumb,i//2,i%2)
            top.addWidget(previews);details=QVBoxLayout();heading=QHBoxLayout();name=text(record['name'],'sectionTitle',True);name.setMinimumWidth(0);heading.addWidget(name,1);heading.addWidget(icon_label('confirm',16,t.ACCENT));heading.addWidget(text('已保存','value'))
            more=control('更多 ···');menu=QMenu(more)
            for title,fn in [('重命名',self.rename),('导出路线',self.export),('删除路线',self.delete)]:menu.addAction(title,lambda checked=False,r=record,action=fn:action(r))
            more.setMenu(menu);heading.addWidget(more);details.addLayout(heading);details.addWidget(text(MODES[record['mode']]+' '+record['map_id']+'号','secondary'))
            floors=('-1','-2','-3','-4') if record['mode'].startswith('phosphorosis') else ('2nd','1st','b1')
            missing=[floor_label(f) for f in floors if f not in record['floors']]
            details.addWidget(text(f"已覆盖 {len(record['floors'])} / {len(floors)} 层 · "+' / '.join(floor_label(f) for f in record['floors']),'value',True))
            details.addWidget(text(('待补充：'+' / '.join(missing)+' · 沿用当前内置版本') if missing else '全部楼层已齐全，可继续编辑或替换','muted',True));top.addLayout(details,1);layout.addLayout(top)
            selection=data['active'].get(record['mode'],{}).get(record['map_id'],{})
            choices=QHBoxLayout();choices.addWidget(icon_label('display',20,t.ACCENT));choices.addWidget(text('应用到','secondary'));sheet=QCheckBox('小抄');sheet.setChecked(selection.get('sheet')==record['id']);ghost=QCheckBox('虚像');ghost.setChecked(selection.get('overlay')==record['id']);choices.addWidget(sheet);choices.addWidget(ghost)
            if sheet.isChecked() or ghost.isChecked():choices.addWidget(text('使用中','value'))
            choices.addStretch();choices.addWidget(control('补充楼层',lambda r=record:self.begin_import(r),'layers'));choices.addWidget(control('编辑路线',lambda r=record:self.open_editor(r),'route'));choices.addWidget(control('查看路线',lambda r=record:self.inspect_saved(r)))
            choices.addWidget(control('应用选择',lambda r=record,s=sheet,g=ghost:self.manage_route(r,'apply',sheet=s.isChecked(),overlay=g.isChecked()),primary=True));layout.addLayout(choices);col.addWidget(card)
        if rows:
            card,line=panel(horizontal=True,padding=20,gap=16);line.addWidget(icon_label('route-upload-mono',32,t.ACCENT));copy=QVBoxLayout();copy.addWidget(text('还有喜欢的路线？','sectionTitle'));copy.addWidget(text('添加新版本，按地图分别管理。','muted'));line.addLayout(copy,1);line.addWidget(control('导入图片',self.begin_import));col.addWidget(card)
        if self.draft_paths():
            card,line=panel(horizontal=True,padding=16,gap=12);line.addWidget(icon_label('pending',24,t.ACCENT));copy=QVBoxLayout();copy.addWidget(text('上次导入尚未完成'));copy.addWidget(text('原图和已完成的预览保存在本机','muted'));line.addLayout(copy,1);line.addWidget(control('继续导入',self.resume_draft));col.addWidget(card)
        if self.editor_drafts():
            card,line=panel(horizontal=True,padding=16,gap=12);line.addWidget(icon_label('route',24,t.ACCENT));line.addWidget(text('还有未完成的手绘草稿'),1);line.addWidget(control('恢复编辑',self.resume_editor));col.addWidget(card)
        if rows:col.addStretch()
        area.setWidget(content);self.body_layout.addWidget(area,1)
        self.footer.addWidget(text('未导入的楼层沿用当前内置版本；每张地图可分别选择小抄与虚像。','muted',True))
    def remember_mode(self):atomic_json(directory(self.root)/'ui.json',dict(mode=self.mode))

    def open_editor(self,record=None):
        from .route_editor_window import choose_editor
        choose_editor(self,record if isinstance(record,dict) else None)

    def editor_drafts(self):
        return sorted((p.parent for p in (directory(self.root)/'editor_drafts').glob('*/current.json') if not (p.parent/'completed.json').exists()),key=lambda p:(p/'current.json').stat().st_mtime,reverse=True)

    def resume_editor(self):
        from ...route_editor import load_draft
        from .route_editor_window import RouteEditorWindow
        paths=self.editor_drafts()
        if not paths:return
        d=self.dialog('恢复路线编辑','folder',580);choices=QComboBox()
        for p in paths:
            try:
                pointer=json.loads((p/'current.json').read_text(encoding='utf-8'));meta=json.loads((p/pointer['snapshot']/'editor_document.json').read_text(encoding='utf-8'))
                caption=MODES[meta['mode']]+' '+meta['map_id']+'号 · '+floor_label(meta['floor'])+' · '+datetime.fromtimestamp((p/'current.json').stat().st_mtime).strftime('%m-%d %H:%M')
            except Exception:caption='无法读取的草稿 · '+p.name[:8]
            choices.addItem(caption,str(p))
        d.body.addWidget(choices)
        def restore():
            try:editor=load_draft(self.root,Path(choices.currentData()))
            except Exception as exc:d.set_failure('草稿暂时无法恢复，当前路线未改变。',exc);return
            d.accept();self.editor_page=RouteEditorWindow(self,editor,Path(choices.currentData()));self.editor_page.exec()
        d.buttons('暂不恢复','继续编辑',restore);d.exec()
    def change_mode(self,mode):
        self.mode=mode;self.show_library()
        try:self.remember_mode()
        except OSError as exc:self.message('当前模式显示正常，但未能保存选择：'+str(exc))
    def manage_route(self,record,op,**values):
        try:manage(self.root,record['id'],op,**values)
        except Exception as exc:self.problem('路线操作未完成','原路线仍保留，请检查后重试。',exc);return False
        self.refresh_backend();self.show_library();self.toast({'rename':'路线名称已更新','delete':'路线已删除','apply':'路线选择已应用'}.get(op,'操作完成'));return True

    def rename(self,record):
        dialog=self.dialog('为路线起一个好记的名字','layers');dialog.body.addWidget(text('路线名称','secondary'))
        name=QLineEdit(record['name']);name.setObjectName('routeName');name.setMaxLength(60);name.setPlaceholderText('输入路线名称');dialog.body.addWidget(name);dialog.paragraph('只修改名称，不影响地图配对和当前应用。')
        def save():
            try:manage(self.root,record['id'],'rename',name=name.text())
            except Exception as exc:
                if isinstance(exc,ValueError):dialog.set_error(str(exc))
                else:dialog.set_failure('名称尚未保存，当前输入仍保留。请检查后重试。',exc)
                return
            dialog.accept();self.refresh_backend();self.show_library();self.toast('路线名称已更新','当前应用和地图配对保持不变')
        button=dialog.buttons('取消','保存名称',save)
        def validate():button.setEnabled(bool(name.text().strip()));dialog.set_error('' if name.text().strip() else '请输入路线名称。')
        name.textChanged.connect(validate);validate();dialog.initial_focus=name;name.selectAll();dialog.exec()

    def delete(self,record):
        try:selection=library(self.root)['active'].get(record['mode'],{}).get(record['map_id'],{})
        except Exception as exc:self.problem('无法读取路线状态','请检查路线库文件后重试。',exc);return
        used=[title for key,title in [('sheet','小抄'),('overlay','虚像')] if selection.get(key)==record['id']]
        dialog=self.dialog('删除这条路线？','warning');dialog.body.addWidget(self.route_summary(record))
        dialog.paragraph(('这条路线正用于'+ '和'.join(used)+'。删除后，以上楼层将恢复当前内置版本；其他地图不受影响。') if used else '这条路线目前未被使用，删除不会改变小抄或虚像的显示。')
        dialog.paragraph('删除后无法在路线库恢复。','muted')
        def remove():
            try:manage(self.root,record['id'],'delete')
            except Exception as exc:dialog.set_failure('删除未完成，原路线仍保留。请检查后重试。',exc);return
            dialog.accept();self.refresh_backend();self.show_library();self.toast('路线已删除','受影响楼层已恢复当前内置版本' if used else '当前显示选择保持不变')
        dialog.buttons('保留路线','删除路线',remove,destructive=True);dialog.exec()

    def export(self,record):
        import re
        filename=re.sub(r'[<>:"/\\|?*]','_',record['name']).strip().strip('.') or '我的路线'
        path,_=QFileDialog.getSaveFileName(self,'导出路线',filename+'.zip','路线归档 (*.zip)')
        if not path:return False
        return self.export_to(record,Path(path))

    def export_to(self,record,path):
        path=Path(path);temporary=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
        try:
            # Validate the manifest references before publishing an archive.
            for entry in record['floors'].values():asset(self.root,entry['image'])
            with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as archive:
                archive.writestr('route.json',json.dumps(record,ensure_ascii=False,indent=2))
                for file in (directory(self.root)/record['id']).rglob('*'):
                    if file.is_file():archive.write(file,str(file.relative_to(directory(self.root))))
            os.replace(temporary,path)
        except Exception as exc:
            try:temporary.unlink(missing_ok=True)
            except OSError:pass
            self.problem('未能完成导出','目标文件无法写入，可选择其他文件夹。路线库中的原路线不受影响。',exc,retry=lambda:self.export(record),retry_label='重新选择位置');return False
        self.toast('路线已导出',str(path),path.parent);return True

    def inspect_saved(self,record):
        self.clear('查看已保存路线',record['name']+' · '+MODES[record['mode']]+' '+record['map_id']+'号')
        tabs=QHBoxLayout();image=ImageCanvas();buttons=[]
        def update(floor):
            try:image.set_image(read_image(asset(self.root,record['floors'][floor]['image'])))
            except Exception as exc:image.set_image(None);self.problem('路线预览无法读取','可以返回路线库，或重新导入原图。',exc)
            for f,b in buttons:select(b,f==floor)
        for floor in record['floors']:
            button=control(floor_label(floor),lambda f=floor:update(f));buttons.append((floor,button));tabs.addWidget(button)
        tabs.addStretch();tabs.addWidget(control('适应窗口',lambda:image.reset_view(),'maximize'));self.body_layout.addLayout(tabs)
        card,col=panel(padding=16);col.addWidget(image,1);col.addWidget(text('滚轮缩放 · 拖动查看 · 仅浏览，不改变应用选择','muted'));self.body_layout.addWidget(card,1)
        self.footer.addWidget(control('返回路线库',self.show_library,'back'));update(next(iter(record['floors'])))

    def show_import(self):
        self.clear('导入我的路线','放入路线图片，自动寻找编号和楼层。',0)
        row=QHBoxLayout();left,col=panel(padding=16);title=QHBoxLayout();title.addWidget(text('路线原图','sectionTitle'),1);title.addWidget(text('已导入' if self.original is not None else '尚未导入','muted'));col.addLayout(title)
        self.import_canvas=ImportCanvas();self.import_canvas.set_image(self.original);self.import_canvas.choose_requested.connect(self.choose_file);self.import_canvas.import_requested.connect(self.import_file);self.import_canvas.error.connect(self.message);col.addWidget(self.import_canvas,1)
        if self.original is not None:
            col.addWidget(text(self.source_name or self.source_path.name,'muted',True));col.addWidget(control('更换图片',self.choose_file,'route-upload-mono'))
        col.addWidget(text('PNG / JPG / WebP / BMP · 一次导入一张图片','muted',True));row.addWidget(left,3)
        right,col=panel(padding=20);col.addWidget(text('让我们帮你对上号','sectionTitle'));col.addWidget(text('不需要先知道编号，也不用先拆分楼层。','secondary',True));col.addWidget(text('搜索范围','muted'));self.mode_filter=QComboBox();self.mode_filter.addItem('全部支持的模式',None)
        for key,name in MODES.items():self.mode_filter.addItem(name,key)
        self.mode_filter.setCurrentIndex(max(0,self.mode_filter.findData(self.import_mode)));self.mode_filter.currentIndexChanged.connect(lambda:self.set_import_mode(self.mode_filter.currentData()))
        col.addWidget(self.mode_filter);col.addWidget(text('知道模式时可缩小范围，减少等待。','muted',True));col.addSpacing(8)
        for symbol,caption in [('misfortune-color','厄运之女 · 噩梦'),('phosphorosis-color','磷光症 · 困难 / 噩梦')]:
            item=QHBoxLayout();item.addWidget(icon_label(symbol,28));item.addWidget(text(caption,'secondary'),1);col.addLayout(item)
        col.addSpacing(12);col.addWidget(text('导入后完整显示原图。\n确认配对结果后，才开始重建。','value',True));col.addStretch();row.addWidget(right,2);self.body_layout.addLayout(row,1)
        self.footer.addWidget(control('返回路线库',self.show_library,'back'));self.footer.addStretch()
        if self.original is None:self.footer.addWidget(text('请先导入一张图片','muted'))
        self.pair_button=control('开始地图配对',self.start_pairing,'locate',True);self.pair_button.setEnabled(self.original is not None);self.footer.addWidget(self.pair_button)
    def set_import_mode(self,mode):self.import_mode=mode
    def choose_file(self):
        path,_=QFileDialog.getOpenFileName(self,'选择路线图片','','图片 (*.png *.jpg *.jpeg *.webp *.bmp)')
        if not path:return
        self.import_file(Path(path))
    def import_file(self,path):
        path=Path(path)
        if self.worker and self.worker.isRunning():self.message('请等待当前任务结束后再更换图片');return False
        try:
            if path.suffix.lower() not in ImportCanvas.EXTENSIONS:raise ValueError('请选择 PNG、JPG、WebP 或 BMP 图片')
            original=read_image(path)
            if self.original is not None:
                dialog=self.dialog('用新图片开始一次导入？','folder',600);row=QHBoxLayout()
                for label,array in [('当前原图',self.original),('新图片',original)]:
                    card,col=panel(padding=12,gap=8);col.addWidget(text(label,'secondary'));canvas=ImageCanvas();canvas.set_image(array);canvas.setFixedHeight(150);col.addWidget(canvas);row.addWidget(card,1)
                dialog.body.addLayout(row);dialog.paragraph('新图片需要重新配对。当前原图及已完成结果会保留为草稿，可稍后继续。');dialog.buttons('保留当前图片','更换并开始')
                if dialog.exec()!=QDialog.DialogCode.Accepted:return False
                self.persist_draft()
            work=directory(self.root)/'drafts'/uuid.uuid4().hex;work.mkdir(parents=True)
            source=work/('original'+path.suffix);shutil.copy2(path,source)
            # Publish the draft before replacing the currently visible source.
            atomic_json(work/'draft.json',dict(source=str(source),candidate=None,jobs=[],reviewed=[],skipped=[],mode=self.mode,source_name=path.name,
                target_route_id=self.target_route_id,merge_revision=None,merge_decisions={}))
            self.original=original;self.source_path=source;self.source_name=path.name;self.work=work;self.jobs=[];self.reviewed=set();self.skipped=set();self.corrections={};self.candidate=None;self.show_import();self.message(path.name);return True
        except Exception as exc:self.problem('这张图片暂时无法读取','请检查图片可否正常打开，或另存为 PNG、JPG、WebP、BMP 后重试。当前原图和结果均已保留。',exc,retry=self.choose_file,retry_label='重新选择图片');return False
    def start_pairing(self):
        if self.source_path is None:self.message('请先选择路线图');return
        mode=self.mode_filter.currentData();source=self.source_path
        self.task_kind='pair'
        def run(task):
            report=pair_route(self.root,source,mode=mode,progress=task.report);task.check()
            export_pairing(report,self.work/('pairing_'+uuid.uuid4().hex));return report
        self.task('正在地图配对',run,self.pairing_done)
    def pairing_done(self,report):
        def key(entry):
            f=entry['floor'];return abs(int(f)) if f.startswith('-') else {'2nd':0,'1st':1,'b1':2}.get(f,9)
        for c in report['candidates']:c['floors'].sort(key=key)
        self.report=report;self.candidate=report['candidates'][0] if report['candidates'] else None;self.current=0;self.show_pairing()
    def show_pairing(self):
        self.persist_draft()
        self.clear('确认地图配对','先核对原图和编号底图，再重建你的路线。',1)
        row=QHBoxLayout();left,col=panel(padding=16,gap=10);col.addWidget(text('导入原图','sectionTitle'));self.source_canvas=ImageCanvas();self.source_canvas.set_image(self.original);col.addWidget(self.source_canvas,1);col.addWidget(text('完整保留原图；框线只用于提示对应区域。','muted',True));row.addWidget(left,3)
        right,col=panel(padding=16,gap=10);self.pair_right=col
        candidate=self.candidate
        if not candidate:
            col.addWidget(dialog_icon('warning',40));col.addWidget(text('暂未找到可靠配对','sectionTitle'));col.addWidget(text('可更换清晰原图，或手动选择模式、编号及楼层。','secondary',True));col.addStretch()
        else:
            col.addWidget(icon_label('phosphorosis-color' if candidate['mode'].startswith('phosphorosis') else 'misfortune-color',32));col.addWidget(text(MODES[candidate['mode']]+' '+candidate['map_id']+'号','sectionTitle'))
            if len(getattr(self,'report',{}).get('candidates',[]))>1:
                choices=QComboBox()
                for c in self.report['candidates']:choices.addItem(MODES[c['mode']]+' '+c['map_id']+'号',c)
                choices.setCurrentIndex(next((i for i,c in enumerate(self.report['candidates']) if c['candidate_id']==candidate['candidate_id']),0));choices.currentIndexChanged.connect(lambda:self.select_candidate(choices.currentData()));col.addWidget(choices)
            floors=candidate['floors'];grid=QGridLayout();self.floor_buttons=[]
            for i,entry in enumerate(floors):
                card,layout=panel(padding=8,gap=4);button=control(floor_label(entry['floor']),lambda n=i:self.select_pair_floor(n),'layers');select(button,i==self.current);layout.addWidget(button)
                image=ImageCanvas();image.set_image(read_image(Path(entry['template_file'])));image.clicked.connect(lambda _,n=i:self.select_pair_floor(n));layout.addWidget(image,1);layout.addWidget(text('结构配对 · 待你确认','muted'))
                grid.addWidget(card,i//2 if len(floors)>2 else 0,i%2 if len(floors)>1 else 0);self.floor_buttons.append(button)
            if len(floors)==3:
                empty,layout=panel(padding=12,gap=6);layout.addStretch();layout.addWidget(icon_label('layers',26,t.MUTED));layout.addWidget(text('其余楼层未导入','secondary'));layout.addWidget(text('继续使用当前路线','muted'));layout.addStretch();grid.addWidget(empty,1,1)
            col.addLayout(grid,1);col.addWidget(control('放大当前楼层',self.enlarge_pair,'maximize'))
            if getattr(self,'report',{}).get('status')=='ambiguous':col.addWidget(text('候选接近，请核对后手动确认；不会自动确定第一名。','value',True))
        col.addWidget(control('手动更换地图 / 楼层',self.manual_pair,'layers'));row.addWidget(right,4);self.body_layout.addLayout(row,1)
        self.footer.addWidget(control('返回选图',self.show_import,'back'));self.footer.addStretch();start=control('配对正确，开始重建',self.start_rebuild,'confirm',True);start.setEnabled(candidate is not None and not candidate.get('region_conflict',False));self.footer.addWidget(start)
        if candidate:self.select_pair_floor(min(self.current,len(candidate['floors'])-1))
    def select_candidate(self,candidate):self.candidate=candidate;self.current=0;self.show_pairing()
    def select_pair_floor(self,index):
        self.current=index
        for i,b in enumerate(self.floor_buttons):select(b,i==index)
        self.source_canvas.polygon=self.candidate['floors'][index].get('source_polygon');self.source_canvas.update()
    def enlarge_pair(self):
        entry=self.candidate['floors'][self.current];clean=read_image(Path(entry['template_file']));route=self.original
        if entry.get('template_to_source') is not None:route=cv2.warpAffine(route,cv2.invertAffineTransform(np.asarray(entry['template_to_source'])),(clean.shape[1],clean.shape[0]))
        self.compare_dialog('核对 '+floor_label(entry['floor']),route,clean)
    def compare_dialog(self,title,left,right):
        self.clear(title,'放大查看结构是否相同；两侧缩放与平移同步。',1)
        row=QHBoxLayout();a=ImageCanvas();b=ImageCanvas();a.set_image(left);b.set_image(right);a.view_changed.connect(b.sync);b.view_changed.connect(a.sync)
        for label,canvas in [('原路线 · 对应区域',a),('干净模板底图',b)]:
            card,col=panel(padding=12,gap=8);col.addWidget(text(label,'sectionTitle'));col.addWidget(canvas,1);row.addWidget(card,1)
        self.body_layout.addLayout(row,1);self.footer.addWidget(control('返回配对',self.show_pairing,'back'));self.footer.addWidget(control('适应窗口',a.reset_view));self.footer.addStretch();self.footer.addWidget(control('编号不对？手动更换',self.manual_pair,'layers',True))
    def manual_pair(self):
        self.clear('手动选择地图与楼层','选择原图对应的模式和编号，只勾选图片中实际包含的楼层。',1)
        row=QHBoxLayout();left,col=panel(padding=16,gap=12);col.addWidget(text('导入原图','sectionTitle'));original=ImageCanvas();original.set_image(self.original);col.addWidget(original,1);row.addWidget(left,3)
        right,col=panel(padding=16,gap=12);col.addWidget(text('选择对应的干净底图','sectionTitle'));mode=QComboBox()
        for key,name in MODES.items():mode.addItem(name,key)
        mode.setCurrentIndex(mode.findData(self.candidate['mode'] if self.candidate else self.mode));numbers=QComboBox();col.addWidget(mode);col.addWidget(numbers)
        preview_area=QScrollArea();preview_area.setWidgetResizable(True);preview_widget=QWidget();preview_widget.setObjectName('scrollContent');preview_widget.setStyleSheet(f'background:{t.CANVAS};');preview_area.viewport().setStyleSheet(f'background:{t.CANVAS};');grid=QGridLayout(preview_widget);preview_area.setWidget(preview_widget);col.addWidget(preview_area,1)
        warning=text('请只勾选原图中包含的楼层。未导入楼层继续使用内置版本。','muted',True);col.addWidget(warning);row.addWidget(right,4);self.body_layout.addLayout(row,1);checks=[]
        def floors():
            while grid.count():
                item=grid.takeAt(0)
                if item.widget():item.widget().hide();item.widget().deleteLater()
            checks.clear();catalog=template_catalog(self.root,mode.currentData())
            entries=[(f,path) for (n,f),path in catalog.items() if n==numbers.currentText()]
            for i,(f,path) in enumerate(entries):
                card,layout=panel(padding=8,gap=8);check=QCheckBox(floor_label(f));check.floor=f;checks.append(check);layout.addWidget(check);image=ImageCanvas();image.set_image(read_image(path));image.setMinimumHeight(120);layout.addWidget(image);grid.addWidget(card,i//2,i%2)
                if self.candidate and self.candidate['mode']==mode.currentData() and self.candidate['map_id']==numbers.currentText():check.setChecked(f in [e['floor'] for e in self.candidate['floors']])
        def modes():
            numbers.blockSignals(True);numbers.clear();numbers.addItems(sorted({n for n,f in template_catalog(self.root,mode.currentData())}));numbers.blockSignals(False);floors()
        mode.currentIndexChanged.connect(modes);numbers.currentIndexChanged.connect(floors);modes()
        if self.candidate:numbers.setCurrentText(self.candidate['map_id'])
        def accept():
            chosen=[c.floor for c in checks if c.isChecked()]
            if not chosen:warning.setText('请至少选择一个实际包含的楼层。');return
            catalog=template_catalog(self.root,mode.currentData());self.candidate=dict(mode=mode.currentData(),map_id=numbers.currentText(),region_conflict=False,floors=[dict(floor=f,template_file=str(catalog[(numbers.currentText(),f)])) for f in chosen]);self.report={'status':'manual'};self.current=0;self.show_pairing()
        self.footer.addWidget(control('取消，返回配对',self.show_pairing,'back'));self.footer.addStretch();self.footer.addWidget(control('使用所选，核对底图',accept,'confirm',True))

    def start_rebuild(self,only=None):
        try:self.merge_target()
        except Exception as exc:
            def independent():
                self.target_route_id=None;self.merge_revision=None;self.merge_decisions={};self.start_rebuild(only)
            self.problem('地图与补充目标不一致','可返回重新配对，也可以保留当前配对，重建为独立路线。',exc,retry=independent,retry_label='作为独立路线重建');return
        candidate=self.candidate;entries=candidate['floors'] if only is None else [e for e in candidate['floors'] if e['floor']==only]
        self.mode=candidate['mode']
        self.task_kind='rebuild'
        def run(task):
            jobs=[]
            for i,entry in enumerate(entries):
                task.check();floor=entry['floor'];task.report((i,len(entries),'正在重建 '+floor_label(floor)))
                dest=self.work/('rebuild_'+uuid.uuid4().hex)/floor
                try:
                    template_path=Path(entry['template_file']);clean=read_image(template_path);options=self.corrections.get(floor,{})
                    result=reconstruct(clean,self.original,point_pairs=options.get('points'),threshold=options.get('threshold',22),margin=options.get('margin',90),include_mask=options.get('include'),exclude_mask=options.get('exclude'))
                    task.check();export_result(result,clean,template_path,self.source_path,dest,dict(mode=candidate['mode'],map_id=candidate['map_id'],floor=floor))
                    jobs.append(dict(floor=floor,status='needs_visual_review',output=str(dest)))
                except Cancelled:raise
                except Exception as exc:jobs.append(dict(floor=floor,status='failed',error=str(exc)))
                atomic_json(self.work/'last_jobs.json',jobs);task.report((i+1,len(entries),'已处理 '+floor_label(floor)))
            return jobs
        def done(jobs):
            if only is None:self.jobs=jobs;self.reviewed=set();self.skipped=set()
            else:
                self.jobs=[jobs[0] if j['floor']==only else j for j in self.jobs];self.reviewed.discard(only);self.skipped.discard(only)
            self.current=0 if only is None else next(i for i,j in enumerate(self.jobs) if j['floor']==only);self.show_review()
        self.task('正在重建路线',run,done)
    def show_review(self):
        self.persist_draft()
        self.clear('核对重建效果','检查路线、文字、水印及墙边残留，每层核对后再保存。',2)
        job=self.jobs[self.current];tabs=QHBoxLayout()
        for i,j in enumerate(self.jobs):tabs.addWidget(control(floor_label(j['floor']),lambda n=i:self.review_floor(n),icon='confirm' if j['floor'] in self.reviewed else None))
        self.body_layout.addLayout(tabs)
        if job['status']=='failed':
            row=QHBoxLayout();original=ImageCanvas();original.set_image(self.original);row.addWidget(original,1);card,col=panel(padding=24,gap=16);col.addWidget(dialog_icon('warning',40));col.addWidget(text('这一层需要再确认','sectionTitle'));col.addWidget(text('其它已完成楼层会保留。可重试、手动对齐，或跳过此层。','secondary',True));col.addWidget(text(job['error'],'muted',True));col.addStretch();row.addWidget(card,1);self.body_layout.addLayout(row,1);self.footer.addWidget(control('手动对齐',self.manual_align,'locate'));self.footer.addWidget(control('重试本层',lambda:self.start_rebuild(job['floor'])))
            self.footer.addWidget(control('跳过本层',self.skip_floor));self.footer.addWidget(control('继续核对 / 保存',self.advance_review));return
        p=Path(job['output']);row=QHBoxLayout()
        self.review_left=ImageCanvas();self.review_right=ImageCanvas();self.review_left.set_image(read_image(p/'aligned_source.png'));self.review_right.set_image(read_image(p/'rebuilt.png'));self.review_left.view_changed.connect(self.review_right.sync);self.review_right.view_changed.connect(self.review_left.sync)
        for title,canvas in [('原路线 · '+floor_label(job['floor']),self.review_left),('重建后 · '+floor_label(job['floor']),self.review_right)]:
            card,col=panel(padding=12,gap=8);col.addWidget(text(title,'secondary'));col.addWidget(canvas,1);row.addWidget(card,1)
        self.body_layout.addLayout(row,1);self.footer.addWidget(control('位置不对？手动对齐',self.manual_align,'locate'));self.footer.addWidget(control('调整路线提取',self.adjust,'display'));self.footer.addStretch();self.footer.addWidget(control('确认本层，继续',self.confirm_floor,'confirm',True))
        self.message('滚轮缩放、拖动查看，两侧同步。水印和原图纹理可能需要手动清除。')
    def review_floor(self,index):self.current=index;self.show_review()
    def confirm_floor(self):self.reviewed.add(self.jobs[self.current]['floor']);self.advance_review()
    def skip_floor(self):self.jobs[self.current]['skipped']=True;self.skipped.add(self.jobs[self.current]['floor']);self.advance_review()
    def advance_review(self):
        pending=[i for i,j in enumerate(self.jobs) if j['floor'] not in self.reviewed and j['floor'] not in self.skipped]
        if pending:self.current=pending[0];self.show_review()
        elif self.reviewed:self.show_save()
        else:self.show_pairing();self.message('所有楼层均已跳过，请重新选择或更换原图。')
    def manual_align(self):
        job=self.jobs[self.current];entry=next(e for e in self.candidate['floors'] if e['floor']==job['floor']);clean=read_image(Path(entry['template_file']))
        self.clear('点选同一墙角，修正对齐','先点左侧底图墙角，再点右侧原图中同一墙角。至少 4 组，尽量分散。',2)
        status=text('等待第 1 组 · 请先点左侧底图','secondary');self.body_layout.addWidget(status);row=QHBoxLayout();a=ImageCanvas();b=ImageCanvas();a.point_pick=b.point_pick=True;a.set_image(clean);b.set_image(self.original)
        for title,canvas in [('干净模板底图',a),('导入原图',b)]:
            card,col=panel(padding=12,gap=8);col.addWidget(text(title,'sectionTitle'));col.addWidget(canvas,1);row.addWidget(card,1)
        self.body_layout.addLayout(row,1)
        def update():
            status.setText('已配对 '+str(len(b.points))+' 组 · '+('请点右侧同一墙角' if len(a.points)>len(b.points) else '可继续添加，或完成后生成预览'));a.update();b.update();generate.setEnabled(len(b.points)>=4 and len(a.points)==len(b.points))
        def click(side,point):
            if side==0 and len(a.points)==len(b.points):a.points.append(point)
            elif side==1 and len(a.points)==len(b.points)+1:b.points.append(point)
            update()
        a.clicked.connect(lambda p:click(0,p));b.clicked.connect(lambda p:click(1,p))
        def undo():
            if len(a.points)>len(b.points):a.points.pop()
            elif b.points:a.points.pop();b.points.pop()
            update()
        def accept():
            self.corrections.setdefault(job['floor'],{})['points']={'template':list(a.points),'route':list(b.points)};self.start_rebuild(job['floor'])
        self.footer.addWidget(control('取消，返回核对',self.show_review,'back'));self.footer.addWidget(control('撤销上一组',undo));self.footer.addStretch();generate=control('重新生成预览',accept,'confirm',True);generate.setEnabled(False);self.footer.addWidget(generate);self.message('滚轮缩放；按住空格拖动平移。平移时不会添加对应点。')

    def adjust(self):
        job=self.jobs[self.current];options=self.corrections.get(job['floor'],{});p=Path(job['output'])
        self.clear('调整路线提取','让淡线更清楚，也可以手动清除水印和多余标注。',2)
        row=QHBoxLayout();preview,col=panel(padding=12,gap=12);col.addWidget(text('重建预览','sectionTitle'));canvas=ImageCanvas();canvas.set_image(read_image(p/'rebuilt.png'));col.addWidget(canvas,1)
        tabs=QHBoxLayout();toggles={}
        def preview_kind(kind):
            view=(canvas.zoom,QPointF(canvas.pan));mask=canvas.mask
            if kind=='route':array=cv2.imdecode(np.fromfile(p/'route_layer.png',np.uint8),cv2.IMREAD_UNCHANGED)
            else:array=read_image(p/'rebuilt.png')
            canvas.set_image(array);canvas.mask=mask;canvas.sync(view)
            for key,button in toggles.items():select(button,key==kind)
        for key,label in [('rebuilt','重建预览'),('route','仅看路线')]:toggles[key]=control(label,lambda k=key:preview_kind(k));tabs.addWidget(toggles[key])
        select(toggles['rebuilt'],True);col.addLayout(tabs);col.addWidget(control('适应窗口',canvas.reset_view));row.addWidget(preview,1)
        drawer,col=panel(padding=20,gap=14);drawer.setFixedWidth(300);col.addWidget(text('路线提取','sectionTitle'));col.addWidget(text('淡色路线保留','secondary'));slider=QSlider(Qt.Orientation.Horizontal);slider.setRange(6,80);slider.setValue(86-int(options.get('threshold',22)));col.addWidget(slider);labels=QHBoxLayout();labels.addWidget(text('更干净','muted'));labels.addStretch();labels.addWidget(text('保留更多','muted'));col.addLayout(labels)
        col.addWidget(text('地图外标注范围','secondary'));margin=QComboBox()
        for label,value in [('紧凑',30),('适中（推荐）',90),('宽松',180)]:margin.addItem(label,value)
        value=int(options.get('margin',90));index=margin.findData(value)
        if index<0:margin.addItem(str(value)+' 像素',value);index=margin.count()-1
        margin.setCurrentIndex(index);col.addWidget(margin);col.addWidget(text('手动修正','secondary'));col.addWidget(text('选择画笔后在左侧涂抹；按住空格可平移。','muted',True))
        masks={k:options.get(k,np.zeros(canvas.array.shape[:2],np.uint8)).copy() for k in ('include','exclude')}
        buttons={}
        def brush(kind):
            canvas.brush=kind;canvas.mask=masks[kind];canvas.update()
            for key,button in buttons.items():select(button,key==kind)
        for kind,label in [('include','＋ 保留路线'),('exclude','－ 清除内容')]:buttons[kind]=control(label,lambda k=kind:brush(k));col.addWidget(buttons[kind])
        col.addWidget(control('撤销上一笔',canvas.undo));col.addStretch();col.addWidget(text('重新生成后，请再次核对本层。取消不会修改当前结果。','muted',True));row.addWidget(drawer);self.body_layout.addLayout(row,1)
        def accept():
            self.corrections.setdefault(job['floor'],{}).update(threshold=86-slider.value(),margin=margin.currentData(),**masks);self.start_rebuild(job['floor'])
        self.footer.addWidget(control('取消调整',self.show_review,'back'));self.footer.addStretch();self.footer.addWidget(control('重新生成预览',accept,'confirm',True))

    def _show_save_new(self):
        try:self.persist_draft()
        except Exception as exc:self.problem('草稿尚未保存成功','重建结果仍保留，请检查磁盘空间后重试。',exc,retry=self.show_save);return
        dialog=self.dialog('保存这条路线','folder',540)
        dialog.paragraph(MODES[self.candidate['mode']]+' '+self.candidate['map_id']+'号 · '+' / '.join(floor_label(f) for f in sorted(self.reviewed)))
        dialog.paragraph('路线名称','secondary');name=QLineEdit();name.setMaxLength(60);name.setMinimumHeight(48);name.setPlaceholderText('为你的路线取个名字');dialog.body.addWidget(name)
        sheet=QCheckBox('应用到小抄');ghost=QCheckBox('应用到虚像');sheet.setChecked(True);ghost.setChecked(True);row=QHBoxLayout();row.addWidget(sheet);row.addWidget(ghost);row.addStretch();dialog.body.addLayout(row)
        dialog.paragraph('只应用到当前地图。未导入或跳过的楼层继续使用内置版本。','muted')
        def save():
            try:record=save_route(self.root,name.text(),self.candidate['mode'],self.candidate['map_id'],self.source_path,self.jobs,self.reviewed,sheet=sheet.isChecked(),overlay=ghost.isChecked())
            except Exception as exc:
                if isinstance(exc,ValueError):dialog.set_error(str(exc))
                else:dialog.set_failure('尚未保存成功，名称与预览仍保留。请检查磁盘空间后重试。',exc)
                return
            # Library commit succeeded: never repeat it on a secondary metadata failure.
            dialog.accept();self.mode=self.candidate['mode'];warning=''
            try:
                self.remember_mode()
                if self.work and (self.work/'draft.json').exists():
                    draft=json.loads((self.work/'draft.json').read_text(encoding='utf-8'));draft['completed']=True;atomic_json(self.work/'draft.json',draft)
            except Exception as exc:warning=str(exc)
            self.work=None;self.refresh_backend();self.show_library();self.toast('路线已保存',record['name'])
            if warning:self.problem('路线已保存，草稿状态未能更新','路线库中已保存成功，无需重复保存。原草稿可能仍会出现在恢复列表中。',warning)
        dialog.buttons('返回核对','保存并应用',save);dialog.confirm_button.setEnabled(False)
        name.textChanged.connect(lambda value:dialog.confirm_button.setEnabled(bool(value.strip())));dialog.initial_focus=name;dialog.exec()
