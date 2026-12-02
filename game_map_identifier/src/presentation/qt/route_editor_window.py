"""Template-coordinate route editor, using the approved workshop surfaces."""
from pathlib import Path
import uuid
import json
import numpy as np
from PySide6.QtCore import Qt,QPointF,QRectF,QSize,Signal,QTimer
from PySide6.QtGui import QPainter,QPen,QColor,QIcon,QPolygonF,QKeySequence,QShortcut,QTransform
from PySide6.QtWidgets import (QDialog,QWidget,QVBoxLayout,QHBoxLayout,QComboBox,QCheckBox,
    QSpinBox,QAbstractSpinBox,QLineEdit,QPlainTextEdit,QToolButton,QScrollArea,QSizeGrip,QApplication)
from ...route_editor import from_builtin,from_custom_route,load_draft
from ...route_reconstruction import template_catalog,MODES,read_image
from ...custom_routes import directory,library,save_route,plan_route_merge,merge_route_floors
from ...route_pairing import floor_label
from ...distribution import atomic_json
from .route_studio import ImageCanvas
from .workspace_widgets import text,control,panel,select,icon_label
from .dialogs import AppDialog,STYLE
from . import theme as t


class DrawingCanvas(ImageCanvas):
    changed=Signal();selected_changed=Signal(object);failure=Signal(str)
    def __init__(self,editor,parent=None):
        super().__init__(parent);self.editor=editor;self.tool='pen';self.selected=None
        self.stroke=[];self.move_start=None;self.move_end=None;self.node_index=None
        self.style=lambda:{};self.before_select=lambda:True;self.show_base=True;self.show_drawn=True;self.refresh()

    def refresh(self):
        zoom,pan=self.zoom,self.pan
        self.set_image(self.editor.render(show_base=self.show_base,show_drawn=self.show_drawn))
        self.zoom,self.pan=zoom,pan;self.update()

    def command(self,callback):
        try:callback();self.refresh();self.changed.emit();return True
        except Exception as exc:self.failure.emit(str(exc));return False

    def selected_op(self):return next((o for o in self.editor.operations if o['id']==self.selected),None)

    def select_tool(self,tool):
        self.stroke=[];self.move_start=None;self.tool=tool;self.update()

    def mousePressEvent(self,event):
        self.setFocus();point=self.image_point(event.position())
        if self.space_down or self.tool=='pan' or event.button()==Qt.MouseButton.MiddleButton:
            self.drag=event.position();return
        if event.button()!=Qt.MouseButton.LeftButton or point is None:return
        if not self.show_drawn and self.tool!='pan':
            self.failure.emit('请先显示“我的笔画与文本”图层再编辑');return
        if self.tool=='select':
            if not self.before_select():return
            scale,_=self.transform_info();op=self.selected_op();self.node_index=None
            if op and op['kind'] in ('path','arrow'):
                dist=np.linalg.norm(np.asarray(op['points'])-point,axis=1);idx=int(dist.argmin())
                if dist[idx]<10/scale:self.node_index=idx
            if self.node_index is None:self.selected=self.editor.hit_test(point,tolerance=min(80,8/scale))
            self.move_start=self.move_end=point;self.selected_changed.emit(self.selected);self.update();return
        if self.tool in ('marker','text'):
            style=self.style();kind=self.tool
            self.command(lambda:self._add(kind,[point],style));return
        if self.tool=='polyline':self.stroke.append(point);self.update();return
        self.stroke=[point];self.update()

    def _add(self,kind,points,style):
        self.selected=self.editor.add(kind,points,**style);self.selected_changed.emit(self.selected)

    def mouseMoveEvent(self,event):
        if self.drag is not None:
            self.pan+=event.position()-self.drag;self.drag=event.position();self.update();return
        p=self.image_point(event.position())
        if p is None:return
        if self.tool=='select' and self.move_start and event.buttons() & Qt.MouseButton.LeftButton:
            self.move_end=p;self.update()
        elif self.stroke and self.tool in ('pen','erase','arrow') and event.buttons() & Qt.MouseButton.LeftButton:
            if self.tool=='arrow':self.stroke=self.stroke[:1]+[p]
            elif np.linalg.norm(np.array(p)-self.stroke[-1])>=2:self.stroke.append(p)
            self.update()

    def mouseReleaseEvent(self,event):
        if self.drag is not None:self.drag=None;return
        if self.tool=='select' and self.move_start and self.selected:
            start,end=self.move_start,self.move_end;self.move_start=None
            if start!=end:
                if self.node_index is not None:
                    op=self.selected_op();points=op['points'];points[self.node_index]=list(end)
                    self.command(lambda:self.editor.update(self.selected,points=points))
                else:self.command(lambda:self.editor.move(self.selected,end[0]-start[0],end[1]-start[1]))
            self.update();return
        if self.tool in ('pen','erase','arrow'):self.finish_stroke()

    def finish_stroke(self):
        points=self.stroke;self.stroke=[]
        if not points:return
        kind={'pen':'path','polyline':'path'}.get(self.tool,self.tool)
        self.command(lambda:self._add(kind,points,self.style()))

    def mouseDoubleClickEvent(self,event):
        if self.tool=='polyline':self.finish_stroke()
        elif self.tool=='select':
            op=self.selected_op()
            if op and op['kind']=='text':self.selected_changed.emit(self.selected)

    def keyPressEvent(self,event):
        if event.key()==Qt.Key.Key_Escape:
            self.stroke=[];self.move_start=None;self.update();return
        if event.key() in (Qt.Key.Key_Return,Qt.Key.Key_Enter) and self.tool=='polyline':self.finish_stroke();return
        if event.key()==Qt.Key.Key_Delete and self.selected:self.command(lambda:self.editor.delete(self.selected));self.selected=None;return
        super().keyPressEvent(event)

    def paintEvent(self,event):
        super().paintEvent(event);scale,origin=self.transform_info()
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing);p.translate(origin);p.scale(scale,scale)
        p.setPen(QPen(QColor(t.ACCENT),2/scale));p.setBrush(Qt.BrushStyle.NoBrush)
        if self.stroke:
            p.setPen(QPen(QColor(self.style().get('color',t.ACCENT)),max(1,self.style().get('width',8))))
            p.drawPolyline(QPolygonF([QPointF(*v) for v in self.stroke]))
        op=self.selected_op() if self.show_drawn else None
        if op:
            points=np.array(op['points'])
            if self.move_start and self.move_end:
                if self.node_index is not None:points[self.node_index]=self.move_end
                else:points+=np.array(self.move_end)-self.move_start
            p.setPen(QPen(QColor(t.ACCENT),2/scale))
            if op['kind']=='text':
                from ...route_editor import _text_metrics
                l,top,r,b=_text_metrics(op['text'],op['font_size']);x,y=points[0];p.drawRect(QRectF(float(x),float(y),float(r-l),float(b-top)))
            else:
                p.drawPolyline(QPolygonF([QPointF(*v) for v in points]))
                for x,y in points:p.drawEllipse(QPointF(x,y),4/scale,4/scale)


class RouteEditorWindow(QDialog):
    def __init__(self,studio,editor,draft_folder=None):
        super().__init__(studio);self.studio=studio;self.editor=editor;self.dirty=False;self._allow_close=False
        self.draft_folder=draft_folder or directory(studio.root)/'editor_drafts'/uuid.uuid4().hex
        self.setWindowFlags(Qt.WindowType.Dialog|Qt.WindowType.FramelessWindowHint)
        self.setWindowModality(Qt.WindowModality.ApplicationModal);self.setObjectName('canvas')
        self.setStyleSheet(STYLE+f'QSpinBox {{background:{t.SURFACE_RAISED};color:{t.TEXT};border:1px solid {t.STROKE};border-radius:6px;padding:6px 10px;min-height:24px;}} QSpinBox:focus {{border-color:{t.ACCENT};}}')
        self.resize(1120,840);self.setMinimumSize(960,700);self.setWindowTitle('路线画布')
        col=QVBoxLayout(self);col.setContentsMargins(20,20,20,16);col.setSpacing(14)
        top=QHBoxLayout();top.addWidget(control('路线工坊',self.reject,'back'))
        title=QVBoxLayout();title.addWidget(text('修改现有路线' if editor.origin['kind']!='clean_template' else '在底图上绘制路线','pageTitle'));self.status=text('编辑副本 · 底图始终锁定','muted');title.addWidget(self.status);top.addLayout(title,1)
        top.addWidget(control('保存草稿',self.save_draft,'save'));top.addWidget(control('预览与保存',self.preview,primary=True));col.addLayout(top)
        bar=QHBoxLayout();bar.addWidget(icon_label('phosphorosis-color' if editor.mode.startswith('phosphorosis') else 'misfortune-color',28));bar.addWidget(text(MODES[editor.mode]+' '+editor.number+'号','sectionTitle'))
        self.floor_box=QComboBox()
        for number,floor in template_catalog(editor.root,editor.mode):
            if number==editor.number:self.floor_box.addItem(floor_label(floor),floor)
        self.floor_box.setCurrentIndex(self.floor_box.findData(editor.floor));self.floor_box.currentIndexChanged.connect(self.switch_floor);bar.addWidget(self.floor_box)
        bar.addStretch();self.undo_button=control('撤销',lambda:self.history(False),'reset');self.redo_button=control('重做',lambda:self.history(True),'reset');bar.addWidget(self.undo_button);bar.addWidget(self.redo_button)
        self.redo_button.setIcon(QIcon(self.redo_button.icon().pixmap(32,32).transformed(QTransform().scale(-1,1))))
        self.clean=QCheckBox('仅看底图');self.clean.toggled.connect(self.visibility);bar.addWidget(self.clean);col.addLayout(bar)
        work=QHBoxLayout();work.setSpacing(12)
        tools,toolcol=panel(padding=8,gap=4);tools.setFixedWidth(64);self.tools={}
        for key,label in [('select','选择'),('pen','画笔'),('polyline','折线'),('arrow','箭头'),('erase','擦除'),('marker','序号'),('text','文本'),('pan','平移'),('delete','删除')]:
            b=QToolButton();b.setText(label);b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon);b.setIcon(QIcon(str(t.ASSETS/'editor'/(key+'.svg'))));b.setIconSize(QSize(22,22));b.setFixedSize(48,52);b.setStyleSheet('QToolButton {padding:0;font-size:11px;}');b.setToolTip(label);b.clicked.connect(lambda _=False,k=key:self.choose_tool(k));toolcol.addWidget(b);self.tools[key]=b
        toolcol.addStretch();work.addWidget(tools)
        canvasbox,canvascol=panel(padding=8,gap=8);self.canvas=DrawingCanvas(editor);self.canvas.style=self.style_values;self.canvas.before_select=self.commit_properties
        self.canvas.changed.connect(self.on_changed);self.canvas.failure.connect(self.failure);self.canvas.selected_changed.connect(self.selected_changed);canvascol.addWidget(self.canvas,1)
        zoom=QHBoxLayout();zoom.addStretch();zoom.addWidget(control('−',lambda:self.zoom(.8)));zoom.addWidget(control('适应画布',self.canvas.reset_view));zoom.addWidget(control('+',lambda:self.zoom(1.25)));zoom.addStretch();canvascol.addLayout(zoom);work.addWidget(canvasbox,1)
        props,pc=panel(padding=16,gap=10);props.setFixedWidth(270)
        self.tool_title=text('绘制路线','sectionTitle');pc.addWidget(self.tool_title)
        palette=QHBoxLayout()
        for color in ['#F3D779','#B6DDC8','#91C6FF','#EDA4BF','#F0F3ED']:
            b=control('',lambda c=color:self.color.setText(c));b.setFixedSize(30,30);b.setStyleSheet('background:'+color+';border-radius:15px;min-height:0;padding:0');palette.addWidget(b)
        pc.addLayout(palette);self.color=QLineEdit('#F3D779');self.color.setPlaceholderText('#RRGGBB');self.color.setMaxLength(7);pc.addWidget(self.color)
        row=QHBoxLayout();self.width_spin=self.spin(pc,row,'线宽',1,80,8);self.opacity_spin=self.spin(pc,row,'不透明度 %',0,100,100);pc.addLayout(row)
        self.text_edit=QPlainTextEdit();self.text_edit.setPlaceholderText('输入文本，点击画布放置\nCtrl+Enter 完成修改');self.text_edit.setFixedHeight(100);pc.addWidget(self.text_edit)
        row=QHBoxLayout();self.font_spin=self.spin(pc,row,'字号',8,144,48);self.number_spin=self.spin(pc,row,'序号',1,99,1);pc.addLayout(row)
        self.erase_target=QComboBox()
        for name,key in [('擦除原有路线','base'),('擦除我的笔画与文本','drawn'),('擦除全部路线','all')]:self.erase_target.addItem(name,key)
        pc.addWidget(self.erase_target);self.apply_button=control('应用到所选对象',self.apply_properties);pc.addWidget(self.apply_button)
        self.hint=text('按住绘制；折线逐点点击，双击完成。Esc 取消未完成笔画。','muted',True);pc.addWidget(self.hint)
        pc.addWidget(text('图层','sectionTitle'));self.drawn=QCheckBox('我的笔画与文本');self.drawn.setChecked(True);self.base=QCheckBox('原有路线 · 可擦除');self.base.setChecked(True)
        for c in (self.drawn,self.base):c.toggled.connect(self.visibility);pc.addWidget(c)
        locked=QHBoxLayout();lock_icon=icon_label('layers',18);lock_icon.setPixmap(QIcon(str(t.ASSETS/'editor/lock.svg')).pixmap(QSize(18,18)));locked.addWidget(lock_icon);locked.addWidget(text('干净底图 · 已锁定','muted'));pc.addLayout(locked);pc.addStretch()
        area=QScrollArea();area.setWidgetResizable(True);area.setWidget(props);area.setFixedWidth(278);area.setFrameShape(QScrollArea.Shape.NoFrame);work.addWidget(area);col.addLayout(work,1)
        foot=QHBoxLayout();self.feedback=text('空格拖动平移 · Ctrl+Z 撤销 · Ctrl+Shift+Z 重做','muted',True);foot.addWidget(self.feedback,1);foot.addWidget(QSizeGrip(self));col.addLayout(foot)
        self.shortcuts=[]
        for seq,fn in [('Ctrl+Z',lambda:self.history(False)),('Ctrl+Shift+Z',lambda:self.history(True)),('Ctrl+Return',self.apply_properties),('Ctrl+S',self.save_draft)]:
            s=QShortcut(QKeySequence(seq),self);s.activated.connect(fn);self.shortcuts.append(s)
        self._property_snapshot=None;self.choose_tool('pen');self.update_history()

    def spin(self,parent,row,title,lo,hi,value):
        c=QVBoxLayout();c.addWidget(text(title,'muted'));s=QSpinBox();s.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons);s.setRange(lo,hi);s.setValue(value);s.setToolTip('输入数值，或使用上下方向键调整');c.addWidget(s);row.addLayout(c);return s
    def style_values(self):return dict(color=self.color.text(),width=self.width_spin.value(),opacity=self.opacity_spin.value()/100,
        text=self.text_edit.toPlainText(),font_size=self.font_spin.value(),label=self.number_spin.value(),target=self.erase_target.currentData())
    def choose_tool(self,key):
        if not self.commit_properties():return
        if key=='delete':
            if self.canvas.selected:self.canvas.command(lambda:self.editor.delete(self.canvas.selected));self.canvas.selected=None
            return
        if key!='select':self.canvas.selected=None;self._property_snapshot=None
        self.canvas.select_tool(key)
        for k,b in self.tools.items():select(b,k==key)
        self.tool_title.setText({'select':'调整节点与属性','pen':'绘制路线','polyline':'绘制折线路线','arrow':'绘制箭头','erase':'按图层擦除','marker':'添加序号','text':'文本标注','pan':'平移画布'}[key])
        self.text_edit.setVisible(key in ('text','select'));self.erase_target.setVisible(key=='erase')
        self.canvas.setFocus()
    def zoom(self,factor):self.canvas.zoom=max(.25,min(12,self.canvas.zoom*factor));self.canvas.update()
    def failure(self,message):self.feedback.setText(str(message))
    def on_changed(self):self.dirty=True;self.status.setText('尚未保存 · 正在编辑副本');self.update_history()
    def update_history(self):self.undo_button.setEnabled(self.editor.can_undo);self.redo_button.setEnabled(self.editor.can_redo)
    def history(self,redo):
        focus=QApplication.focusWidget()
        if isinstance(focus,(QPlainTextEdit,QLineEdit)):
            focus.redo() if redo else focus.undo();return
        if (self.editor.redo() if redo else self.editor.undo()):self.canvas.refresh();self.selected_changed(None);self.on_changed()
    def selected_changed(self,_):
        op=self.canvas.selected_op()
        if not op:self._property_snapshot=None;return
        self.color.setText(op.get('color',self.color.text()));self.width_spin.setValue(round(op['width']));self.opacity_spin.setValue(round(op['opacity']*100))
        if op['kind']=='text':self.text_edit.setPlainText(op['text']);self.font_spin.setValue(op['font_size']);self.text_edit.show()
        if op['kind']=='marker':self.number_spin.setValue(op['label'])
        if op['kind']=='erase':self.erase_target.setCurrentIndex(self.erase_target.findData(op['target']))
        self._property_snapshot=(op['id'],self.property_values(op))
    def property_values(self,op):
        style=self.style_values();keys={'width','opacity'}|({'target'} if op['kind']=='erase' else {'color'})
        if op['kind']=='text':keys|={'text','font_size'}
        if op['kind']=='marker':keys.add('label')
        return {k:style[k] for k in keys}
    def has_pending_properties(self):
        op=self.canvas.selected_op();snapshot=getattr(self,'_property_snapshot',None)
        return bool(op and snapshot and snapshot[0]==op['id'] and snapshot[1]!=self.property_values(op))
    def commit_properties(self):
        return self.apply_properties() if self.has_pending_properties() else True
    def apply_properties(self):
        op=self.canvas.selected_op()
        if not op:self.failure('请先选择一个笔画或文本');return False
        values=self.property_values(op)
        ok=self.canvas.command(lambda:self.editor.update(op['id'],**values))
        if ok:self._property_snapshot=(op['id'],values)
        return ok
    def visibility(self):
        self.canvas.show_base=self.base.isChecked() and not self.clean.isChecked();self.canvas.show_drawn=self.drawn.isChecked() and not self.clean.isChecked();self.canvas.refresh()
    def save_draft(self):
        if not self.commit_properties():return False
        try:self.editor.save_draft(self.draft_folder)
        except Exception as exc:self.failure('草稿未保存：'+str(exc));return False
        self.dirty=False;self.status.setText('草稿已保存在本机');return True
    def confirm_leave(self):
        if not self.dirty and not self.canvas.stroke and not self.has_pending_properties():return True
        d=AppDialog(self,'保留这次编辑？','folder',540);d.paragraph('保存草稿后可继续修改；尚未完成的笔画不会写入。')
        d.buttons('继续编辑','保存草稿并离开',lambda:d.accept() if self.save_draft() else d.set_error('草稿未保存，请检查后重试。'))
        discard=control('放弃未保存修改',lambda:d.done(2));d.actions.insertWidget(0,discard)
        return d.exec()!=QDialog.DialogCode.Rejected
    def reject(self):
        if self._allow_close or self.confirm_leave():self._allow_close=True;super().reject()
    def closeEvent(self,event):
        if self._allow_close or self.confirm_leave():self._allow_close=True;event.accept()
        else:event.ignore()
    def switch_floor(self):
        floor=self.floor_box.currentData()
        if floor==self.editor.floor:return
        if not self.confirm_leave():
            self.floor_box.blockSignals(True);self.floor_box.setCurrentIndex(self.floor_box.findData(self.editor.floor));self.floor_box.blockSignals(False);return
        try:
            origin=self.editor.origin;rid=origin.get('route_id')
            record=next((r for r in library(self.editor.root)['routes'] if r['id']==rid),None)
            editor=from_custom_route(self.editor.root,rid,floor) if record and floor in record['floors'] else from_builtin(self.editor.root,self.editor.mode,self.editor.number,floor,origin.get('source','clean_template'))
        except Exception as exc:
            self.failure(str(exc));self.floor_box.blockSignals(True);self.floor_box.setCurrentIndex(self.floor_box.findData(self.editor.floor));self.floor_box.blockSignals(False);return
        self.editor=editor;self.canvas.editor=editor;self.canvas.selected=None;self.canvas.stroke=[];self.canvas.refresh();self.draft_folder=directory(editor.root)/'editor_drafts'/uuid.uuid4().hex;self.dirty=False;self.update_history();self.status.setText('已切换到 '+floor_label(floor))
    def preview(self):
        if self.canvas.stroke:self.failure('请先完成或取消当前笔画，再预览保存');return
        if not self.commit_properties():return
        d=AppDialog(self,'核对修改后的路线','layers',940);row=QHBoxLayout()
        for title,image in [('编辑前',self.editor._template if self.editor.origin['kind']=='clean_template' else self._original()),('编辑后',self.editor.render())]:
            card,c=panel(padding=12);c.addWidget(text(title,'sectionTitle'));v=ImageCanvas();v.set_image(image);v.setMinimumHeight(310);c.addWidget(v);row.addWidget(card,1)
        d.body.addLayout(row);d.paragraph('预览导出完整图层。仅保存当前楼层，其他楼层不受影响。')
        d.buttons('返回编辑','确认预览，保存',lambda:(d.accept(),self.save_route_dialog()));d.exec()
    def _original(self):
        a=self.editor._base[...,3:4].astype(float)/255
        return np.rint(self.editor._template*(1-a)+self.editor._base[...,:3]*a).astype(np.uint8)
    def save_route_dialog(self):
        d=AppDialog(self,'保存我的路线','folder',580);e=self.editor
        d.paragraph(MODES[e.mode]+' '+e.number+'号 · '+floor_label(e.floor));targets=QComboBox();targets.addItem('另存为独立路线',None)
        records=[r for r in library(e.root)['routes'] if (r['mode'],r['map_id'])==(e.mode,e.number)]
        for r in records:targets.addItem('补充 / 替换到：'+r['name'],r['id'])
        d.body.addWidget(targets)
        base_name=e.origin.get('name','我的路线');suggestion=base_name;index=2
        existing={r['name'] for r in records}
        while suggestion in existing:suggestion=base_name[:50]+f' · {index}';index+=1
        name=QLineEdit(suggestion);name.setMaxLength(60);d.body.addWidget(name)
        sheet=QCheckBox('应用到小抄');overlay=QCheckBox('应用到虚像');row=QHBoxLayout();row.addWidget(sheet);row.addWidget(overlay);d.body.addLayout(row)
        d.paragraph('新版本可选择应用；补充已有路线时保留原来的应用选择。','muted')
        plan=[None]
        def target_changed():
            rid=targets.currentData();name.setEnabled(rid is None);sheet.setEnabled(rid is None);overlay.setEnabled(rid is None)
            try:
                plan[0]=plan_route_merge(e.root,rid,e.mode,e.number,{e.floor}) if rid else None
                if rid==e.origin.get('route_id') and plan[0]['revision']!=e.origin.get('route_revision'):
                    raise ValueError('原路线在编辑期间发生变化，请另存新版本，或返回路线库重新打开')
                d.set_error('')
            except Exception as exc:plan[0]=None;d.set_error(str(exc))
        targets.currentIndexChanged.connect(target_changed)
        def save():
            rid=targets.currentData();p=plan[0]
            if rid and not p:d.set_error('目标已变化，请重新选择目标或另存新版本');return
            if rid and e.floor in p['conflicts']:
                confirm=AppDialog(d,'仅替换当前楼层？','warning',520);confirm.paragraph(f'{floor_label(e.floor)} 将替换为本次编辑，其他楼层保留。');confirm.buttons('返回','替换当前楼层')
                if confirm.exec()!=QDialog.DialogCode.Accepted:return
            try:
                bundle=e.export(directory(e.root)/'editor_exports'/uuid.uuid4().hex)
                if rid:
                    record=merge_route_floors(e.root,rid,e.mode,e.number,bundle['source'],[bundle['job']],{e.floor},expected_revision=p['revision'],decisions={f:'replace' for f in p['conflicts']})
                else:record=save_route(e.root,name.text(),e.mode,e.number,bundle['source'],[bundle['job']],{e.floor},sheet=sheet.isChecked(),overlay=overlay.isChecked())
            except Exception as exc:d.set_failure('未保存成功，画布内容仍保留。',exc);return
            self.dirty=False;d.accept();self.status.setText('路线已保存');self.studio.refresh_backend();self.studio.show_library()
            try:atomic_json(self.draft_folder/'completed.json',{'completed':True})
            except OSError:pass
            self._allow_close=True;self.accept();self.studio.toast('路线已保存','可继续补充其他楼层或应用到小抄与虚像')
        d.buttons('返回编辑','保存路线',save);d.exec()


def choose_editor(studio,record=None):
    d=AppDialog(studio,'选择绘制起点','layers',620);d.paragraph('在干净底图上画路线，或修改现有路线的副本。')
    mode=QComboBox()
    for k,v in MODES.items():mode.addItem(v,k)
    mode.setCurrentIndex(mode.findData(record['mode'] if record else studio.mode));d.body.addWidget(mode)
    row=QHBoxLayout();number=QComboBox();floor=QComboBox();row.addWidget(number,1);row.addWidget(floor,1);d.body.addLayout(row)
    source=QComboBox();d.body.addWidget(source);preview=ImageCanvas();preview.setMinimumHeight(230);d.body.addWidget(preview)
    catalog=[{}]
    def show_source():
        key=source.currentData()
        if not key:return
        try:
            editor=from_custom_route(studio.root,key[7:],floor.currentData()) if key.startswith('custom:') else from_builtin(studio.root,mode.currentData(),number.currentText(),floor.currentData(),key)
            preview.set_image(editor.render());d.set_error('')
        except Exception as exc:preview.set_image(None);d.set_error('该路线不可用，请选择其他版本：'+str(exc))
    def floors():
        floor.blockSignals(True);floor.clear()
        for n,f in catalog[0]:
            if n==number.currentText():floor.addItem(floor_label(f),f)
        floor.blockSignals(False);sources()
    def sources():
        source.blockSignals(True);source.clear();source.addItem('干净模板底图','clean_template');source.addItem('凉哈皮路线','lianghapi')
        if mode.currentData().startswith('phosphorosis'):source.addItem('展十路线','zhanshi')
        else:source.addItem('展十 · 速刷','zhanshi_fast');source.addItem('展十 · 全棺','zhanshi_full_coffin')
        for r in library(studio.root)['routes']:
            if r['mode']==mode.currentData() and r['map_id']==number.currentText() and floor.currentData() in r['floors']:source.addItem('我的路线 · '+r['name'],'custom:'+r['id'])
        if record:
            idx=source.findData('custom:'+record['id'])
            if idx>=0:source.setCurrentIndex(idx)
        source.blockSignals(False);show_source()
    def numbers():
        try:catalog[0]=template_catalog(studio.root,mode.currentData())
        except Exception as exc:d.set_error(str(exc));return
        number.blockSignals(True);number.clear();number.addItems(sorted({n for n,f in catalog[0]}));number.blockSignals(False)
        if record:number.setCurrentText(record['map_id'])
        floors()
    source.currentIndexChanged.connect(show_source);number.currentTextChanged.connect(floors);floor.currentIndexChanged.connect(sources);mode.currentIndexChanged.connect(numbers);numbers()
    if record:mode.setEnabled(False);number.setEnabled(False)
    def start():
        try:
            key=source.currentData()
            editor=from_custom_route(studio.root,key[7:],floor.currentData()) if key.startswith('custom:') else from_builtin(studio.root,mode.currentData(),number.currentText(),floor.currentData(),key)
        except Exception as exc:d.set_failure('无法打开该版本，可选择干净底图或其他路线。',exc);return
        d.accept();studio.editor_page=RouteEditorWindow(studio,editor);studio.editor_page.exec()
    d.buttons('返回路线库','开始编辑',start);d.exec()
