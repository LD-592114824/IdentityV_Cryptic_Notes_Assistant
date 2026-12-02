"""User-facing settings pages, backed by SettingsAdapter.

Scale storage remains internal; its retired editor has no public navigation.
"""
from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

from PySide6.QtCore import Qt, QSize, QEvent, QTimer, QPointF
from PySide6.QtGui import QIcon, QKeySequence, QPainter, QColor
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QPushButton, QToolButton, QFrame, QScrollArea, QSizePolicy, QSizeGrip,
    QTreeWidget, QTreeWidgetItem, QHeaderView, QLineEdit, QRadioButton,
    QButtonGroup, QDialog, QApplication, QLayout, QBoxLayout, QComboBox,
)

from . import theme as t
from .main_window import TitleBar, label, rule
from .scale_preview import FloorPreview, TemplateViewer

MANIFEST = json.loads((t.ASSETS / 'settings' / 'manifest.json').read_text(encoding='utf-8'))
ASSET_SIZES={}
for filename in {name for slots in MANIFEST.values() for name in slots.values()}:
    root=ET.parse(t.ASSETS/'settings'/filename).getroot()
    ASSET_SIZES[filename]=QSize(round(float(root.attrib.get('width',18))),round(float(root.attrib.get('height',18))))
PAGES = {
    'hotkeys': ('自定义热键','为操作设置按键或鼠标侧键','13_2'),
    'map_key': ('游戏地图键','设置游戏地图开关键','13_36'),
    'cache': ('清理识别缓存','清理识别与定位调试缓存','13_104'),
    'route': ('路线图版本','困难与噩梦独立配置','13_138'),
}
MOUSE = [('left','鼠标左键'),('right','鼠标右键'),('middle','鼠标中键'),('x1','侧键 1'),('x2','侧键 2')]
ACTION_ICONS = ['动作图标：开始识别','动作图标：确认当前侧门结构','动作图标：切换同结构布局','动作图标：自动楼层定位']
SCALE_ASSET_SLOTS = {
    '13_70': dict(zip(('页面标题图标','难度分组图标','新增记录图标','保存 Scale 图标','删除记录图标','记录详情图标'),
                     ('current_img2.svg','current_img3.svg','current_img4.svg','current_imgScale1.svg','current_img5.svg','current_img6.svg'))),
    '18_79': dict(zip(('页面标题图标','难度分组图标','新增记录图标','保存 Scale 图标','删除记录图标','记录详情图标'),
                     ('new_img1.svg','new_img2.svg','new_img3.svg','new_imgScale.svg','new_img4.svg','new_img5.svg'))),
}


def repolish(widget):
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def asset(frame, slot):
    if slot in SCALE_ASSET_SLOTS.get(frame,{}):return QIcon(str(t.ASSETS/'scale'/SCALE_ASSET_SLOTS[frame][slot]))
    return QIcon(str(t.ASSETS / 'settings' / MANIFEST[frame][slot]))


def icon_label(frame, slot, size=18):
    widget=QLabel()
    widget.setFixedSize(size,size)
    widget.setPixmap(asset(frame,slot).pixmap(QSize(size,size)))
    widget.setProperty('figmaSlot',slot)
    return widget


def heading_row(frame,slot,text,role='sectionTitle',size=18):
    widget=QWidget()
    row=QHBoxLayout(widget)
    row.setContentsMargins(0,0,0,0)
    row.setSpacing(10)
    row.addWidget(icon_label(frame,slot,size))
    row.addWidget(label(text,role))
    row.addStretch()
    return widget


def button(frame,slot,text,callback,role=None,width=None,height=43):
    widget=QPushButton(text)
    widget.setIcon(asset(frame,slot))
    widget.setIconSize(ASSET_SIZES[MANIFEST[frame][slot]])
    widget.setProperty('figmaSlot',slot)
    if role:widget.setProperty('role',role)
    if width:widget.setFixedWidth(width)
    widget.setFixedHeight(height)
    widget.clicked.connect(callback)
    return widget


def binding_name(binding):
    if binding.startswith('mouse:'):
        return dict(MOUSE).get(binding[6:],binding)
    if binding.startswith('key:'):
        return binding.split(':',2)[-1]
    return binding


def key_binding(event, map_key=False):
    """Use Windows virtual keys, preserving the existing single-key format."""
    vk=int(event.nativeVirtualKey())
    key=event.key()
    names={Qt.Key.Key_Return:'Return',Qt.Key.Key_Enter:'Return',Qt.Key.Key_Space:'space',
        Qt.Key.Key_Tab:'Tab',Qt.Key.Key_Backspace:'BackSpace',Qt.Key.Key_Delete:'Delete',
        Qt.Key.Key_Escape:'Escape',Qt.Key.Key_Left:'Left',Qt.Key.Key_Right:'Right',
        Qt.Key.Key_Up:'Up',Qt.Key.Key_Down:'Down',Qt.Key.Key_Home:'Home',Qt.Key.Key_End:'End',
        Qt.Key.Key_PageUp:'Prior',Qt.Key.Key_PageDown:'Next',Qt.Key.Key_Insert:'Insert',
        Qt.Key.Key_Shift:'Shift_L',Qt.Key.Key_Control:'Control_L',Qt.Key.Key_Alt:'Alt_L'}
    name=names.get(key) or QKeySequence(key).toString()
    if not vk:
        fallback={Qt.Key.Key_Return:13,Qt.Key.Key_Enter:13,Qt.Key.Key_Space:32,Qt.Key.Key_Escape:27,
                  Qt.Key.Key_Tab:9,Qt.Key.Key_Backspace:8,Qt.Key.Key_Delete:46}
        vk=fallback.get(key, key if 0x30<=key<=0x5A else 0x70+key-Qt.Key.Key_F1 if Qt.Key.Key_F1<=key<=Qt.Key.Key_F24 else 0)
    if not 1<=vk<=255 or not name:
        raise ValueError('无法识别该按键，请使用键盘单键')
    return f'key:{vk}:{name.replace(":", " ")}'


class RouteButton(QPushButton):
    """Figma's downloaded ring plus the separate 7px selected-dot layer."""
    def paintEvent(self,event):
        super().paintEvent(event)
        if self.property('selected'):
            painter=QPainter(self);painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen);painter.setBrush(QColor(t.ACCENT))
            painter.drawEllipse(QPointF(18.5,self.height()/2),3.5,3.5)


class ConfirmationDialog(QDialog):
    def __init__(self,parent,title,message,detail,confirm_text='确认清理',frame='18_174',slot='确认清理图标'):
        super().__init__(parent)
        self.setObjectName('confirmationDialog')
        self.setWindowFlags(Qt.WindowType.Dialog|Qt.WindowType.FramelessWindowHint)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setMinimumWidth(470)
        self.setStyleSheet(t.QSS)
        self.scrim=QWidget(parent)
        self.scrim.setStyleSheet('background:rgba(0,0,0,150);')
        self.scrim.setGeometry(parent.rect())
        self.scrim.show();self.scrim.raise_()
        self.finished.connect(self.scrim.deleteLater)
        col=QVBoxLayout(self)
        col.setContentsMargins(24,24,24,22)
        col.setSpacing(18)
        # The Figma dialog warning icon is fetched from its exact design slot.
        warning_slot=next((s for s in MANIFEST[frame] if '警告' in s or '确认标题' in s),None)
        col.addWidget(heading_row(frame,warning_slot,title) if warning_slot else label(title,'sectionTitle'))
        text=label(message,'settingsHint');text.setWordWrap(True);col.addWidget(text)
        text=label(detail,'settingsHint');text.setWordWrap(True);col.addWidget(text)
        col.addSpacing(8);col.addWidget(rule())
        row=QHBoxLayout();row.addStretch()
        cancel=QPushButton('取消');cancel.setFixedSize(114,42);cancel.clicked.connect(self.reject);row.addWidget(cancel)
        if slot not in MANIFEST[frame]:slot=next(s for s in MANIFEST[frame] if '删除' in s or '清理' in s)
        confirm=button(frame,slot,confirm_text,self.accept,'destructive',142,42)
        row.addWidget(confirm);col.addLayout(row)


class SettingsWindow(QMainWindow):
    def __init__(self,parent,commands):
        super().__init__(parent,Qt.WindowType.Window|Qt.WindowType.FramelessWindowHint)
        self.commands=commands
        self.setWindowTitle('设置 · 地图识别与对齐')
        self.setMinimumSize(900,640)
        self.resize(1120,760)
        self.setStyleSheet(t.QSS)
        self.page='hotkeys';self.data=None;self.request_id=0;self.pending={}
        self.hotkey_draft={};self.map_draft='right';self.capture=None
        self.scale_profile='nightmare';self.selected_record=None
        self.scale_catalog=None;self.scale_preview_data=None;self.scale_viewer=None
        self._scale_snapshot_request=None;self._catalog_request=None;self._preview_request=None
        self._scale_write_request=None;self._preview_floor=None
        self._validation_pending=False;self._busy=False
        self.cache={'count':None,'bytes':None}
        self._build_shell()
        QApplication.instance().installEventFilter(self)

    def _build_shell(self):
        root=QWidget();root.setObjectName('canvas');self.setCentralWidget(root)
        outer=QVBoxLayout(root);outer.setContentsMargins(0,0,0,0);outer.setSpacing(0)
        title=TitleBar(self,'设置 · 地图识别与对齐',False);title.setFixedHeight(40)
        outer.addWidget(title);outer.addWidget(rule())
        body=QHBoxLayout();body.setSpacing(0);outer.addLayout(body,1)
        self.sidebar=QWidget();self.sidebar.setObjectName('settingsSidebar');self.sidebar.setFixedWidth(232)
        nav=QVBoxLayout(self.sidebar);nav.setContentsMargins(18,27,18,34);nav.setSpacing(8)
        self.sidebar_title=heading_row('13_2','设置标题图标','设置','settingsTitle',23)
        nav.addWidget(self.sidebar_title);nav.addSpacing(46);nav.addWidget(rule());nav.addSpacing(12)
        self.nav_buttons={}
        for page,(title,_description,_frame) in PAGES.items():
            item=button('13_2',f'导航图标：{page}',title,lambda _=False,p=page:self.select_page(p),'nav',height=45)
            self.nav_buttons[page]=item;nav.addWidget(item)
        nav.addStretch();nav.addWidget(rule())
        body.addWidget(self.sidebar)
        self.content=QWidget();self.content.setObjectName('settingsContent')
        self.content_layout=QVBoxLayout(self.content);self.content_layout.setContentsMargins(34,49,34,33);self.content_layout.setSpacing(0)
        body.addWidget(self.content,1)
        self.select_page('hotkeys',request=False)

    def request(self,action,payload=None):
        self.request_id+=1
        payload=dict(payload or {})
        if self.data is not None or self.page=='scale':payload.setdefault('profile',self.scale_profile)
        self.pending[self.request_id]=(action,self.page,payload)
        self.commands.settings_request(self.request_id,action,payload)
        return self.request_id

    def open(self):
        if self.isVisible():
            self.raise_();self.activateWindow();return
        self.data=None;self.hotkey_draft={};self.capture=None
        self.body.setEnabled(False);self.footer.setEnabled(False)
        self.show();self.raise_();self.activateWindow()
        self.commands.settings_focus(True)
        self.request('snapshot')
        if self.page=='scale':self.load_scale()

    def _clear(self):
        while self.content_layout.count():
            item=self.content_layout.takeAt(0)
            if item.widget():item.widget().hide();item.widget().deleteLater()
        self.capture=None

    def select_page(self,page,request=True):
        # Stale links must not reopen the retired Scale editor.
        if page not in PAGES:
            page='hotkeys'
        if self.page=='scale':self.invalidate_scale_preview(close_viewer=True)
        self._clear();self.page=page
        frame=PAGES[page][2]
        for key,item in self.nav_buttons.items():
            item.setIcon(asset(frame,f'导航图标：{key}'));item.setProperty('selected',key==page);repolish(item)
        self.sidebar_title.findChild(QLabel).setPixmap(asset(frame,'设置标题图标').pixmap(QSize(23,23)))
        title,description,_=PAGES[page]
        self.content_layout.addWidget(heading_row(frame,'页面标题图标',title,'settingsTitle',23))
        desc=label(description,'settingsHint');desc.setContentsMargins(34,0,0,0)
        self.content_layout.addSpacing(15);self.content_layout.addWidget(desc)
        self.content_layout.addSpacing(20 if page=='scale' else 25);self.content_layout.addWidget(rule());self.content_layout.addSpacing(24)
        self.scroll=QScrollArea();self.scroll.setWidgetResizable(True);self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        if page=='scale':self.scroll.setObjectName('scaleScroll')
        self.body=QWidget();self.body.setObjectName('scrollContent')
        self.body_layout=QVBoxLayout(self.body);self.body_layout.setContentsMargins(0,0,0,0);self.body_layout.setSpacing(0)
        self.body_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.scroll.setWidget(self.body);self.content_layout.addWidget(self.scroll,1)
        self.footer=QWidget();self.footer_layout=QVBoxLayout(self.footer);self.footer_layout.setContentsMargins(0,0,0,0);self.footer_layout.setSpacing(14)
        self.notice=label('','settingsHint');self.notice.setWordWrap(True)
        self.notice.hide()
        self.footer_layout.addWidget(self.notice);self.footer_layout.addWidget(rule())
        self.footer_row=QHBoxLayout();self.footer_row.setSpacing(12);self.footer_layout.addLayout(self.footer_row)
        self.content_layout.addSpacing(13 if page=='scale' else 18);self.content_layout.addWidget(self.footer)
        getattr(self,'_build_'+page)(frame)
        if page=='scale':
            self.footer_layout.itemAt(1).widget().hide()
        self.body_layout.addStretch()
        self.body.setEnabled(self.data is not None)
        self.footer.setEnabled(self.data is not None)
        if self.data:self._populate()
        if page=='scale' and request:self.load_scale()
        if request and page=='cache':self.refresh_cache()
        grip=QSizeGrip(self);grip.setFixedSize(12,12);self.footer_row.addWidget(grip,0,Qt.AlignmentFlag.AlignBottom)

    def _mouse_row(self,callback,height=38):
        row=QHBoxLayout();row.setSpacing(10);buttons={}
        for key,title in MOUSE:
            item=QPushButton(title);item.setFixedHeight(height);item.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed)
            item.clicked.connect(lambda _=False,k=key:callback(k));row.addWidget(item);buttons[key]=item
        return row,buttons

    def _build_hotkeys(self,frame):
        self.body_layout.addWidget(heading_row(frame,'动作热键分组图标','动作热键'))
        self.body_layout.addSpacing(10);self.body_layout.addWidget(label('点击右侧按键录入','settingsHint'));self.body_layout.addSpacing(18)
        surface=QFrame();surface.setObjectName('settingsSurface');col=QVBoxLayout(surface);col.setContentsMargins(16,0,16,0);col.setSpacing(0)
        self.binding_buttons={};self.action_rows=[]
        actions=['recognize','confirm_structure','switch_layout','locate_current_floor']
        titles=['开始识别','确认当前侧门结构','切换同结构布局','自动楼层定位']
        for index,(action,title) in enumerate(zip(actions,titles)):
            widget=QWidget();widget.setFixedHeight(61);row=QHBoxLayout(widget);row.setContentsMargins(0,0,4,0);row.setSpacing(12)
            row.addWidget(icon_label(frame,ACTION_ICONS[min(index,len(ACTION_ICONS)-1)],19));row.addWidget(label(title));row.addStretch()
            item=QPushButton('…');item.setProperty('role','binding');item.setFixedSize(130,37)
            item.clicked.connect(lambda _=False,a=action:self.begin_capture(a));row.addWidget(item)
            self.binding_buttons[action]=item;self.action_rows.append(widget);col.addWidget(widget)
            if index<3:col.addWidget(rule())
        self.body_layout.addWidget(surface);self.body_layout.addSpacing(22)
        self.body_layout.addWidget(heading_row(frame,'鼠标按键分组图标','鼠标按键',role='',size=18));self.body_layout.addSpacing(12)
        row,self.mouse_buttons=self._mouse_row(lambda k:self.assign_binding('mouse:'+k));self.body_layout.addLayout(row)
        self.body_layout.addSpacing(12);self.capture_hint=label('选择动作，再按键或点选鼠标键','settingsHint');self.body_layout.addWidget(self.capture_hint)
        self.footer_row.addWidget(button(frame,'恢复默认图标','恢复默认',self.reset_hotkeys,width=132));self.footer_row.addStretch()
        self.save_button=button(frame,'保存更改图标','保存更改',lambda:self.request('hotkeys',{'hotkeys':self.hotkey_draft}),'primary',144)
        self.footer_row.addWidget(self.save_button)

    def _build_map_key(self,frame):
        surface=QFrame();surface.setObjectName('settingsSurface');surface.setFixedHeight(91)
        col=QVBoxLayout(surface);col.setContentsMargins(17,12,17,15);col.setSpacing(6)
        col.addWidget(label('当前选择','settingsHint'))
        row=QHBoxLayout();row.addWidget(icon_label(frame,'当前绑定图标',22));self.map_value=label('…','resultTitle');self.map_value.setStyleSheet(f'color:{t.ACCENT};font-size:23px;font-weight:700');row.addWidget(self.map_value);row.addStretch();col.addLayout(row)
        self.body_layout.addWidget(surface);self.body_layout.addSpacing(28)
        self.body_layout.addWidget(heading_row(frame,'鼠标选项图标','鼠标按键'));self.body_layout.addSpacing(42)
        row,self.mouse_buttons=self._mouse_row(lambda k:self.assign_binding(k,action='map_key'),47);self.body_layout.addLayout(row)
        self.body_layout.addSpacing(25);self.body_layout.addWidget(rule());self.body_layout.addSpacing(23)
        self.body_layout.addWidget(heading_row(frame,'键盘选项图标','键盘按键'));self.body_layout.addSpacing(40)
        row=QHBoxLayout();self.keyboard_button=button(frame,'键盘录入按钮图标','录入键盘按键',lambda:self.begin_capture('map_key'),width=278,height=46)
        row.addWidget(self.keyboard_button);row.addWidget(label('按键冲突时保留原值','settingsHint'));row.addStretch();self.body_layout.addLayout(row)
        self.footer_row.addStretch();self.save_button=button(frame,'保存更改图标','保存更改',lambda:self.request('map_key',{'binding':self.map_draft}),'primary',144);self.footer_row.addWidget(self.save_button)

    def _build_scale(self,frame):
        row=QHBoxLayout();row.addWidget(heading_row(frame,'难度分组图标','难度'));row.addStretch()
        segments=QFrame();segments.setObjectName('profileContainer');segment_row=QHBoxLayout(segments);segment_row.setContentsMargins(3,3,3,3);segment_row.setSpacing(3)
        self.scale_profiles={}
        for key,title in [('difficulty','困难'),('nightmare','噩梦')]:
            item=QPushButton(title);item.setFixedSize(140,35);item.setProperty('role','profile');item.clicked.connect(lambda _=False,k=key:self.change_scale_profile(k));segment_row.addWidget(item);self.scale_profiles[key]=item
        row.addWidget(segments)
        self.body_layout.addLayout(row);self.body_layout.addSpacing(24)
        self.table=QTreeWidget();self.table.setObjectName('scaleRecords');self.table.setColumnCount(5);self.table.setHeaderLabels(['类型','布局','客户端分辨率','Scale','来源 / 确认时间'])
        self.table.setRootIsDecorated(False);self.table.setIndentation(0);self.table.setFixedHeight(230);self.table.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed)
        self.table.header().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        for i,width in enumerate((120,128,194,114,238)):self.table.setColumnWidth(i,width)
        self.table.header().setStretchLastSection(False);self.table.header().setSectionResizeMode(4,QHeaderView.ResizeMode.Stretch);self.table.itemSelectionChanged.connect(self.select_scale)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body_layout.addWidget(self.table);self.body_layout.addSpacing(16)
        self.scale_form=QBoxLayout(QBoxLayout.Direction.LeftToRight);self.scale_form.setSpacing(24)
        fields_widget=QWidget();fields_col=QVBoxLayout(fields_widget);fields_col.setContentsMargins(0,0,0,0);fields_col.setSpacing(0)
        detail=QHBoxLayout();detail.setSpacing(10);detail.addWidget(icon_label(frame,'记录详情图标'));self.detail_title=label('新增记录','scaleDetailTitle');detail.addWidget(self.detail_title)
        self.edit_hint=label('选择布局与分辨率','settingsHint');detail.addSpacing(12);detail.addWidget(self.edit_hint);detail.addStretch();fields_col.addLayout(detail);fields_col.addSpacing(12)
        fields=QGridLayout();fields.setHorizontalSpacing(14);fields.setVerticalSpacing(6)
        self.map_edit=QComboBox();self.resolution_edit=QComboBox();self.scale_edit=QLineEdit()
        for title,item in [('布局 ID',self.map_edit),('客户端分辨率',self.resolution_edit)]:
            item.setEditable(False);item.setAccessibleName(title);item.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon);item.setMinimumContentsLength(12);item.setMaxVisibleItems(12);item.setMinimumWidth(170);item.setFixedHeight(39)
        self.scale_edit.setFixedHeight(39);self.scale_edit.setAccessibleName('Scale 数值')
        self.map_edit.currentIndexChanged.connect(self.scale_layout_changed)
        self.resolution_edit.currentIndexChanged.connect(self.update_scale_save_enabled)
        self.scale_edit.textChanged.connect(self.update_scale_save_enabled)
        fields.addWidget(label('布局 ID','scaleFieldLabel'),0,0);fields.addWidget(label('客户端分辨率','scaleFieldLabel'),0,1)
        fields.addWidget(self.map_edit,1,0);fields.addWidget(self.resolution_edit,1,1)
        fields.setRowMinimumHeight(2,5)
        fields.addWidget(label('Scale','scaleFieldLabel'),3,0);fields.addWidget(self.scale_edit,4,0)
        notes=QVBoxLayout();notes.setSpacing(7);notes.addWidget(label('匹配游戏客户端尺寸','settingsHint'));notes.addWidget(label('ROI 由程序自动换算','muted'));fields.addLayout(notes,3,1,2,1)
        fields.setColumnStretch(0,1);fields.setColumnStretch(1,1);fields_col.addLayout(fields);fields_col.addStretch()
        self.scale_form.addWidget(fields_widget,1)
        self.template_preview=FloorPreview();self.template_preview.previous.connect(lambda:self.browse_scale_floor('previous'));self.template_preview.next.connect(lambda:self.browse_scale_floor('next'));self.template_preview.enlarge.connect(self.open_template_viewer)
        self.scale_form.addWidget(self.template_preview);self.body_layout.addLayout(self.scale_form);self._scale_responsive()
        self.new_scale_button=button(frame,'新增记录图标','新增记录',self.new_scale,width=136);self.footer_row.addWidget(self.new_scale_button);self.footer_row.addStretch()
        self.save_button=button(frame,'保存 Scale 图标','保存',self.save_scale,'primary',118);self.footer_row.addWidget(self.save_button)
        self.delete_button=button(frame,'删除记录图标','删除选中',self.delete_scale,'danger',148);self.delete_button.setEnabled(False);self.footer_row.addWidget(self.delete_button)
        self.scale_edit.setText('1.0000')
        self.update_scale_save_enabled()

    def _build_cache(self,frame):
        self.body_layout.addWidget(heading_row(frame,'当前缓存图标','当前缓存'));self.body_layout.addSpacing(16)
        stats=QFrame();stats.setObjectName('settingsSurface');stats.setMinimumHeight(128);row=QHBoxLayout(stats);row.setContentsMargins(20,18,20,18);row.setSpacing(24)
        self.cache_count=label('统计中…','cacheNumber');self.cache_bytes=label('统计中…','cacheNumber')
        for i,(title,slot,value) in enumerate([('文件数量','文件数量图标',self.cache_count),('占用空间','占用空间图标',self.cache_bytes)]):
            if i:row.addWidget(rule(True))
            col=QVBoxLayout();col.setSpacing(8);col.addWidget(heading_row(frame,slot,title,'settingsHint'));col.addWidget(value);row.addLayout(col,1)
        self.body_layout.addWidget(stats);self.body_layout.addSpacing(48);self.body_layout.addWidget(rule());self.body_layout.addSpacing(18)
        self.body_layout.addWidget(heading_row(frame,'清理范围图标','清理范围'));self.body_layout.addSpacing(14)
        for slot,title,description in [('删除范围图标','会删除','识别与定位调试文件'),('保留范围图标','会保留','模板、路线图、样本、Scale 与设置')]:
            row=QHBoxLayout();row.addWidget(icon_label(frame,slot));row.addWidget(label(title));row.addSpacing(12);row.addWidget(label(description,'settingsHint'));row.addStretch();self.body_layout.addLayout(row);self.body_layout.addSpacing(22)
        self.body_layout.addSpacing(14);self.body_layout.addWidget(label('清理不可恢复 · 操作前再次确认','warningBox'))
        self.clear_button=button(frame,'清理缓存按钮图标','清理识别缓存',self.clear_cache,'danger',196,46);self.clear_button.setEnabled(False);self.footer_row.addWidget(self.clear_button);self.footer_row.addStretch()

    def _build_route(self,frame):
        grid=QBoxLayout(QBoxLayout.Direction.LeftToRight);grid.setSpacing(20);self.route_grid=grid;self.route_radios={};self.route_segments={}
        options=[('difficulty','困难模式','困难模式图标',[
            ('route_map_version','lianghapi','凉哈皮老师版','旧版路线图','lianghapi_cheatsheet_mode',[('single','单图 · 当前楼层'),('dual','双图 · 一二楼')]),
            ('route_map_version','zhanshi','展十老师版','一二楼合并路线图','difficulty_zhanshi_route_variant',[('full_coffin','全棺版'),('fast','速刷版')])]),
            ('nightmare','噩梦模式','噩梦模式图标',[
            ('nightmare_route_map_version','clean_template','干净模板底图','按楼层显示原始路线图','nightmare_cheatsheet_mode',[('single','单图 · 当前楼层'),('triple','三图 · 三层')]),
            ('nightmare_route_map_version','zhanshi','展十老师版','三层合并路线图','nightmare_zhanshi_route_variant',[('fast','速刷版'),('full_coffin','全棺版')]),
            ('nightmare_route_map_version','lianghapi','凉哈皮老师版','三层合并路线图','nightmare_lianghapi_cheatsheet_mode',[('single','单图 · 当前楼层'),('triple','三图 · 三层')])])]
        for index,(profile,title,slot,groups) in enumerate(options):
            if index:
                self.route_divider=rule(True);grid.addWidget(self.route_divider)
            column=QVBoxLayout();column.setSpacing(0);column.addWidget(heading_row(frame,slot,title,size=19));column.addSpacing(32)
            group=QButtonGroup(self);group.setExclusive(True)
            for j,(key,value,title,description,subkey,variants) in enumerate(groups):
                if j:column.addSpacing(16);column.addWidget(rule());column.addSpacing(16)
                radio=RouteButton(title+'\n'+description);radio.setCheckable(True);radio.setProperty('role','route');radio.setMinimumHeight(52);group.addButton(radio)
                radio_slot=f'版本单选：{profile}-{value if value!="clean_template" else "clean"}'
                radio.setIcon(asset(frame,radio_slot));radio.setIconSize(QSize(17,17));radio.setProperty('figmaSlot',radio_slot)
                radio.clicked.connect(lambda _=False,k=key,v=value:self.request('route',{'changes':{k:v}}))
                self.route_radios[(key,value)]=radio;column.addWidget(radio)
                segments=QHBoxLayout();segments.setContentsMargins(42,0,0,0);segments.setSpacing(10)
                for subvalue,caption in variants:
                    item=QPushButton(caption);item.setMinimumHeight(31);item.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed)
                    item.clicked.connect(lambda _=False,k=subkey,v=subvalue:self.request('route',{'changes':{k:v}}))
                    self.route_segments[(subkey,subvalue)]=(item,key,value);segments.addWidget(item)
                column.addLayout(segments)
            column.addStretch();grid.addLayout(column,1)
        self.body_layout.addLayout(grid,1)
        self._route_responsive()
        self.footer_row.addWidget(heading_row(frame,'即时保存图标','选择即保存 · 同步刷新小抄与路线图','settingsHint'));self.footer_row.addStretch()

    def _populate(self):
        if self.page=='hotkeys':self.refresh_bindings()
        elif self.page=='map_key':self.refresh_map_binding()
        elif self.page=='scale':self.populate_scale()
        elif self.page=='cache':self.populate_cache()
        elif self.page=='route':
            route=self.data['route']
            for (key,value),radio in self.route_radios.items():
                selected=route[key]==value;radio.setChecked(selected);radio.setProperty('selected',selected);repolish(radio)
                variant='版本单选：difficulty-zhanshi' if selected else '版本单选：difficulty-lianghapi'
                radio.setIcon(asset('13_138',variant))
            for (key,value),(item,parent_key,parent_value) in self.route_segments.items():
                enabled=route[parent_key]==parent_value;item.setEnabled(enabled);item.setProperty('selected',enabled and route[key]==value);repolish(item)

    def on_result(self,result):
        pending=self.pending.pop(result['request_id'],None)
        if pending is None:return
        action,page,request_payload=pending
        if action in ('scale_catalog','scale_preview'):
            expected=self._catalog_request if action=='scale_catalog' else self._preview_request
            if self.page!='scale' or result['request_id']!=expected or request_payload.get('profile')!=self.scale_profile:return
            if action=='scale_preview' and (request_payload.get('map_id')!=self.map_edit.currentData() or request_payload.get('floor')!=self._preview_floor):return
            if not result['ok']:
                if action=='scale_catalog':self.scale_catalog=None;self.update_scale_save_enabled()
                self.show_scale_preview(None,result.get('message') or '底图无法读取')
                self.notice.setProperty('scalePreviewError',True)
                self.notice.show();self.notice.setText(result['message']);self.notice.setStyleSheet(f'color:{t.ERROR}');return
            if self.notice.property('scalePreviewError'):
                self.notice.hide();self.notice.setProperty('scalePreviewError',False)
            if action=='scale_catalog':self.accept_scale_catalog(result['data']['scale_catalog'])
            else:
                preview=result['data']['scale_preview']
                if preview.get('profile')==self.scale_profile and preview.get('selected_map_id')==self.map_edit.currentData():self.show_scale_preview(preview)
            return
        if action=='snapshot' and page=='scale' and (result['request_id']!=self._scale_snapshot_request or request_payload.get('profile')!=self.scale_profile):return
        scale_write=action in ('save_scale','save_client_scale','delete_scale')
        if scale_write:
            if result['request_id']!=self._scale_write_request:return
            self._scale_write_request=None
            if self.page!='scale' or request_payload.get('profile')!=self.scale_profile:return
            self.table.setEnabled(True);self.new_scale_button.setEnabled(True)
        self._busy=False
        if action=='validate':self._validation_pending=False
        if not result['ok']:
            if self.page=='scale':self.update_scale_save_enabled()
            if self.page=='cache':self.populate_cache()
            if self.page==page:
                self.notice.show();self.notice.setText(result['message']);self.notice.setStyleSheet(f'color:{t.ERROR}')
                from .dialogs import notice
                self._failure_dialog=notice(self,'这个快捷键已被使用' if action=='validate' else '设置尚未保存成功','请调整按键后重试。当前设置仍保留。' if action=='validate' else '请检查后重试，当前输入仍保留在界面中。',result['message'])
            return
        payload=result['data']
        if 'settings' in payload:
            first_snapshot=self.data is None
            self.data=payload['settings']
            self.body.setEnabled(True);self.footer.setEnabled(True)
            if first_snapshot and self.page!='scale':self.scale_profile=self.data['profile']
            same_scope=request_payload.get('game_mode','misfortune')==getattr(self,'selected_game_mode','misfortune')
            if not self.hotkey_draft or (action=='hotkeys' and same_scope):self.hotkey_draft=dict(self.settings_hotkeys(self.data))
            if first_snapshot or action=='map_key':self.map_draft=self.data['map_binding']
            if scale_write:
                self.selected_record=tuple(payload['selected']) if payload.get('selected') else None
            self._populate()
            if self.page=='scale' and scale_write and self.selected_record is None:self.new_scale()
        if action=='validate':
            if payload['action']=='map_key':self.map_draft=payload['binding'];self.capture=None;self.refresh_map_binding()
            else:self.hotkey_draft[payload['action']]=payload['binding'];self.capture=None;self.refresh_bindings()
        if 'cache' in payload:
            self.cache=payload['cache']
            if self.page=='cache':self.populate_cache()
        if result['message'] and self.page==page:
            self.notice.show()
            self.notice.setText(result['message']);self.notice.setStyleSheet(f'color:{t.SUCCESS}')

    def settings_hotkeys(self,data):
        return data['hotkeys']

    def begin_capture(self,action):
        if not self.data:return
        self.capture=action;self.notice.setText('按键录入中 · Esc 取消');self.notice.setStyleSheet(f'color:{t.ACCENT}')
        # The inline capture hint already communicates this state without
        # consuming space in the footer.
        self.activateWindow();self.setFocus()
        if action=='map_key':self.refresh_map_binding()
        else:self.refresh_bindings()

    def assign_binding(self,binding,action=None):
        action=action or self.capture
        if not action:
            self.notice.show();self.notice.setText('先选择要修改的动作');return
        if self._validation_pending:return
        self._validation_pending=True
        self.request('validate',dict(action=action,binding=binding,hotkeys=self.hotkey_draft,map_binding=self.map_draft))

    def refresh_bindings(self):
        if self.page!='hotkeys':return
        for action,item in self.binding_buttons.items():
            capturing=action==self.capture
            item.setText('等待输入…' if capturing else binding_name(self.hotkey_draft.get(action,'…')))
            item.setProperty('capturing',capturing);repolish(item)
        self.capture_hint.setText('正在录入 · 按键或点选鼠标键' if self.capture else '选择动作，再按键或点选鼠标键')
        self.save_button.setEnabled(bool(self.hotkey_draft) and not self.capture)
        self.rebind_assets('18_2' if self.capture else '13_2')

    def rebind_assets(self,frame):
        for widget in self.findChildren(QWidget):
            slot=widget.property('figmaSlot')
            if not slot or slot not in MANIFEST[frame]:continue
            if isinstance(widget,QLabel):widget.setPixmap(asset(frame,slot).pixmap(widget.size()))
            elif isinstance(widget,(QPushButton,QToolButton)):
                widget.setIcon(asset(frame,slot));widget.setIconSize(ASSET_SIZES[MANIFEST[frame][slot]])

    def refresh_map_binding(self):
        if self.page!='map_key':return
        self.map_value.setText(dict(MOUSE).get(self.map_draft,binding_name(self.map_draft)))
        for key,item in self.mouse_buttons.items():item.setProperty('selected',key==self.map_draft);repolish(item)
        self.keyboard_button.setText('等待键盘输入…' if self.capture=='map_key' else '录入键盘按键')
        self.save_button.setEnabled(self.capture is None)

    def reset_hotkeys(self):
        if self.data:self.hotkey_draft=dict(self.data['defaults']);self.capture=None;self.refresh_bindings();self.notice.show();self.notice.setStyleSheet(f'color:{t.SECONDARY}');self.notice.setText('已恢复默认值，保存后生效')

    def change_scale_profile(self,profile):
        if profile==self.scale_profile or self._scale_write_request is not None:return
        self.scale_profile=profile;self.selected_record=None;self.scale_catalog=None
        self.new_scale();self.table.clear();self.load_scale()

    def load_scale(self):
        if self.page!='scale':return
        self.invalidate_scale_preview(close_viewer=True)
        self.scale_catalog=None
        self._fill_scale_selectors()
        self.update_scale_save_enabled()
        self._scale_snapshot_request=self.request('snapshot',{'profile':self.scale_profile})
        self._catalog_request=self.request('scale_catalog',{'profile':self.scale_profile})

    def invalidate_scale_preview(self,close_viewer=False):
        self._preview_request=None;self._preview_floor=None;self.scale_preview_data=None
        if close_viewer and self.scale_viewer:self.scale_viewer.close()

    def _fill_scale_selectors(self):
        catalog=self.scale_catalog or {}
        previous_map=self.map_edit.currentData();previous_client=self.resolution_edit.currentData()
        for item,options,previous,hint in [(self.map_edit,catalog.get('layouts',[]),previous_map,'选择布局 ID'),(self.resolution_edit,catalog.get('clients',[]),previous_client,'选择客户端分辨率')]:
            item.blockSignals(True);item.clear();item.setPlaceholderText(hint)
            for option in options:item.addItem(option['label'],option['value'])
            item.setCurrentIndex(item.findData(previous) if previous else -1);item.blockSignals(False)

    def accept_scale_catalog(self,catalog):
        if catalog.get('profile')!=self.scale_profile:return
        self.scale_catalog=catalog;self._fill_scale_selectors();self.populate_scale()
        if not self.selected_record:
            self.update_scale_save_enabled()
            if self.map_edit.currentData():self.scale_layout_changed()
            else:self.show_scale_preview()

    def _record_client(self,record):
        if record['kind']=='baseline':return record['resolution']
        if record['kind']=='confirmed':
            matches=[c['value'] for c in (self.scale_catalog or {}).get('clients',[]) if f"{c['roi_size'][0]}x{c['roi_size'][1]}"==record['resolution']]
            if len(matches)==1:return matches[0]
        return None

    @staticmethod
    def _client_label(value):
        return str(value).replace('x',' × ') if value and value!='unknown' else '未确认'

    def populate_scale(self):
        if not self.data or self.data['profile']!=self.scale_profile:return
        self.table.blockSignals(True);self.table.clear();groups={};selected=None
        kind_names={'baseline':'基准 Scale','confirmed':'分辨率复用','legacy':'旧版对齐'}
        for record in self.data['records']:
            exact=self._record_client(record)
            client=self._client_label(exact) if exact else ('约 '+self._client_label(record.get('client')) if record.get('client') not in (None,'unknown') else '未确认')
            if client not in groups:
                group=QTreeWidgetItem(self.table,[f'客户端 {client}']);group.setFirstColumnSpanned(True);group.setFlags(Qt.ItemFlag.ItemIsEnabled);group.setExpanded(True);groups[client]=group
                group.setBackground(0,QColor(t.TITLEBAR));group.setForeground(0,QColor(t.SECONDARY))
            item=QTreeWidgetItem(groups[client],[kind_names.get(record['kind'],record['kind']),record['map_id'],client,f"{record['scale']:.12g}",record['detail']])
            item.setData(0,Qt.ItemDataRole.UserRole,record)
            for i in range(5):item.setToolTip(i,item.text(i))
            identity=(record['kind'],record['map_id'],record['resolution'])
            if self.selected_record==identity:selected=item
        if selected:self.table.setCurrentItem(selected)
        self.table.blockSignals(False)
        if selected:self.select_scale()
        for key,item in self.scale_profiles.items():item.setProperty('selected',key==self.scale_profile);item.setEnabled(self._scale_write_request is None);repolish(item)
        self.update_scale_save_enabled()

    def select_scale(self):
        item=self.table.currentItem();record=item.data(0,Qt.ItemDataRole.UserRole) if item else None
        if not record:return
        self.selected_record=(record['kind'],record['map_id'],record['resolution'])
        for item,value,caption in [(self.map_edit,record['map_id'],record['map_id']),(self.resolution_edit,self._record_client(record),self._client_label(self._record_client(record)) if self._record_client(record) else '历史尺寸 · '+self._client_label(record.get('client')))]:
            item.blockSignals(True);index=item.findData(value) if value else -1
            if index<0:item.addItem(caption,value);index=item.count()-1
            item.setCurrentIndex(index);item.blockSignals(False);item.setEnabled(False)
        self.scale_edit.setText(f"{record['scale']:.12g}")
        self.detail_title.setText('记录详情');self.edit_hint.setText('布局与分辨率已锁定')
        self.new_scale_button.setProperty('selected',False);repolish(self.new_scale_button)
        self.rebind_assets('13_70')
        self.scale_layout_changed();self.update_scale_save_enabled()

    def new_scale(self):
        self.selected_record=None;self.table.clearSelection()
        self._fill_scale_selectors()
        for item in (self.map_edit,self.resolution_edit):item.setCurrentIndex(-1);item.setEnabled(self.scale_catalog is not None)
        self.scale_edit.setText('1.0000')
        self.detail_title.setText('新增记录');self.edit_hint.setText('选择布局与分辨率');self.map_edit.setFocus()
        self.new_scale_button.setProperty('selected',True);repolish(self.new_scale_button)
        self.rebind_assets('18_79')
        self.invalidate_scale_preview(close_viewer=True);self.show_scale_preview();self.update_scale_save_enabled()

    def update_scale_save_enabled(self,*args):
        if self.page!='scale' or not hasattr(self,'save_button'):return
        import math
        try:value=float(self.scale_edit.text());valid=math.isfinite(value) and value>0
        except ValueError:valid=False
        ready=self.scale_catalog is not None and self.data is not None and self.data.get('profile')==self.scale_profile
        busy=self._scale_write_request is not None
        self.save_button.setEnabled(not busy and valid and (self.selected_record is not None or (ready and bool(self.map_edit.currentData()) and bool(self.resolution_edit.currentData()))))
        self.delete_button.setEnabled(not busy and self.selected_record is not None)
        self.map_edit.setEnabled(ready and not busy and self.selected_record is None)
        self.resolution_edit.setEnabled(ready and not busy and self.selected_record is None)
        self.scale_edit.setEnabled(not busy)
        self.new_scale_button.setEnabled(not busy)
        for item in self.scale_profiles.values():item.setEnabled(not busy)

    def scale_layout_changed(self,*args):
        self.invalidate_scale_preview()
        map_id=self.map_edit.currentData()
        if map_id and self.scale_catalog is not None:
            self.show_scale_preview(None,'正在加载…')
            self._preview_request=self.request('scale_preview',{'profile':self.scale_profile,'map_id':map_id,'floor':None})
        else:self.show_scale_preview()
        self.update_scale_save_enabled()

    def browse_scale_floor(self,direction):
        if not self.scale_preview_data or self.scale_preview_data['floor_count']<2:return
        floor=self.scale_preview_data[direction+'_floor'];self._preview_floor=floor
        map_id=self.map_edit.currentData()
        self.show_scale_preview(None,'正在加载…')
        self._preview_request=self.request('scale_preview',{'profile':self.scale_profile,'map_id':map_id,'floor':floor})

    def show_scale_preview(self,preview=None,message='选择布局后查看底图'):
        self.scale_preview_data=preview
        if self.page=='scale':self.template_preview.set_preview(preview,message)
        if self.scale_viewer:self.scale_viewer.set_preview(preview,message,self.map_edit.currentData() if self.page=='scale' else '')

    def open_template_viewer(self):
        if not self.scale_preview_data:return
        if self.scale_viewer is None:
            self.scale_viewer=TemplateViewer(self)
            self.scale_viewer.previous.connect(lambda:self.browse_scale_floor('previous'))
            self.scale_viewer.next.connect(lambda:self.browse_scale_floor('next'))
        self.scale_viewer.set_preview(self.scale_preview_data,map_id=self.map_edit.currentData())
        self.scale_viewer.show();self.scale_viewer.raise_();self.scale_viewer.activateWindow()

    def save_scale(self):
        if not self.save_button.isEnabled():return
        payload=dict(profile=self.scale_profile,identity=self.selected_record,map_id=self.map_edit.currentData(),scale=self.scale_edit.text())
        if self.selected_record:
            # Existing identity owns persistence, including historical ROI records.
            payload['resolution']=self.selected_record[2];action='save_scale'
        else:payload['client_resolution']=self.resolution_edit.currentData();action='save_client_scale'
        self._scale_write_request=self.request(action,payload)
        self.table.setEnabled(False);self.new_scale_button.setEnabled(False);self.update_scale_save_enabled()

    def delete_scale(self):
        if not self.selected_record or self._scale_write_request is not None:return
        dialog=ConfirmationDialog(self,'删除 Scale 记录？',f'{self.selected_record[1]} / {self.resolution_edit.currentText()}','删除后无法恢复。','确认删除','13_70','删除记录图标')
        if dialog.exec()==QDialog.DialogCode.Accepted:
            self._scale_write_request=self.request('delete_scale',{'identity':self.selected_record})
            self.table.setEnabled(False);self.update_scale_save_enabled()

    def refresh_cache(self):
        self.request('cache_stats')

    @staticmethod
    def format_bytes(value):
        if value is None:return '统计中…'
        return f'{value/1024**3:.2f} GB' if value>=1024**3 else f'{value/1024**2:.2f} MB'

    def populate_cache(self):
        count=self.cache.get('count');self.cache_count.setText(f'{count:,}' if count is not None else '统计中…')
        self.cache_bytes.setText(self.format_bytes(self.cache.get('bytes')));self.clear_button.setEnabled(count is not None and count>0 and not self._busy)

    def clear_cache(self):
        dialog=ConfirmationDialog(self,'清理识别缓存？',f"删除 {self.cache['count']:,} 个文件 · {self.format_bytes(self.cache['bytes'])}\n清理后无法恢复。",'模板、路线图、识别样本、Scale 与设置会保留。')
        self.rebind_assets('18_174')
        accepted=dialog.exec()==QDialog.DialogCode.Accepted
        self.rebind_assets('13_104')
        if accepted:
            self._busy=True;self.clear_button.setEnabled(False);self.notice.show();self.notice.setStyleSheet(f'color:{t.ACCENT}');self.notice.setText('正在清理…');self.request('clear_cache')

    def eventFilter(self,watched,event):
        if not self.isVisible():return False
        if event.type() in (QEvent.Type.ApplicationActivate,QEvent.Type.ApplicationDeactivate,QEvent.Type.WindowActivate,QEvent.Type.WindowDeactivate):
            QTimer.singleShot(0,lambda:self.commands.settings_focus(bool(QApplication.activeModalWidget()) or self.isActiveWindow() or any(isinstance(w,QDialog) and w.parent()==self for w in QApplication.topLevelWidgets() if w.isVisible() and w.isActiveWindow())))
        if event.type()==QEvent.Type.KeyPress and self.capture and isinstance(watched,QWidget) and watched.window()==self:
            if event.isAutoRepeat():return True
            if event.key()==Qt.Key.Key_Escape:
                self.capture=None;self._populate();self.notice.show();self.notice.setText('已取消录入');return True
            try:self.assign_binding(key_binding(event,self.capture=='map_key'))
            except ValueError as exc:self.notice.show();self.notice.setText(str(exc))
            return True
        return super().eventFilter(watched,event)

    def closeEvent(self,event):
        self.invalidate_scale_preview(close_viewer=True);self._catalog_request=None;self._scale_snapshot_request=None
        self.capture=None;self.commands.settings_focus(False)
        super().closeEvent(event)

    def _route_responsive(self):
        if self.page!='route' or not hasattr(self,'route_grid'):return
        compact=self.width()<1040
        self.route_grid.setDirection(QBoxLayout.Direction.TopToBottom if compact else QBoxLayout.Direction.LeftToRight)
        self.route_divider.setVisible(not compact)

    def resizeEvent(self,event):
        self._route_responsive()
        self._scale_responsive()
        super().resizeEvent(event)

    def _scale_responsive(self):
        if self.page!='scale' or not hasattr(self,'scale_form'):return
        compact=self.width()<1040
        self.scale_form.setDirection(QBoxLayout.Direction.TopToBottom if compact else QBoxLayout.Direction.LeftToRight)
        self.template_preview.setMaximumWidth(16777215 if compact else 320)
        for i,width in enumerate((88,138,112,90) if compact else (118,144,174,114)):
            self.table.setColumnWidth(i,width)
