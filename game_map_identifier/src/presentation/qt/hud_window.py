"""Lightweight Qt HUD with a passive body and no-activate control windows.

Windows click-through must work across process boundaries. The full HUD body
has WS_EX_TRANSPARENT; only the header, actions and choice rectangles receive
input through separate tool windows, matching the existing input contract.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging
import sys

from .image_arrays import display_rgb
from PySide6.QtCore import Qt, QSize, QPoint, QRect, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QToolButton, QApplication, QSizePolicy

from . import theme as t
from .main_window import icon, label, rule


def native_style(widget, passive=False):
    if not sys.platform.startswith('win'):return
    user32=ctypes.windll.user32
    get=user32.GetWindowLongPtrW;get.argtypes=[wintypes.HWND,ctypes.c_int];get.restype=ctypes.c_ssize_t
    set_=user32.SetWindowLongPtrW;set_.argtypes=[wintypes.HWND,ctypes.c_int,ctypes.c_ssize_t];set_.restype=ctypes.c_ssize_t
    hwnd=int(widget.winId());style=int(get(hwnd,-20))
    style|=0x08000000|0x00000080 # WS_EX_NOACTIVATE / TOOLWINDOW
    if passive:style|=0x00000020
    else:style&=~0x00000020
    set_(hwnd,-20,style)
    user32.SetWindowPos(wintypes.HWND(hwnd),wintypes.HWND(-1),0,0,0,0,0x0001|0x0002|0x0010)


def physical_origin(widget):
    if sys.platform.startswith('win'):
        rect=wintypes.RECT()
        ctypes.windll.user32.GetWindowRect(wintypes.HWND(int(widget.winId())),ctypes.byref(rect))
        return rect.left,rect.top
    return widget.x(),widget.y()


def place_physical(widget,x,y):
    if sys.platform.startswith('win'):
        api=ctypes.windll.user32.SetWindowPos
        api.argtypes=[wintypes.HWND,wintypes.HWND,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,wintypes.UINT]
        api.restype=wintypes.BOOL
        api(int(widget.winId()),-1,int(x),int(y),0,0,0x0001|0x0010) # NOSIZE, NOACTIVATE
    else:widget.move(int(x),int(y))


def fit_hud_origin(x, y, width, height):
    """Keep bottom actions reachable when an expanded sheet grows near a screen edge."""
    if sys.platform.startswith('win'):
        class MonitorInfo(ctypes.Structure):
            _fields_ = [('size', wintypes.DWORD), ('monitor', wintypes.RECT),
                        ('work', wintypes.RECT), ('flags', wintypes.DWORD)]
        api = ctypes.windll.user32
        api.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
        api.MonitorFromPoint.restype = wintypes.HANDLE
        monitor = api.MonitorFromPoint(wintypes.POINT(x,y), 2)
        info = MonitorInfo()
        info.size = ctypes.sizeof(info)
        if not api.GetMonitorInfoW(wintypes.HANDLE(monitor), ctypes.byref(info)):
            return x,y
        work = info.work
        return max(work.left,min(x,work.right-width)), max(work.top,min(y,work.bottom-height))
    return x,y


class HUDImage(QLabel):
    def __init__(self):
        super().__init__()
        self.source=None;self.source_shape=None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter);self.setObjectName('previewImage')
        self.setMinimumSize(30,40);self.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding)

    def set_array(self,array):
        if array is None:self.source=None;self.source_shape=None;self.clear();return
        rgb=display_rgb(array)
        h,w=rgb.shape[:2]
        fmt=QImage.Format.Format_RGBA8888 if rgb.shape[2]==4 else QImage.Format.Format_RGB888
        self.source=QPixmap.fromImage(QImage(rgb.data,w,h,rgb.strides[0],fmt).copy())
        self.source_shape=(w,h);self.fit()

    def fit(self):
        if self.source:self.setPixmap(self.source.scaled(self.size(),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self,event):self.fit();super().resizeEvent(event)

    def region_geometry(self,rect):
        if not self.source_shape or not self.pixmap() or self.pixmap().isNull():return None
        w,h=self.source_shape;pix=self.pixmap();ratio=pix.width()/w
        x=(self.width()-pix.width())/2;y=(self.height()-pix.height())/2
        x1,y1,x2,y2=rect
        origin=self.mapToGlobal(QPoint(round(x+x1*ratio),round(y+y1*ratio)))
        return QRect(origin,QSize(max(1,round((x2-x1)*ratio)),max(1,round((y2-y1)*ratio))))


class ControlWindow(QWidget):
    def __init__(self,passive=False):
        flags=Qt.WindowType.Tool|Qt.WindowType.FramelessWindowHint|Qt.WindowType.WindowStaysOnTopHint|Qt.WindowType.WindowDoesNotAcceptFocus
        if passive:flags|=Qt.WindowType.WindowTransparentForInput
        super().__init__(None,flags)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating,True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setStyleSheet(t.QSS)
        self.passive=passive

    def showEvent(self,event):
        super().showEvent(event);native_style(self,self.passive)


class HUDHeader(ControlWindow):
    def __init__(self,host):
        super().__init__();self.host=host;self.drag=None
        self.setObjectName('titlebar');self.setFixedHeight(42)
        row=QHBoxLayout(self);row.setContentsMargins(16,0,10,0);row.setSpacing(9)
        self.dot=QLabel();self.dot.setFixedSize(8,8);row.addWidget(self.dot)
        self.title=label('当前地图','brand');self.title.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred);row.addWidget(self.title,1)
        self.collapse=QToolButton();self.collapse.setIcon(icon('minimize'));self.collapse.setProperty('role','chrome');self.collapse.setFixedSize(28,30)
        self.collapse.setToolTip('收起或展开小抄');self.collapse.setAccessibleName(self.collapse.toolTip());self.collapse.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.collapse.clicked.connect(lambda:self.host.commands.hud_collapse(not self.host.state.collapsed));row.addWidget(self.collapse)

    def mousePressEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton:self.drag=event.globalPosition().toPoint()-self.pos()
        super().mousePressEvent(event)
    def mouseMoveEvent(self,event):
        if self.drag is not None:
            target=event.globalPosition().toPoint()-self.drag;delta=target-self.pos()
            self.move(target)
            self.host.body.move(self.host.body.pos()+delta)
            self.host.place_controls()
        super().mouseMoveEvent(event)
    def mouseReleaseEvent(self,event):
        if self.drag is not None:
            self.drag=None;x,y=physical_origin(self)
            self.host.commands.hud_position(x,y)
        super().mouseReleaseEvent(event)


class HUDHost:
    def __init__(self,commands):
        self.commands=commands;self.state=None;self.app_state=None;self.controls=[];self.slots=[]
        self.body=ControlWindow(passive=True);self.body.setObjectName('canvas')
        col=QVBoxLayout(self.body);col.setContentsMargins(16,0,16,14);col.setSpacing(12)
        col.addSpacing(42);col.addWidget(rule())
        self.floor_status=label('','settingsHint');col.addWidget(self.floor_status);self.floor_status.hide()
        self.image=HUDImage();col.addWidget(self.image,1)
        self.floor_slot=QLabel();self.floor_slot.setMinimumHeight(40);col.addWidget(self.floor_slot);self.floor_slot.hide()
        self.message=label('','settingsHint');self.message.setWordWrap(True);col.addWidget(self.message)
        self.choices_image=HUDImage();col.addWidget(self.choices_image,1)
        self.action_area=QWidget();self.action_layout=QHBoxLayout(self.action_area);self.action_layout.setContentsMargins(0,0,0,0);self.action_layout.setSpacing(12);col.addWidget(self.action_area)
        self.header=HUDHeader(self)
        self.body_col=col
        self._layout_timer=QTimer(self.body);self._layout_timer.setInterval(200);self._layout_timer.timeout.connect(self.place_controls);self._layout_timer.start()

    def close(self):
        self._layout_timer.stop();self._clear_controls();self.header.close();self.body.close()

    def paint_visible(self):
        for window in (self.body, self.header):
            if window.isVisible():
                window.repaint()

    def _clear_controls(self):
        for window,_slot,_region in self.controls:window.close();window.deleteLater()
        self.controls=[]
        while self.action_layout.count():
            item=self.action_layout.takeAt(0)
            if item.widget():item.widget().deleteLater()

    def update_app_state(self,state):
        self.app_state=state
        if self.state:self._update_header()

    def _update_header(self):
        status=self.app_state.app_status if self.app_state else 'ready'
        pending=status in ('awaiting_manual_choice','awaiting_structure_confirmation') or '待确认' in self.state.title or len(self.state.actions)==2
        color=t.WARNING if pending or status=='paused' else t.ERROR if status=='failed' else t.ACCENT
        self.header.dot.setStyleSheet(f'background:{color};border-radius:4px')
        title=self.app_state.recognition_result if self.app_state and self.app_state.current_map else self.state.title
        if self.app_state and self.app_state.game_mode=='phosphorosis':title=self.state.title
        self.header.title.setText(title);self.header.title.setToolTip(self.state.title)
        self.header.collapse.setIcon(icon('maximize' if self.state.collapsed else 'minimize'))

    def set_state(self,state):
        if self.state and self.state.revision==state.revision:return
        self.state=state;self._clear_controls()
        if not state.visible:self.header.hide();self.body.hide();return
        self.header.setWindowOpacity(max(.78,state.alpha));self.body.setWindowOpacity(state.alpha)
        self.image.set_array(state.image);self.image.setVisible(state.image is not None)
        self.floor_status.setText(state.floor_status);self.floor_status.setVisible(bool(state.floor_caption))
        self.floor_slot.setVisible(bool(state.floor_caption))
        self.choices_image.set_array(state.choices_image);self.choices_image.setVisible(state.choices_image is not None)
        text=state.message
        # Full backend context remains available through tooltips. Confirmation
        # focuses the visible prompt on the action; scores are still real data.
        if state.image is not None and len(text)>180 and not state.title.startswith('磷光症'):text=text.split('\n')[-1]
        self.message.setText(text);self.message.setToolTip(state.message);self.message.setVisible(bool(text))
        self._update_header()
        dpi=self.body.devicePixelRatioF()
        width=max(180,round(state.width/dpi));height=max(120,round(state.height/dpi))
        if state.image is None and state.choices_image is None:height=min(height,220)
        self.body.resize(width,height);self.header.resize(width,42)
        x,y = state.x,state.y
        if state.title.startswith('磷光症'):
            x,y = fit_hud_origin(x,y,round(width*dpi),round((42 if state.collapsed else height)*dpi))
        self.header.show();place_physical(self.header,x,y)
        if state.collapsed:self.body.hide();return
        self.body.show();place_physical(self.body,x,y)
        # Recheck DPI after moving to another monitor; physical config semantics
        # are independent of Qt's device-independent layout units.
        dpi=self.body.devicePixelRatioF()
        width=max(180,round(state.width/dpi));height=max(120,round(state.height/dpi))
        if state.image is None and state.choices_image is None:height=min(height,220)
        self.body.resize(width,height);self.header.resize(width,42)
        choice_ids={action for _map,_rect,action in state.choices}
        visible_actions=[(a,text) for a,text in state.actions if a not in choice_ids]
        for index,(action,text) in enumerate(visible_actions):
            slot=QLabel();slot.setMinimumHeight(36);slot.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed);self.action_layout.addWidget(slot)
            control=ControlWindow();control.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground,True);row=QHBoxLayout(control);row.setContentsMargins(0,0,0,0)
            caption=text
            if '确认当前侧门结构' in text:
                import re
                match=re.search(r'[（(]([^（）()]+)[）)]',text)
                shortcut=match[1] if match else self.app_state.hotkey('confirm_structure') if self.app_state else ''
                caption='确认结构'+('  '+shortcut if shortcut else '')
            elif text.startswith('否，重新识别'):caption='重新识别'
            button=QPushButton(caption);button.setFocusPolicy(Qt.FocusPolicy.NoFocus);button.setMinimumHeight(36)
            if index==0:button.setProperty('selected',True)
            symbol='confirm' if index==0 and len(visible_actions)==2 else 'close' if index==1 else 'locate'
            if caption in ('其他候选','手动选图') or caption.startswith('手动选图并锁定'):symbol='layers'
            elif caption.startswith('新的一局'):symbol='reset'
            if symbol in ('layers','reset'):
                from .workspace_widgets import glyph
                from PySide6.QtGui import QIcon
                button.setIcon(QIcon(glyph(symbol,t.ACCENT,16)))
            else:button.setIcon(icon(symbol))
            button.setIconSize(QSize(16,16));button.setToolTip(text)
            button.clicked.connect(lambda _=False,a=action,r=state.revision:self.commands.hud_action(r,a))
            row.addWidget(button);control.setWindowOpacity(max(.82,state.alpha))
            self.controls.append((control,slot,None))
        # Retain the real source image and exact source-coordinate choice regions.
        for map_id,rect,action in state.choices:
            self._add_image_control(self.choices_image,rect,lambda a=action,r=state.revision:self.commands.hud_action(r,a),map_id)
        for map_id,rect in state.image_regions:
            x1,y1,x2,y2=rect
            self._add_image_control(self.image,rect,lambda x=(x1+x2)/2,y=(y1+y2)/2,r=state.revision:self.commands.hud_image_click(r,x,y),map_id)
        self.action_area.setVisible(bool(visible_actions))
        if state.floor_caption:
            from .workspace_widgets import glyph
            from PySide6.QtGui import QIcon
            control=ControlWindow();control.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground,True);row=QHBoxLayout(control);row.setContentsMargins(0,0,0,0)
            button=QPushButton(state.floor_caption);button.setIcon(QIcon(glyph('layers',t.ACCENT,18)))
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus);button.setMinimumHeight(40)
            button.setToolTip('循环查看小抄楼层；不改变游戏地图、虚像或实际定位。重新定位成功后回到当前层。')
            button.setEnabled(state.floor_enabled)
            button.clicked.connect(lambda _=False,r=state.revision:self.commands.hud_action(r,'floor_next'))
            row.addWidget(button);control.setWindowOpacity(max(.82,state.alpha));self.controls.append((control,self.floor_slot,None))
        self.header.raise_();place_physical(self.header,x,y)
        self.body.layout().activate();QTimer.singleShot(0,self.place_controls)

    def _add_image_control(self,image,rect,callback,description):
        control=ControlWindow();control.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground,True)
        control.setStyleSheet('QWidget {background:transparent;}')
        row=QHBoxLayout(control);row.setContentsMargins(0,0,0,0)
        # CSS alpha 1 means fully opaque in Qt. Keep just one alpha level so
        # Windows layered-window hit testing covers the entire example without
        # covering its pixels. An entirely transparent layer passes clicks on.
        button=QPushButton();button.setStyleSheet(f'QPushButton {{background:rgba(18,23,29,0.003922);border:1px solid transparent;border-radius:0;min-height:0;padding:0;}} QPushButton:hover {{border:2px solid {t.ACCENT};}} QPushButton:pressed {{border:2px solid {t.ACCENT_PRESSED};}}')
        button.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus);button.setToolTip('选择 '+description);button.setAccessibleName('选择 '+description)
        # clicked(bool) must not replace a callback's bound action ID or X
        # coordinate; both choice actions and image regions use bound lambdas.
        button.clicked.connect(lambda _checked=False:callback());row.addWidget(button);self.controls.append((control,image,rect))

    def place_controls(self):
        if not self.state or not self.state.visible:return
        native_style(self.header)
        if self.state.collapsed:return
        for window,slot,region in self.controls:
            rect=slot.region_geometry(region) if region else QRect(slot.mapToGlobal(QPoint()),slot.size())
            if rect and rect.width()>0 and rect.height()>0:
                if window.geometry()!=rect:window.setGeometry(rect)
                if not window.isVisible():window.show()
                native_style(window)
