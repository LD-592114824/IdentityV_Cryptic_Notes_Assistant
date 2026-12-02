"""Figma-based main workbench. Business state lives in the legacy backend."""

from __future__ import annotations

import logging

import numpy as np
from PySide6.QtCore import QPoint, QSize, Qt, QTimer
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QSlider, QSizeGrip, QSizePolicy, QStackedWidget, QToolButton,
    QVBoxLayout, QWidget,
)

from ...runtime_diagnostics import diagnostic_event
from ...ui_adapter.app_state import AppState
from ...ui_adapter.remote_commands import RemoteCommands
from . import theme as t
from ...distribution import APP_NAME
from .image_arrays import display_rgb


def icon(name: str) -> QIcon:
    return QIcon(t.icon_path(name))


def rule(vertical: bool = False) -> QFrame:
    item = QFrame()
    item.setObjectName("verticalRule" if vertical else "hairline")
    return item


def label(text: str = "", role: str = "") -> QLabel:
    item = QLabel(text)
    if role:
        item.setObjectName(role)
    return item


class TitleBar(QWidget):
    def __init__(self, window: QMainWindow, title=APP_NAME, full_controls=True) -> None:
        super().__init__()
        self.window = window
        self.setObjectName("titlebar")
        self.setFixedHeight(36)
        self._drag: QPoint | None = None
        row = QHBoxLayout(self)
        row.setContentsMargins(17, 0, 10, 0)
        row.setSpacing(13)
        mark = QLabel()
        mark.setFixedSize(10, 10)
        mark.setStyleSheet(f"background:{t.ACCENT}; border-radius:3px")
        row.addWidget(mark)
        row.addWidget(label(title, "brand"))
        row.addStretch()
        for symbol, callback, hint in (
            ("minimize", window.showMinimized, "最小化"),
            ("maximize", self._toggle_maximize, "最大化或还原"),
            ("close", window.close, "关闭"),
        ):
            if not full_controls and symbol != "close":
                continue
            button = QToolButton()
            button.setProperty("role", "chrome")
            button.setIcon(icon(symbol))
            button.setIconSize(QSize(16, 16))
            button.setAccessibleName(hint)
            button.setToolTip(hint)
            button.setFixedSize(30, 32)
            button.clicked.connect(callback)
            row.addWidget(button)

    def _toggle_maximize(self) -> None:
        self.window.showNormal() if self.window.isMaximized() else self.window.showMaximized()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = event.globalPosition().toPoint() - self.window.frameGeometry().topLeft()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag is not None and not self.window.isMaximized():
            self.window.move(event.globalPosition().toPoint() - self._drag)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._toggle_maximize()
        super().mouseDoubleClickEvent(event)


class Preview(QWidget):
    def __init__(self, title: str, icon_name: str, empty_text: str) -> None:
        super().__init__()
        self._array_id: int | None = None
        self._source: QPixmap | None = None
        self.empty_text = empty_text
        col = QVBoxLayout(self)
        col.setContentsMargins(14, 10, 14, 12)
        col.setSpacing(9)
        head = QHBoxLayout()
        head.setSpacing(9)
        icon_label = QLabel()
        from .workspace_widgets import glyph
        icon_label.setPixmap(glyph(icon_name,t.SECONDARY,18).pixmap(QSize(18, 18)))
        icon_label.setFixedSize(18, 18)
        head.addWidget(icon_label)
        head.addWidget(label(title))
        head.addStretch()
        self.badge = label("等待截图", "previewBadge")
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.badge.setMinimumWidth(94)
        head.addWidget(self.badge)
        col.addLayout(head)
        col.addWidget(rule())
        self.image = QLabel()
        self.image.setObjectName("previewImage")
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setMinimumSize(100, 150)
        self.image.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.empty = QWidget()
        self.empty.setObjectName("previewEmpty")
        empty_col = QVBoxLayout(self.empty)
        empty_col.setContentsMargins(0, 0, 0, 0)
        empty_col.setSpacing(12)
        empty_col.addStretch()
        empty_icon = QLabel()
        empty_icon.setPixmap(icon("recognition_empty" if title.startswith("识别") else "location_empty").pixmap(QSize(28, 28)))
        empty_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_col.addWidget(empty_icon)
        self.empty_label = label(empty_text, "muted")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_col.addWidget(self.empty_label)
        empty_col.addStretch()
        self.stack = QStackedWidget()
        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.image)
        col.addWidget(self.stack, 1)
        self._show_empty()

    def _show_empty(self) -> None:
        self.image.setPixmap(QPixmap())
        self.stack.setCurrentWidget(self.empty)

    def set_preview(self, array: np.ndarray | None, badge: str, active: bool) -> None:
        if self.badge.text() != badge or self.badge.property("active") != active:
            self.badge.setText(badge)
            self.badge.setProperty("active", active)
            self.badge.style().unpolish(self.badge)
            self.badge.style().polish(self.badge)
        next_id = id(array) if array is not None else None
        if next_id == self._array_id:
            return
        self._array_id = next_id
        if array is None:
            self._source = None
            self._show_empty()
            return
        try:
            rgb = display_rgb(array)
            height, width = rgb.shape[:2]
            fmt = QImage.Format.Format_RGBA8888 if rgb.shape[2] == 4 else QImage.Format.Format_RGB888
            self._source = QPixmap.fromImage(QImage(rgb.data, width, height, rgb.strides[0], fmt).copy())
            self.image.setText("")
            self.stack.setCurrentWidget(self.image)
            self._rescale()
        except Exception:
            logging.exception("Unable to display ROI preview")
            diagnostic_event("qt_roi_preview_failed")
            self._source = None
            self.image.setText("画面预览不可用")
            self.stack.setCurrentWidget(self.image)

    def _rescale(self) -> None:
        if self._source is not None and not self._source.isNull():
            self.image.setPixmap(self._source.scaled(self.image.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event) -> None:  # noqa: N802
        self._rescale()
        super().resizeEvent(event)


class DisplayRow(QWidget):
    def __init__(self, title: str, minimum: int, maximum: int, formatter, callback) -> None:
        super().__init__()
        self.formatter = formatter
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(11)
        top = QHBoxLayout()
        top.addWidget(label(title))
        top.addStretch()
        self.value_label = label("", "value")
        top.addWidget(self.value_label)
        col.addLayout(top)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(minimum, maximum)
        self.slider.setMinimumHeight(22)
        self.slider.valueChanged.connect(lambda value: (self.value_label.setText(formatter(value)), callback(value)))
        col.addWidget(self.slider)

    def set_value(self, value: int) -> None:
        if self.slider.value() != value:
            self.slider.blockSignals(True)
            self.slider.setValue(value)
            self.slider.blockSignals(False)
        self.value_label.setText(self.formatter(value))


class ActionButton(QPushButton):
    def __init__(self, title: str, icon_name: str) -> None:
        super().__init__()
        self.setMinimumHeight(48)
        inner = QHBoxLayout(self)
        inner.setContentsMargins(15, 0, 14, 0)
        inner.setSpacing(9)
        glyph = QLabel()
        self.glyph = glyph
        self.icon_name = icon_name
        glyph.setPixmap(icon(icon_name).pixmap(QSize(20, 20)))
        glyph.setFixedSize(20, 20)
        glyph.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        inner.addWidget(glyph)
        self.title_label = label(title)
        self.title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.title_label.setStyleSheet("font-size:15px; font-weight:500")
        inner.addWidget(self.title_label)
        inner.addStretch()
        self.shortcut = label("")
        self.shortcut.setMinimumSize(30, 28)
        self.shortcut.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.shortcut.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        inner.addWidget(self.shortcut)

    def update_visual(self, title: str, hotkey: str, *, primary: bool, enabled: bool) -> None:
        from .workspace_widgets import glyph
        self.glyph.setPixmap(glyph(self.icon_name, t.CANVAS if primary and enabled else t.SECONDARY, 20).pixmap(QSize(20,20)))
        self.title_label.setText(title)
        self.shortcut.setText(hotkey)
        self.setEnabled(enabled)
        role = "primary" if primary else "secondary"
        if self.property("role") != role:
            self.setProperty("role", role)
            self.style().unpolish(self)
            self.style().polish(self)
        if primary and enabled:
            self.title_label.setStyleSheet(f"color:{t.CANVAS}; font-size:15px; font-weight:500")
            self.shortcut.setStyleSheet(f"background:{t.ACCENT_PRESSED}; color:{t.TEXT}; border-radius:5px; font-size:12px; font-weight:700")
        else:
            color = t.TEXT if enabled else t.MUTED
            self.title_label.setStyleSheet(f"color:{color}; font-size:15px; font-weight:500")
            self.shortcut.setStyleSheet(f"background:{t.SURFACE}; color:{t.SECONDARY}; border-radius:5px; font-size:12px; font-weight:700")


class MainWindow(QMainWindow):
    def __init__(self, *, remote) -> None:
        super().__init__()
        self.remote = remote
        self.commands = RemoteCommands(remote, self.show_error)
        self.settings_window = None
        from .hud_window import HUDHost
        self.hud = HUDHost(self.commands)
        self._last_state: AppState | None = None
        self._closing = False
        self._connection_lost = False
        self._compact_inspector_open = False
        self.setWindowTitle(APP_NAME)
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setMinimumSize(900, 640)
        self.resize(1200, 800)
        self.setStyleSheet(t.QSS)
        self._build()
        from .update_window import UpdateWindow
        self.update_window = UpdateWindow(self)
        self._state_timer = QTimer(self)
        self._state_timer.setInterval(50)
        self._state_timer.timeout.connect(self.refresh_state)
        self._state_timer.start()
        self.refresh_state()

    def _build(self) -> None:
        from .workspace_main import build
        build(self)

    def _run(self, command) -> None:
        command()
        self.refresh_state()

    def open_settings(self, section="hotkeys") -> None:
        self.navigate(section)

    def navigate(self, section="workbench") -> None:
        from .workspace_widgets import select
        if section not in {'workbench','hotkeys','map_key','display','route','cache'}:
            section='hotkeys'
        from_workbench=self.current_section=='workbench'
        self.current_section=section
        if section=='workbench':
            if self.settings_window:
                self.settings_window.capture=None
                self.settings_window.hide()
            self.commands.settings_focus(False)
            self.workspace_stack.setCurrentWidget(self.workbench_page)
        else:
            if self.settings_window is None:
                from .workspace_settings import WorkspaceSettings
                self.settings_window=WorkspaceSettings(self,self.commands)
                self.workspace_stack.addWidget(self.settings_window)
            if from_workbench and self._last_state is not None:
                self.settings_window.selected_game_mode=self.selected_game_mode
                self.settings_window.route_difficulty=(self.reserved_difficulty if self.selected_game_mode=='phosphorosis'
                                                       else self._last_state.recognition_profile)
            self.settings_window.select_page(section)
            self.workspace_stack.setCurrentWidget(self.settings_window)
            self.settings_window.open()
        for key,item in self.nav_buttons.items():
            select(item,key==('hotkeys' if section=='map_key' else section))

    def select_mode(self, mode) -> None:
        if self._last_state is None or not self._last_state.can_switch_profile:return
        self.commands.preview_mode(mode)

    def select_difficulty(self, difficulty) -> None:
        if self.selected_game_mode=='phosphorosis':
            if self._last_state and self._last_state.can_switch_profile:
                self.commands.set_mode_selection('phosphorosis',difficulty)
        elif self._last_state and self._last_state.can_switch_profile:
            self.commands.set_mode_selection('misfortune',difficulty)

    def refresh_state(self) -> None:
        if self._closing:
            return
        if not self._connection_lost:
            try:
                while self.remote.poll():
                    kind, payload = self.remote.recv()
                    if kind == "state":
                        self._last_state = payload
                    elif kind == "hud_state":
                        self.hud.set_state(payload)
                    elif kind == "phosphorosis_display_receipt":
                        # The HUD state precedes its receipt on this FIFO pipe.
                        self.hud.paint_visible()
                        self.remote.send(('phosphorosis_hud_displayed', (payload,)))
                    elif kind == "settings_result":
                        if self.settings_window is not None:
                            self.settings_window.on_result(payload)
                    elif kind == "notice":
                        self.present_notice(payload)
                    elif kind == "open_settings":
                        self.open_settings(payload)
                    elif kind == "error":
                        self.show_error(str(payload));self.present_notice(dict(level="error",title="操作未完成",message=str(payload)))
            except (EOFError, BrokenPipeError, OSError) as exc:
                self._connection_lost = True
                logging.exception("Qt/backend state channel disconnected")
                diagnostic_event("qt_bridge_disconnected", exception=repr(exc))
                self.show_error("识别服务连接已断开")
        state = self._last_state
        if state is None:
            return
        if self._connection_lost:
            return
        self._last_state = state
        self.hud.update_app_state(state)
        try:
            self._render_state(state)
        except Exception as exc:
            logging.exception("Unable to render Qt application state")
            diagnostic_event("qt_state_render_failed", exception=repr(exc))
            self.show_error(f"界面状态更新失败：{exc}")

    def _render_state(self, state: AppState) -> None:
        names = {
            "ready": ("待识别", t.MUTED),
            "recognizing": ("识别中", t.ACCENT),
            "awaiting_manual_choice": ("等待选择地图", t.WARNING),
            "awaiting_structure_confirmation": ("待确认", t.WARNING),
            "ready_to_locate": ("可定位", t.ACCENT),
            "locating": ("定位中", t.ACCENT),
            "location_success": ("已定位", t.SUCCESS),
            "failed": ("操作失败", t.ERROR),
            "paused": ("已暂停", t.WARNING),
        }
        title, color = names[state.app_status]
        self.state_title.setText(title)
        self.state_dot.setStyleSheet(f"background:{color}; border-radius:4px")
        self.pause_button.setText("恢复" if state.paused else "暂停")
        self.pause_button.setIcon(icon("play" if state.paused else "pause"))
        previous_mode=self.selected_game_mode
        self.selected_game_mode=state.preview_game_mode
        reserved=self.selected_game_mode=='phosphorosis'
        joint=state.joint_state or {}
        if reserved:self.reserved_difficulty=joint.get('difficulty',self.reserved_difficulty)
        self.mode_selector.update_selection(self.selected_game_mode,
            self.reserved_difficulty if reserved else state.recognition_profile,state.can_switch_profile)
        self.mode_pages.setCurrentIndex(1 if reserved else 0)
        self.heading.setText('识别与定位' if reserved else '识别工作台')
        self.pause_button.setEnabled(True)
        if reserved:
            busy=joint.get('busy',False);locked=bool(joint.get('locked_map'));keys=joint.get('hotkeys',{})
            self.joint_status.setText(joint.get('message','正在读取磷光症状态…'))
            self.joint_button.setText(('正在匹配…' if busy else '识别并定位')+'  '+keys.get('observe','G'))
            self.joint_button.setEnabled(bool(joint) and not busy and not state.paused)
            self.joint_confirm_button.setVisible(not locked)
            self.joint_confirm_button.setText('锁定地图  '+keys.get('confirm_map','Enter'))
            self.joint_confirm_button.setEnabled(bool(joint.get('can_confirm')) and not state.paused)
            self.joint_round_button.setVisible(locked)
            self.joint_round_button.setText('新的一局  '+keys.get('new_round','Z'))
            self.joint_round_button.setEnabled(not state.paused)
            self.joint_preview.set_preview(state.joint_image,
                '原始 ROI · 已更新' if state.joint_image is not None else '正在截取' if busy else '等待截图',
                state.joint_image is not None)
            candidates=joint.get('candidates',())
            self.joint_candidates.setText(' / '.join(f'{m} · {f}楼 · {s:.0%}' for m,f,s in candidates[:3])
                +f"   · {joint.get('elapsed_ms',0):.0f} ms" if candidates else f"搜索范围：{joint.get('map_count',0)} 套地图 × 4 层")
            self.joint_note.setText('本局仅搜索已确定地图的四个楼层；进入新局时点击“新的一局”。' if locked else
                '虚像按最高置信候选对齐，尚未锁图。入口相似时继续观察；匹配度不是地图正确率。')
        self.switch_layout_button.setVisible(state.can_switch_layout)
        self.switch_layout_button.setEnabled(state.can_switch_layout)
        self.switch_layout_button.setText('切换布局 '+state.hotkey('switch_layout'))
        if self.settings_window:
            self.settings_window.update_app_state(state)
            if previous_mode!=self.selected_game_mode:
                self.settings_window.set_settings_mode(self.selected_game_mode)
        primary = state.can_locate
        self.recognize_button.update_visual(
            "重新识别" if state.current_map and state.can_recognize else "识别地图",
            state.hotkey("recognize"), primary=state.can_recognize and not primary, enabled=state.can_recognize,
        )
        self.locate_button.update_visual(
            "重新定位" if state.alignment_roi is not None and not state.alignment_stale and state.can_locate else "定位玩家",
            state.hotkey("locate_current_floor"), primary=primary, enabled=state.can_locate,
        )
        self.recognize_button.setToolTip(f"识别地图 · {state.hotkey('recognize')}")
        self.locate_button.setToolTip(f"定位玩家 · {state.hotkey('locate_current_floor')}")
        self.confirm_button.setVisible(state.can_confirm)
        self.confirm_button.update_visual("确认结构", state.hotkey("confirm_structure"), primary=True, enabled=state.can_confirm)
        self.next_action.setVisible(not state.can_confirm)
        if state.app_status == "ready":
            self.next_action.setText("先识别地图")
        elif state.app_status == "awaiting_manual_choice":
            self.next_action.setText("请在小抄中选择")
        elif state.app_status == "paused":
            self.next_action.setText("恢复后继续")
        elif state.app_status == "failed":
            self.next_action.setText("查看下方错误并重试")
        elif state.can_locate:
            self.next_action.setText("识别 ROI 已固定")
        else:
            self.next_action.setText("")
        self.result_title.setText("厄运之女 · "+state.recognition_result)
        self.result_title.setToolTip(state.recognition_detail)
        self.recognition_preview.set_preview(
            state.recognition_roi,
            "已固定" if state.recognition_locked else "待确认" if state.recognition_roi is not None else "等待截图",
            state.recognition_locked,
        )
        self.alignment_preview.set_preview(
            state.alignment_roi,
            "上次定位" if state.alignment_stale else "已更新" if state.alignment_roi is not None else "等待定位",
            state.alignment_roi is not None and not state.alignment_stale,
        )
        self.alpha_row.set_value(round(state.cheatsheet_alpha * 100))
        self.size_row.set_value(round(state.cheatsheet_size * 100))
        self.route_row.set_value(round(state.route_overlay_alpha * 100))
        self.service_label.setText("识别服务就绪" if state.cnn_enabled else "识别模型未就绪")
        self.service_dot.setStyleSheet(f"background:{t.SUCCESS if state.cnn_enabled else t.ERROR}; border-radius:4px")
        if state.app_status == "ready" and state.status_message.startswith("已加载 "):
            footer = f"{state.template_count} 张模板 · CNN {'已启用' if state.cnn_enabled else '未启用'}"
        else:
            footer = state.status_message
        if state.hud_state == "visible":
            footer = f"小抄已显示 · {footer}"
        if state.overlay_state == "visible":
            footer = f"路线图已显示 · {footer}"
        if reserved:
            self.service_label.setText('磷光症 · 几何匹配')
            footer=joint.get('message','等待地图观察')
        else:
            self.service_label.setText('本地运行' if state.cnn_enabled else '识别模型未就绪')
        self.status_message.setText(footer)
        self.status_message.setToolTip(state.status_message)
        self.status_message.setStyleSheet(f"color:{t.ERROR if state.error_state else t.SECONDARY}")

    def present_notice(self,payload):
        from .dialogs import backend_notice
        key=(payload.get('title'),payload.get('message'))
        current=getattr(self,'_notice_dialog',None)
        if current is not None:
            try:
                if current.isVisible() and getattr(self,'_notice_key',None)==key:return
            except RuntimeError:pass
        self._notice_key=key;self._notice_dialog=backend_notice(self,payload)

    def show_error(self, message: str) -> None:
        self.status_message.setText(message)
        self.status_message.setStyleSheet(f"color:{t.ERROR}")
        self.status_message.setToolTip(message)

    def _toggle_compact_inspector(self) -> None:
        self.navigate('display' if self.current_section=='workbench' else 'workbench')

    def _apply_compact_layout(self) -> None:
        self.sidebar.setFixedWidth(180 if self.width()<1050 else 204)

    def resizeEvent(self, event) -> None:  # noqa: N802
        if hasattr(self,'sidebar'):self._apply_compact_layout()
        if hasattr(self,'resize_grip'):
            self.resize_grip.move(self.width()-16,self.height()-16)
            self.resize_grip.raise_()
        super().resizeEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        studio=getattr(self,'route_studio',None)
        worker=getattr(studio,'worker',None)
        if worker is not None and worker.isRunning():
            event.ignore()
            studio.request_stop(self.close)
            return
        if not self._closing:
            self._closing = True
            self._state_timer.stop()
            if self.settings_window is not None:
                self.settings_window.close()
            self.hud.close()
            self.commands.shutdown()
        super().closeEvent(event)
