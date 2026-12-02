from __future__ import annotations

from types import SimpleNamespace
from multiprocessing import Pipe
import os

import numpy as np
import pytest

from src.ui_adapter.app_state import snapshot
from src.ui_adapter.ui_commands import UICommands
from src.ui_adapter.bridge import run_backend_bridge


class Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def backend_state():
    state = SimpleNamespace(
        _program_paused=False,
        _recognition_running=False,
        _manual_map_select_active=False,
        _recognition_confirm_pending=False,
        _side_door_structure_confirmed=False,
        _active_route_overlay_request_id=None,
        _recognition_preview_roi=None,
        _alignment_preview_roi=None,
        _alignment_preview_stale=False,
        _recognition_preview_locked=False,
        status_var=Value("已加载 28 张地图模板"),
        result_var=Value("尚未识别"),
        last_summary=None,
        _active_floor_suffix="1st",
        recognition_profile=SimpleNamespace(key="difficulty"),
        _hotkeys={"recognize": "Z", "locate_current_floor": "G"},
        route_overlay=SimpleNamespace(_visible=False),
        cheatsheet=SimpleNamespace(window=SimpleNamespace(winfo_viewable=lambda: False)),
        cheatsheet_alpha_var=Value(0.49),
        cheatsheet_size_var=Value(0.85),
        route_overlay_alpha_var=Value(0.34),
        map_db=SimpleNamespace(templates=list(range(28))),
        cnn_classifier=object(),
        _active_route_layout_id=lambda: "map_04_01",
        _has_multiple_route_layouts=lambda: True,
    )
    return state


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, "ready"),
        ({"_program_paused": True}, "paused"),
        ({"_recognition_running": True}, "recognizing"),
        ({"_manual_map_select_active": True}, "awaiting_manual_choice"),
        ({"_recognition_confirm_pending": True}, "awaiting_structure_confirmation"),
        ({"_side_door_structure_confirmed": True}, "ready_to_locate"),
        ({"_side_door_structure_confirmed": True, "_active_route_overlay_request_id": 7}, "locating"),
        ({"status_var": Value("识别失败：没有游戏窗口")}, "failed"),
    ],
)
def test_state_projection(changes, expected):
    backend = backend_state()
    for name, value in changes.items():
        setattr(backend, name, value)
    state = snapshot(backend)
    assert state.app_status == expected
    assert state.hotkey("recognize") == "Z"


def test_roi_state_keeps_previous_location_separate_from_new_recognition():
    backend = backend_state()
    recognition = np.zeros((12, 20, 3), dtype=np.uint8)
    alignment = np.ones((15, 25, 3), dtype=np.uint8)
    backend._recognition_preview_roi = recognition
    backend._alignment_preview_roi = alignment
    backend._alignment_preview_stale = True
    state = snapshot(backend)
    assert state.recognition_roi is recognition
    assert state.alignment_roi is alignment
    assert state.alignment_stale
    backend._recognition_confirm_pending = True
    assert snapshot(backend).alignment_stale
    backend._recognition_confirm_pending = False
    backend._side_door_structure_confirmed = True
    backend._recognition_preview_locked = True
    state = snapshot(backend)
    assert state.app_status == "ready_to_locate"
    assert state.recognition_locked
    assert state.alignment_stale
    backend._alignment_preview_stale = False
    assert snapshot(backend).app_status == "location_success"
    assert not snapshot(backend).alignment_stale
    assert state.can_locate


def test_commands_forward_without_copying_business_logic():
    calls = []
    backend = backend_state()
    backend.request_recognition_start = lambda from_hotkey: calls.append(("recognize", from_hotkey))
    backend._trigger_hotkey_action = lambda action: calls.append(("hotkey", action))
    backend._request_map_location_after_toggle = lambda floor: calls.append(("locate", floor))
    backend._toggle_program_paused = lambda: calls.append(("pause",))
    backend._switch_recognition_profile = lambda profile: calls.append(("profile", profile))
    backend._on_cheatsheet_alpha_change = lambda value: calls.append(("alpha", value))
    backend._on_cheatsheet_size_change = lambda value: calls.append(("size", value))
    backend._on_route_overlay_alpha_change = lambda value: calls.append(("route", value))
    backend.save_cheatsheet_settings = lambda: calls.append(("save",))
    backend._accept_recognized_side_door_structure = lambda: calls.append(("confirm",))
    backend._reject_recognized_side_door_structure = lambda: calls.append(("reject",))
    backend.confirm_manual_map_choice = lambda value: calls.append(("map", value))
    backend.cycle_side_door_layout = lambda: calls.append(("layout",))
    backend.open_settings_window = lambda: calls.append(("settings",))
    backend.open_copyright_statement = lambda: calls.append(("copyright",))
    backend._shutdown_application = lambda: calls.append(("shutdown",))
    commands = UICommands(backend, lambda error: pytest.fail(error))
    commands.recognize()
    commands.locate()
    commands.locate_second_floor()
    commands.toggle_pause()
    commands.set_profile("nightmare")
    commands.set_cheatsheet_alpha(0.5)
    commands.set_cheatsheet_size(1.1)
    commands.set_route_overlay_alpha(0.6)
    commands.save_display_settings()
    commands.confirm_structure()
    commands.reject_structure()
    commands.choose_ambiguous_map("map_04")
    commands.switch_layout()
    commands.open_settings()
    commands.open_copyright()
    commands.shutdown()
    assert calls == [
        ("recognize", True), ("hotkey", "locate_current_floor"), ("locate", "2nd"),
        ("pause",), ("profile", "nightmare"), ("alpha", ""), ("size", ""),
        ("route", ""), ("save",), ("confirm",), ("reject",), ("map", "map_04"),
        ("layout",), ("settings",), ("copyright",), ("shutdown",),
    ]
    assert backend.cheatsheet_alpha_var.get() == 0.5
    assert backend.cheatsheet_size_var.get() == 1.1
    assert backend.route_overlay_alpha_var.get() == 0.6


def test_process_bridge_dispatches_command_and_publishes_real_state():
    ui_connection, backend_connection = Pipe(duplex=True)
    backend = backend_state()
    scheduled = []
    backend.after = lambda _delay, callback: scheduled.append(callback)
    backend.winfo_exists = lambda: True
    backend._toggle_program_paused = lambda: setattr(backend, "_program_paused", not backend._program_paused)
    try:
        run_backend_bridge(backend, backend_connection)
        ui_connection.send(("toggle_pause", ()))
        scheduled.pop(0)()
        kind, state = ui_connection.recv()
        assert kind == "state"
        assert backend._program_paused
        assert state.app_status == "paused"
        assert not state.can_recognize
        assert not state.can_locate
    finally:
        ui_connection.close()
        backend_connection.close()


def test_qt_main_window_consumes_state_and_keeps_compact_settings_accessible():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from src.presentation.qt.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    # State rendering is synchronous; real Pipe transport is covered above.
    # Sending image payloads before reading blocks on Windows' small pipe buffer.
    class RenderConnection:
        def __init__(self):self.incoming=[]
        def poll(self):return bool(self.incoming)
        def recv(self):return self.incoming.pop(0)
        def send(self,value):
            if value[0]=='state':self.incoming.append(value)
        def close(self):pass
    qt_connection=backend_connection=RenderConnection()
    window = MainWindow(remote=qt_connection)
    try:
        window.show()
        ready = snapshot(backend_state())
        backend_connection.send(("state", ready))
        window.refresh_state()
        assert window.recognize_button.isEnabled()
        assert not window.locate_button.isEnabled()
        assert window.state_title.text() == "待识别"

        backend = backend_state()
        backend._recognition_confirm_pending = True
        backend._recognition_preview_roi = np.zeros((24, 48, 3), dtype=np.uint8)
        backend.last_summary = SimpleNamespace(best=SimpleNamespace(map_id="map_04"))
        backend.result_var = Value("噩梦 04 · 待确认")
        backend_connection.send(("state", snapshot(backend)))
        window.refresh_state()
        assert window.state_title.text() == "待确认"
        assert window.confirm_button.isVisible()
        assert not window.locate_button.isEnabled()
        assert window.recognition_preview.badge.text() == "待确认"
        assert not window.recognition_preview.image.pixmap().isNull()

        backend._recognition_confirm_pending = False
        backend._side_door_structure_confirmed = True
        backend._recognition_preview_locked = True
        backend_connection.send(("state", snapshot(backend)))
        window.refresh_state()
        assert window.locate_button.isEnabled()
        assert not window.confirm_button.isVisible()
        assert window.recognition_preview.badge.text() == "已固定"

        backend._alignment_preview_roi = np.ones((24, 48, 3), dtype=np.uint8)
        backend_connection.send(("state", snapshot(backend)))
        window.refresh_state()
        assert window.state_title.text() == "已定位"
        assert window.alignment_preview.badge.text() == "已更新"

        backend._side_door_structure_confirmed = False
        backend._recognition_confirm_pending = True
        backend._alignment_preview_stale = True
        backend_connection.send(("state", snapshot(backend)))
        window.refresh_state()
        assert window.alignment_preview.badge.text() == "上次定位"

        backend._recognition_confirm_pending = False
        backend._manual_map_select_active = True
        backend_connection.send(("state", snapshot(backend)))
        window.refresh_state()
        assert window.state_title.text() == "等待选择地图"
        assert not window.recognize_button.isEnabled()

        backend._manual_map_select_active = False
        backend._side_door_structure_confirmed = True
        backend._active_route_overlay_request_id = 8
        backend_connection.send(("state", snapshot(backend)))
        window.refresh_state()
        assert window.state_title.text() == "定位中"
        assert not window.locate_button.isEnabled()

        backend._active_route_overlay_request_id = None
        backend._program_paused = True
        backend_connection.send(("state", snapshot(backend)))
        window.refresh_state()
        assert window.state_title.text() == "已暂停"
        assert not window.recognize_button.isEnabled()
        assert not window.locate_button.isEnabled()

        backend._program_paused = False
        backend._side_door_structure_confirmed = False
        backend.status_var = Value("识别失败：无游戏窗口")
        backend.result_var = Value("识别失败")
        backend_connection.send(("state", snapshot(backend)))
        window.refresh_state()
        assert window.state_title.text() == "操作失败"
        assert window.recognize_button.isEnabled()

        window.resize(900, 640)
        app.processEvents()
        assert window.workbench.isVisible()
        assert window.inspector.isVisible()
        window.nav_buttons['display'].click()
        app.processEvents()
        assert window.settings_window.isVisible()
        assert window.settings_window.page=='display'
        assert not window.workbench.isVisible()

        window.resize(1120, 760)
        window.nav_buttons['workbench'].click()
        app.processEvents()
        assert window.inspector.isVisible()
        assert window.workbench.isVisible()
    finally:
        window.close()
        qt_connection.close()
        backend_connection.close()
