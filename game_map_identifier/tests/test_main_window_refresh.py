from __future__ import annotations

import threading
from types import SimpleNamespace

from src.gui import GameMapIdentifierGUI


def test_main_window_refresh_coalesces_pending_renders() -> None:
    scheduled = []
    renders = []
    harness = SimpleNamespace(
        _main_controls_initialized=True,
        _main_controls_render_pending=False,
        _main_controls_render_after_id=None,
        after=lambda delay, callback: scheduled.append((delay, callback)) or "after-1",
        _render_main_window_controls=lambda: renders.append("rendered"),
    )
    harness._run_scheduled_main_controls_render = lambda: GameMapIdentifierGUI._run_scheduled_main_controls_render(harness)

    GameMapIdentifierGUI._refresh_main_window_controls(harness)
    GameMapIdentifierGUI._refresh_main_window_controls(harness)
    GameMapIdentifierGUI._refresh_main_window_controls(harness)

    assert len(scheduled) == 1
    assert scheduled[0][0] == 120
    scheduled[0][1]()
    assert renders == ["rendered"]
    assert not harness._main_controls_render_pending
    assert harness._main_controls_render_after_id is None


def test_close_monitor_signal_is_consumed_by_main_hotkey_poll() -> None:
    cancelled = []
    close_event = threading.Event()
    close_event.set()
    harness = SimpleNamespace(
        _is_game_map_toggle_down=lambda: False,
        _is_global_key_down=lambda _key: False,
        _route_overlay_dismiss_key_down=False,
        _route_overlay_escape_key_down=False,
        _route_overlay_close_requested=close_event,
        _route_overlay_close_detected_request_id=17,
        _active_route_overlay_request_id=None,
        _route_overlay_visible_request_id=17,
        _route_overlay_dismiss_armed=True,
        _cancel_route_overlay_generation=lambda: cancelled.append(True),
        _route_overlay_cancel_reason="unspecified",
    )

    GameMapIdentifierGUI._poll_route_overlay_dismiss_key(harness)

    assert cancelled == [True]
    assert harness._route_overlay_cancel_reason == "close_monitor"
    assert not close_event.is_set()
