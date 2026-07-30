from __future__ import annotations

import sys
import time

import pytest

from src.global_hotkey import GlobalHotkeyListener


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows global hotkey")
def test_listener_receives_thread_hotkey_message_without_window_focus() -> None:
    listener = GlobalHotkeyListener()
    if not listener.start(0x7A):  # F11, isolated for this short native test.
        pytest.skip(f"F11 is already registered (error={listener.last_error})")
    try:
        assert listener.post_test_hotkey()
        deadline = time.monotonic() + 1.0
        while listener.pop_triggered() == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert time.monotonic() < deadline
    finally:
        listener.stop()
