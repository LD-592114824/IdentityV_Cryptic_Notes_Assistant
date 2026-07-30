from __future__ import annotations

import ctypes
import queue
import sys
import threading
import time
from ctypes import wintypes


class GlobalHotkeyListener:
    """Receive one Windows system-wide hotkey on a dedicated message thread."""

    WM_HOTKEY = 0x0312
    WM_QUIT = 0x0012
    PM_NOREMOVE = 0x0000
    MOD_NOREPEAT = 0x4000
    HOTKEY_ID = 0x4D47

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._registered = False
        self._last_error = 0
        self._ready = threading.Event()
        self._events: queue.SimpleQueue[float] = queue.SimpleQueue()

    @property
    def registered(self) -> bool:
        return self._registered

    @property
    def last_error(self) -> int:
        return self._last_error

    def start(self, virtual_key: int, *, timeout: float = 1.0) -> bool:
        self.stop()
        if not sys.platform.startswith("win"):
            return False
        self._ready.clear()
        self._last_error = 0
        self._registered = False
        self._thread = threading.Thread(
            target=self._run,
            args=(int(virtual_key),),
            name="realtime-global-hotkey",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait(max(0.05, float(timeout)))
        return self._registered

    def _run(self, virtual_key: int) -> None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.PeekMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG),
            wintypes.HWND,
            wintypes.UINT,
            wintypes.UINT,
            wintypes.UINT,
        ]
        user32.GetMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG),
            wintypes.HWND,
            wintypes.UINT,
            wintypes.UINT,
        ]
        user32.RegisterHotKey.argtypes = [
            wintypes.HWND,
            ctypes.c_int,
            wintypes.UINT,
            wintypes.UINT,
        ]
        user32.RegisterHotKey.restype = wintypes.BOOL
        user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD
        message = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(message), None, 0, 0, self.PM_NOREMOVE)
        self._thread_id = int(kernel32.GetCurrentThreadId())
        registered = bool(
            user32.RegisterHotKey(
                None,
                self.HOTKEY_ID,
                self.MOD_NOREPEAT,
                int(virtual_key),
            )
        )
        self._registered = registered
        if not registered:
            self._last_error = int(ctypes.get_last_error())
        self._ready.set()
        if not registered:
            self._thread_id = None
            return
        try:
            while True:
                result = int(user32.GetMessageW(ctypes.byref(message), None, 0, 0))
                if result <= 0:
                    break
                if (
                    int(message.message) == self.WM_HOTKEY
                    and int(message.wParam) == self.HOTKEY_ID
                ):
                    self._events.put(time.monotonic())
        finally:
            user32.UnregisterHotKey(None, self.HOTKEY_ID)
            self._registered = False
            self._thread_id = None

    def pop_triggered(self) -> int:
        count = 0
        while True:
            try:
                self._events.get_nowait()
            except queue.Empty:
                return count
            count += 1

    def stop(self, timeout: float = 1.0) -> None:
        thread, self._thread = self._thread, None
        thread_id = self._thread_id
        if (
            thread is not None
            and thread.is_alive()
            and thread_id is not None
            and sys.platform.startswith("win")
        ):
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.PostThreadMessageW(
                wintypes.DWORD(thread_id),
                self.WM_QUIT,
                0,
                0,
            )
            if thread is not threading.current_thread():
                thread.join(max(0.05, float(timeout)))
        self._registered = False
        self._thread_id = None

    def post_test_hotkey(self) -> bool:
        """Post WM_HOTKEY to the listener queue for a native smoke test."""

        if self._thread_id is None or not sys.platform.startswith("win"):
            return False
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        return bool(
            user32.PostThreadMessageW(
                wintypes.DWORD(self._thread_id),
                self.WM_HOTKEY,
                self.HOTKEY_ID,
                0,
            )
        )
