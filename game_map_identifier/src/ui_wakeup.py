"""Nonblocking completion wakeup using threaded Tcl's own event queue.

Workers set an Event. One daemon sender marshals a virtual event through
Tkinter; the bound handler runs on Tk's owner thread. Separating the sender
from the match pool avoids shutdown deadlocks while the UI joins that pool.
"""
from __future__ import annotations

import logging
import threading
from uuid import uuid4


class TkUIWakeup:
    def __init__(self, backend, callback):
        self._backend = backend
        self._callback = callback
        self._owner = threading.get_ident()
        self._lock = threading.Lock()
        self._closed = False
        self._signal = threading.Event()
        self._name = '<<MapAssistantReady_' + uuid4().hex + '>>'
        self._binding = backend.bind(self._name, self._dispatch, add='+')
        self._thread = threading.Thread(target=self._send, name='phosphorosis-ui-wakeup', daemon=True)
        self._thread.start()

    def notify(self):
        with self._lock:
            if self._closed:
                return False
            self._signal.set()
            return True

    def _send(self):
        while True:
            self._signal.wait()
            self._signal.clear()
            with self._lock:
                if self._closed:
                    return
            try:
                # Threaded Tkinter marshals this command to its owning Tcl
                # thread. No UI work is performed by the sender itself.
                self._backend.event_generate(self._name, when='tail')
            except Exception:
                with self._lock:
                    if self._closed:
                        return
                logging.exception('UI wakeup failed; timer safety net remains active')

    def _dispatch(self, _event):
        with self._lock:
            if self._closed:
                return
        self._callback()

    def close(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError('UI wakeup must be closed on its owner thread')
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._signal.set()
        self._backend.unbind(self._name, self._binding)
        # Never join a sender that may be waiting for this Tcl event loop.
        # It is a daemon and stops as soon as the pending marshal is released.


def make_ui_wakeup(backend, callback):
    if not hasattr(backend, 'tk'):
        return None
    try:
        if not int(backend.tk.call('set', 'tcl_platform(threaded)')):
            return None
        return TkUIWakeup(backend, callback)
    except Exception:
        logging.exception('UI wakeup unavailable; retaining timer completion checks')
        return None
