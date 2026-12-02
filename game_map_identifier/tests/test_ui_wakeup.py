import sys
import threading
from queue import Queue

import pytest

from src.ui_wakeup import make_ui_wakeup


def test_headless_backend_uses_timer_fallback():
    assert make_ui_wakeup(object(), lambda: None) is None


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows message-loop integration')
def test_notification_runs_on_tk_owner_coalesces_and_closes():
    import tkinter as tk
    root=tk.Tk();root.withdraw()
    owner=threading.get_ident();calls=[];posted=Queue()
    def ready():
        calls.append(threading.get_ident())
        root.after_idle(root.quit)
    wake=make_ui_wakeup(root,ready)
    assert wake is not None
    try:
        def worker():
            for _ in range(30):
                posted.put(wake.notify())
        thread=threading.Thread(target=worker)
        thread.start();thread.join(timeout=2)
        assert not thread.is_alive()  # Posting never waits for Tcl to run.
        assert all(posted.get_nowait() for _ in range(30))
        timeout=root.after(2000,root.quit)
        root.mainloop();root.after_cancel(timeout)
        assert calls and set(calls) == {owner}
        received = len(calls)
        assert wake.notify()
        wake.close();wake.close()
        root.update()
        assert len(calls) == received and not wake.notify()
    finally:
        wake.close();root.destroy()
