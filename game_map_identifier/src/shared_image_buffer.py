"""One idle shared image allocation, leased until the worker completes."""
from __future__ import annotations

from contextlib import contextmanager
from multiprocessing import shared_memory
from threading import Lock

import numpy as np


class SharedImageBuffer:
    def __init__(self, max_idle_bytes: int = 16 * 1024 * 1024) -> None:
        self._max_idle_bytes = max_idle_bytes
        self._idle = None
        self._closed = False
        self._lock = Lock()

    @staticmethod
    def _dispose(memory) -> None:
        memory.close()
        try:
            memory.unlink()
        except FileNotFoundError:
            pass

    @contextmanager
    def image(self, image_data: np.ndarray):
        image = np.asarray(image_data)
        with self._lock:
            memory, self._idle = self._idle, None
        if memory is not None and memory.size < image.nbytes:
            self._dispose(memory)
            memory = None
        if memory is None:
            memory = shared_memory.SharedMemory(create=True, size=image.nbytes)
        try:
            # Copy even strided ROIs directly to the leased contiguous view.
            np.ndarray(image.shape, dtype=image.dtype, buffer=memory.buf)[:] = image
            yield memory, {
                "name": memory.name, "shape": list(image.shape),
                "dtype": image.dtype.str, "nbytes": image.nbytes,
            }
        finally:
            with self._lock:
                retain = not self._closed and self._idle is None and memory.size <= self._max_idle_bytes
                if retain:
                    self._idle = memory
            if not retain:
                self._dispose(memory)

    def close(self) -> None:
        # An active lease remains valid until its own finally block; worker
        # cancellation must not invalidate the input while it is being read.
        with self._lock:
            self._closed = True
            memory, self._idle = self._idle, None
        if memory is not None:
            self._dispose(memory)
