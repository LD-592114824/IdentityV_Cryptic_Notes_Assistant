from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .fast_motion_tracker import FastMotionTracker, MotionEstimate
from .location_capture import CaptureGeometry


@dataclass(frozen=True)
class FastFrame:
    sequence: int
    timestamp: float
    frame: np.ndarray
    geometry: CaptureGeometry
    motion: MotionEstimate
    capture_ms: float
    tracking_ms: float


@dataclass(frozen=True)
class FrameLoopMetrics:
    fps: float
    capture_ms: float
    tracking_ms: float
    sequence: int


class RealtimeFrameLoop:
    """Capture and track continuously while publishing only the newest frame."""

    def __init__(
        self,
        capture: Callable[[], tuple[np.ndarray, CaptureGeometry]],
        *,
        tracker: FastMotionTracker | None = None,
        target_fps: float = 40.0,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._capture = capture
        self._tracker = tracker or FastMotionTracker()
        self._target_fps = max(1.0, float(target_fps))
        self._clock = clock
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: FastFrame | None = None
        self._error: BaseException | None = None
        self._timestamps: deque[float] = deque(maxlen=160)
        self._capture_times: deque[float] = deque(maxlen=160)
        self._tracking_times: deque[float] = deque(maxlen=160)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="realtime-map-capture",
            daemon=True,
        )
        self._thread.start()

    def latest(self, after_sequence: int = 0) -> FastFrame | None:
        with self._lock:
            if self._latest is None or self._latest.sequence <= int(after_sequence):
                return None
            return self._latest

    def error(self) -> BaseException | None:
        with self._lock:
            return self._error

    def metrics(self) -> FrameLoopMetrics:
        with self._lock:
            timestamps = list(self._timestamps)
            captures = list(self._capture_times)
            tracking = list(self._tracking_times)
            sequence = 0 if self._latest is None else self._latest.sequence
        fps = 0.0
        if len(timestamps) >= 2 and timestamps[-1] > timestamps[0]:
            fps = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
        return FrameLoopMetrics(
            fps=fps,
            capture_ms=float(np.mean(captures)) if captures else 0.0,
            tracking_ms=float(np.mean(tracking)) if tracking else 0.0,
            sequence=sequence,
        )

    def _run(self) -> None:
        interval = 1.0 / self._target_fps
        next_deadline = self._clock()
        sequence = 0
        try:
            while not self._stop_event.is_set():
                capture_started = self._clock()
                frame, geometry = self._capture()
                captured_at = self._clock()
                motion = self._tracker.update(frame)
                tracked_at = self._clock()
                sequence += 1
                packet = FastFrame(
                    sequence=sequence,
                    timestamp=tracked_at,
                    frame=frame,
                    geometry=geometry,
                    motion=motion,
                    capture_ms=(captured_at - capture_started) * 1000.0,
                    tracking_ms=(tracked_at - captured_at) * 1000.0,
                )
                with self._lock:
                    self._latest = packet
                    self._error = None
                    self._timestamps.append(tracked_at)
                    self._capture_times.append(packet.capture_ms)
                    self._tracking_times.append(packet.tracking_ms)
                next_deadline += interval
                delay = next_deadline - self._clock()
                if delay <= -interval:
                    next_deadline = self._clock()
                    delay = 0.0
                if delay > 0:
                    self._stop_event.wait(delay)
        except BaseException as exc:
            with self._lock:
                self._error = exc
        finally:
            close = getattr(self._capture, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def stop(self, timeout: float = 1.5) -> None:
        self._stop_event.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(0.0, float(timeout)))


def relative_motion(older: FastFrame, newer: FastFrame) -> np.ndarray | None:
    if older.motion.epoch != newer.motion.epoch:
        return None
    try:
        return newer.motion.cumulative @ np.linalg.inv(older.motion.cumulative)
    except np.linalg.LinAlgError:
        return None


def propagate_localizer_hint(
    *,
    position: tuple[float, float],
    scale: float,
    observation_bbox: tuple[int, int, int, int],
    motion: np.ndarray,
) -> tuple[tuple[float, float], float]:
    """Move a localizer pose through a no-rotation ROI-space motion matrix."""

    transform = np.asarray(motion, dtype=np.float64)
    if transform.shape != (3, 3):
        raise ValueError("motion matrix must be 3x3")
    frame_scale = float((transform[0, 0] + transform[1, 1]) * 0.5)
    if not np.isfinite(transform).all() or frame_scale <= 0:
        raise ValueError("motion matrix must be a finite positive similarity")
    next_scale = float(scale) / frame_scale
    bbox_x, bbox_y = float(observation_bbox[0]), float(observation_bbox[1])
    tx, ty = float(transform[0, 2]), float(transform[1, 2])
    next_position = (
        float(position[0]) + (next_scale - float(scale)) * bbox_x - next_scale * tx,
        float(position[1]) + (next_scale - float(scale)) * bbox_y - next_scale * ty,
    )
    return next_position, next_scale
