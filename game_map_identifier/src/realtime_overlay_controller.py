from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Protocol

import numpy as np

from .location_capture import CaptureGeometry
from .route_transform import compose_screen_from_route_matrix
from .transform_stabilizer import TransformStabilizer


class OverlayState(str, Enum):
    NORMAL = "normal"
    ACQUIRING = "acquiring"
    TRACKING = "tracking"
    PAUSED_NOT_VISIBLE = "paused_not_visible"
    STOPPING = "stopping"


class Scheduler(Protocol):
    def call_later(self, delay_ms: int, callback: Callable[[], None]) -> Any: ...

    def cancel(self, token: Any) -> None: ...


class CheatsheetAdapter(Protocol):
    def snapshot(self) -> Any: ...

    def hide(self) -> None: ...

    def restore(self, snapshot: Any) -> None: ...


@dataclass(frozen=True)
class TrackingContext:
    map_id: str
    tracker_config: dict
    route_image: np.ndarray
    template_from_route: np.ndarray
    capture: Callable[[], tuple[np.ndarray, CaptureGeometry]]
    opacity: float = 0.62
    revision: str = ""

    @property
    def identity(self) -> tuple[str, str]:
        return self.map_id, self.revision


class RealtimeOverlayController:
    """Own the realtime mode lifecycle while keeping Tk and CV details isolated."""

    def __init__(
        self,
        *,
        scheduler: Scheduler,
        tracker,
        overlay_factory: Callable[[np.ndarray], Any],
        cheatsheet: CheatsheetAdapter,
        stabilizer: TransformStabilizer | None = None,
        interval_ms: int = 180,
        bad_frames_to_hide: int = 3,
        good_frames_to_show: int = 2,
        max_worker_failures: int = 6,
    ) -> None:
        self._scheduler = scheduler
        self._tracker = tracker
        self._overlay_factory = overlay_factory
        self._cheatsheet = cheatsheet
        self._stabilizer = stabilizer or TransformStabilizer()
        self._interval_ms = max(50, int(interval_ms))
        self._bad_frames_to_hide = max(1, int(bad_frames_to_hide))
        self._good_frames_to_show = max(1, int(good_frames_to_show))
        self._max_worker_failures = max(1, int(max_worker_failures))
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="map-overlay")
        self._state = OverlayState.NORMAL
        self._context: TrackingContext | None = None
        self._overlay = None
        self._snapshot = None
        self._timer = None
        self._future: Future | None = None
        self._cycle_started_at: float | None = None
        self._generation = 0
        self._good_frames = 0
        self._bad_frames = 0
        self._worker_failures = 0
        self._ever_good = False

    @property
    def state(self) -> OverlayState:
        return self._state

    @property
    def active(self) -> bool:
        return self._state != OverlayState.NORMAL

    @property
    def generation(self) -> int:
        return self._generation

    def toggle(self, context: TrackingContext | None = None) -> None:
        if self.active:
            self.stop()
        elif context is not None:
            self.start(context)
        else:
            raise ValueError("tracking context is required to start realtime mode")

    def start(self, context: TrackingContext) -> None:
        if self.active:
            self.update_context(context)
            return
        self._snapshot = self._cheatsheet.snapshot()
        self._cheatsheet.hide()
        try:
            self._begin_context(context)
        except Exception:
            self._cleanup_runtime()
            self._restore_normal()
            raise
        self._schedule(0)

    def _begin_context(self, context: TrackingContext) -> None:
        self._generation += 1
        self._context = context
        self._overlay = self._overlay_factory(context.route_image)
        self._stabilizer.reset()
        self._good_frames = 0
        self._bad_frames = 0
        self._worker_failures = 0
        self._ever_good = False
        self._tracker.start_session(context.map_id, context.tracker_config)
        self._state = OverlayState.ACQUIRING

    def update_context(self, context: TrackingContext) -> None:
        if not self.active:
            return
        if self._context is not None and self._context.identity == context.identity:
            self._context = context
            return
        self._cancel_timer()
        # A running operation cannot be force-cancelled safely. Detach it; its
        # generation is now stale and the single-thread executor will serialize
        # the new context behind it without allowing a UI result to leak through.
        self._future = None
        self._generation += 1
        try:
            self._tracker.stop_session()
        finally:
            if self._overlay is not None:
                self._overlay.destroy()
                self._overlay = None
        try:
            self._begin_context(context)
        except Exception:
            self._cleanup_runtime()
            self._restore_normal()
            raise
        self._schedule(0)

    def _schedule(self, delay_ms: int | None = None) -> None:
        self._cancel_timer()
        if self.active:
            self._timer = self._scheduler.call_later(
                self._interval_ms if delay_ms is None else delay_ms,
                self._tick,
            )

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            try:
                self._scheduler.cancel(self._timer)
            except Exception:
                pass
            self._timer = None

    def _tick(self) -> None:
        self._timer = None
        if not self.active or self._future is not None:
            return
        generation = self._generation
        self._cycle_started_at = time.monotonic()
        self._future = self._executor.submit(self._run_cycle)
        self._timer = self._scheduler.call_later(10, lambda: self._poll_future(generation))

    def _poll_future(self, generation: int) -> None:
        self._timer = None
        future = self._future
        if future is None:
            return
        if not future.done():
            self._timer = self._scheduler.call_later(10, lambda: self._poll_future(generation))
            return
        self._future = None
        try:
            result, geometry = future.result()
        except Exception as exc:
            self._apply_failure(generation, exc)
        else:
            self._apply_result(generation, result, geometry)
        if self.active:
            elapsed_ms = (
                (time.monotonic() - self._cycle_started_at) * 1000.0
                if self._cycle_started_at is not None
                else float(self._interval_ms)
            )
            self._schedule(max(0, int(round(self._interval_ms - elapsed_ms))))

    def _run_cycle(self) -> tuple[dict, CaptureGeometry]:
        context = self._context
        if context is None:
            raise RuntimeError("realtime context is unavailable")
        frame, geometry = context.capture()
        response = self._tracker.track_frame(frame)
        result = response.get("result")
        if not isinstance(result, dict):
            raise RuntimeError("realtime worker returned no tracking result")
        return result, geometry

    def process_once(self) -> None:
        """Run one cycle synchronously; used by tests and diagnostics."""
        generation = self._generation
        try:
            result, geometry = self._run_cycle()
        except Exception as exc:
            self._apply_failure(generation, exc)
        else:
            self._apply_result(generation, result, geometry)

    @staticmethod
    def _tuple(value, length: int, caster=float):
        if not isinstance(value, (list, tuple)) or len(value) < length:
            return None
        try:
            return tuple(caster(item) for item in value[:length])
        except (TypeError, ValueError):
            return None

    def _apply_result(self, generation: int, result: dict, geometry: CaptureGeometry) -> None:
        if generation != self._generation or not self.active:
            return
        self._worker_failures = 0
        status = str(result.get("status", "lost"))
        position = self._tuple(result.get("position"), 2)
        scale_value = result.get("scale")
        if status not in {"acquired", "tracked"} or position is None or scale_value is None:
            self._apply_untrusted_frame()
            return
        bbox = self._tuple(result.get("observation_bbox"), 4, int)
        crop_offset = self._tuple(result.get("template_crop_offset"), 2, int)
        if bbox is None or crop_offset is None:
            self._apply_untrusted_frame()
            return
        stabilized = self._stabilizer.update(
            position,
            float(scale_value),
            timestamp=time.monotonic(),
            confidence=float(result.get("score_gap", 1.0)),
            acquired=status == "acquired",
        )
        if stabilized.reacquire:
            self._apply_untrusted_frame()
            return
        self._ever_good = True
        self._bad_frames = 0
        self._good_frames += 1
        self._state = OverlayState.ACQUIRING
        if self._good_frames < self._good_frames_to_show:
            return
        context = self._context
        if context is None or self._overlay is None:
            return
        matrix = compose_screen_from_route_matrix(
            template_from_route=context.template_from_route,
            geometry=geometry,
            observation_bbox=bbox,
            template_crop_offset=crop_offset,
            best_position=stabilized.position,
            best_scale=stabilized.scale,
        )
        self._overlay.update(matrix, opacity=context.opacity)
        self._state = OverlayState.TRACKING

    def apply_result_for_test(self, generation: int, result: dict, geometry: CaptureGeometry) -> None:
        self._apply_result(generation, result, geometry)

    def _apply_bad_frame(self) -> None:
        self._good_frames = 0
        self._bad_frames += 1
        if self._bad_frames >= self._bad_frames_to_hide:
            if self._overlay is not None:
                self._overlay.hide()
            self._state = OverlayState.PAUSED_NOT_VISIBLE

    def _apply_untrusted_frame(self) -> None:
        if not self._ever_good:
            self.stop()
            return
        self._apply_bad_frame()

    def _apply_failure(self, generation: int, _error: Exception) -> None:
        if generation != self._generation or not self.active:
            return
        self._worker_failures += 1
        if not self._ever_good:
            self.stop()
            return
        if self._worker_failures >= self._max_worker_failures:
            self.stop()
            return
        self._apply_bad_frame()

    def stop(self) -> None:
        if not self.active:
            return
        self._state = OverlayState.STOPPING
        self._generation += 1
        self._cancel_timer()
        self._future = None
        self._cleanup_runtime()
        self._stabilizer.reset()
        self._context = None
        self._restore_normal()

    def _cleanup_runtime(self) -> None:
        try:
            self._tracker.stop_session()
        except Exception:
            pass
        if self._overlay is not None:
            try:
                self._overlay.destroy()
            finally:
                self._overlay = None

    def _restore_normal(self) -> None:
        snapshot, self._snapshot = self._snapshot, None
        self._state = OverlayState.NORMAL
        if snapshot is not None:
            self._cheatsheet.restore(snapshot)

    def shutdown(self) -> None:
        self.stop()
        try:
            self._tracker.close()
        finally:
            self._executor.shutdown(wait=False, cancel_futures=True)
