from __future__ import annotations

import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Protocol

import numpy as np

from .location_capture import CaptureGeometry
from .fast_motion_tracker import FastMotionTracker
from .realtime_frame_loop import (
    FastFrame,
    RealtimeFrameLoop,
    propagate_localizer_hint,
    relative_motion,
)
from .realtime_anchor import RealtimeLocalizationAnchor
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
    initial_anchor: RealtimeLocalizationAnchor | None = None
    locked_scale: float | None = None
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
        target_fps: float = 0.0,
        structure_fps: float = 10.0,
        fast_downscale: float = 0.40,
        freeze_timeout_seconds: float = 0.5,
        wide_correction_seconds: float = 1.0,
        local_failures_to_expand: int = 2,
        wide_failures_to_global: int = 2,
        frame_loop_factory: Callable[..., Any] | None = None,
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
        self._target_fps = max(0.0, float(target_fps))
        self._structure_interval = 1.0 / max(1.0, float(structure_fps))
        self._fast_downscale = min(1.0, max(0.15, float(fast_downscale)))
        self._freeze_timeout = max(0.1, float(freeze_timeout_seconds))
        self._wide_correction_seconds = max(0.2, float(wide_correction_seconds))
        self._local_failures_to_expand = max(1, int(local_failures_to_expand))
        self._wide_failures_to_global = max(1, int(wide_failures_to_global))
        self._frame_loop_factory = frame_loop_factory or RealtimeFrameLoop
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
        self._frame_loop: RealtimeFrameLoop | None = None
        self._last_fast_sequence = 0
        self._latest_fast_frame: FastFrame | None = None
        self._structure_frame: FastFrame | None = None
        self._last_structure_submit = 0.0
        self._last_structure_good = 0.0
        self._last_wide_correction = 0.0
        self._search_mode = "global"
        self._search_failures = 0
        self._inflight_search_mode = "global"
        self._screen_anchor_matrix: np.ndarray | None = None
        self._anchor_frame: FastFrame | None = None
        self._raw_anchor_position: tuple[float, float] | None = None
        self._raw_anchor_scale: float | None = None
        self._raw_anchor_bbox: tuple[int, int, int, int] | None = None
        self._locked_scale: float | None = None
        self._structure_timestamps: deque[float] = deque(maxlen=40)

    @property
    def state(self) -> OverlayState:
        return self._state

    @property
    def active(self) -> bool:
        return self._state != OverlayState.NORMAL

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def map_id(self) -> str | None:
        return None if self._context is None else self._context.map_id

    @property
    def scale_locked(self) -> bool:
        return self._locked_scale is not None

    @property
    def current_scale(self) -> float | None:
        if self._locked_scale is not None:
            return self._locked_scale
        if self._raw_anchor_scale is not None:
            return self._raw_anchor_scale
        context = self._context
        if context is not None and context.initial_anchor is not None:
            return float(context.initial_anchor.scale)
        return None

    def set_scale_lock(self, scale: float | None) -> None:
        previous = self._locked_scale
        if scale is None:
            self._locked_scale = None
        else:
            value = float(scale)
            if not np.isfinite(value) or value <= 0:
                raise ValueError("locked scale must be positive and finite")
            self._locked_scale = value
        if self.active and previous != self._locked_scale:
            self._generation += 1
            self._search_mode = "micro" if self._anchor_frame is not None else self._search_mode
            self._search_failures = 0
            self._stabilizer.reset()

    @property
    def performance(self) -> dict[str, float]:
        fast_fps = capture_ms = tracking_ms = 0.0
        loop = self._frame_loop
        if loop is not None:
            metrics = getattr(loop, "metrics", None)
            if callable(metrics):
                values = metrics()
                fast_fps = float(values.fps)
                capture_ms = float(values.capture_ms)
                tracking_ms = float(values.tracking_ms)
        timestamps = list(self._structure_timestamps)
        structure_fps = 0.0
        if len(timestamps) >= 2 and timestamps[-1] > timestamps[0]:
            structure_fps = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
        return {
            "fast_fps": fast_fps,
            "structure_fps": structure_fps,
            "capture_ms": capture_ms,
            "tracking_ms": tracking_ms,
        }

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
            if self._target_fps > 0:
                self._start_high_rate_loop(context)
        except Exception:
            self._cleanup_runtime()
            self._restore_normal()
            raise
        if self._target_fps > 0:
            self._schedule_high_rate(0)
        else:
            self._schedule(0)

    def _begin_context(self, context: TrackingContext) -> None:
        self._generation += 1
        self._context = context
        self.set_scale_lock(context.locked_scale)
        self._overlay = self._overlay_factory(context.route_image)
        self._stabilizer.reset()
        self._good_frames = 0
        self._bad_frames = 0
        self._worker_failures = 0
        self._ever_good = False
        self._reset_high_rate_state()
        self._tracker.start_session(context.map_id, context.tracker_config)
        self._state = OverlayState.ACQUIRING

    def _reset_high_rate_state(self) -> None:
        self._last_fast_sequence = 0
        self._latest_fast_frame = None
        self._structure_frame = None
        self._last_structure_submit = 0.0
        self._last_structure_good = 0.0
        self._last_wide_correction = 0.0
        context = self._context
        self._search_mode = (
            "micro"
            if context is not None
            and context.initial_anchor is not None
            and context.initial_anchor.compatible_with(context.map_id)
            else "global"
        )
        self._search_failures = 0
        self._inflight_search_mode = self._search_mode
        self._screen_anchor_matrix = None
        self._anchor_frame = None
        self._raw_anchor_position = None
        self._raw_anchor_scale = None
        self._raw_anchor_bbox = None
        self._structure_timestamps.clear()

    def _start_high_rate_loop(self, context: TrackingContext) -> None:
        tracker = FastMotionTracker(downscale=self._fast_downscale)
        self._frame_loop = self._frame_loop_factory(
            context.capture,
            tracker=tracker,
            target_fps=self._target_fps,
        )
        self._frame_loop.start()

    def update_context(self, context: TrackingContext) -> None:
        if not self.active:
            return
        if self._context is not None and self._context.identity == context.identity:
            self._context = context
            self.set_scale_lock(context.locked_scale)
            return
        self._cancel_timer()
        # A running operation cannot be force-cancelled safely. Detach it; its
        # generation is now stale and the single-thread executor will serialize
        # the new context behind it without allowing a UI result to leak through.
        self._future = None
        self._generation += 1
        self._stop_frame_loop()
        try:
            self._tracker.stop_session()
        finally:
            if self._overlay is not None:
                self._overlay.destroy()
                self._overlay = None
        try:
            self._begin_context(context)
            if self._target_fps > 0:
                self._start_high_rate_loop(context)
        except Exception:
            self._cleanup_runtime()
            self._restore_normal()
            raise
        if self._target_fps > 0:
            self._schedule_high_rate(0)
        else:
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

    def _schedule_high_rate(self, delay_ms: int = 6) -> None:
        self._cancel_timer()
        if self.active:
            self._timer = self._scheduler.call_later(max(0, int(delay_ms)), self._poll_high_rate)

    @staticmethod
    def _screen_motion_matrix(frame: FastFrame, motion: np.ndarray) -> np.ndarray:
        left, top = frame.geometry.map_screen_origin
        to_screen = np.array(
            [[1.0, 0.0, left], [0.0, 1.0, top], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        from_screen = np.array(
            [[1.0, 0.0, -left], [0.0, 1.0, -top], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return to_screen @ motion @ from_screen

    @staticmethod
    def _translation_only_motion(motion: np.ndarray) -> np.ndarray:
        result = np.asarray(motion, dtype=np.float64).copy()
        if result.shape != (3, 3):
            raise ValueError("motion matrix must be 3x3")
        result[0, 0] = 1.0
        result[0, 1] = 0.0
        result[1, 0] = 0.0
        result[1, 1] = 1.0
        return result

    def _tracking_hint_for(self, frame: FastFrame, mode: str) -> dict | None:
        context = self._context
        settings = (
            context.tracker_config.get("realtime_tracking", {})
            if context is not None
            else {}
        )
        position_radius = int(
            settings.get(
                "micro_position_radius" if mode == "micro" else "wide_position_radius",
                50 if mode == "micro" else 150,
            )
        )
        scale_radius = float(
            settings.get(
                "micro_scale_radius" if mode == "micro" else "wide_scale_radius",
                0.03 if mode == "micro" else 0.08,
            )
        )
        scale_step = float(
            settings.get(
                "micro_scale_step" if mode == "micro" else "wide_scale_step",
                0.01 if mode == "micro" else 0.02,
            )
        )
        anchor = self._anchor_frame
        if (
            anchor is None
            or self._raw_anchor_position is None
            or self._raw_anchor_scale is None
            or self._raw_anchor_bbox is None
        ):
            initial = None if context is None else context.initial_anchor
            if initial is None or context is None or not initial.compatible_with(context.map_id):
                return None
            hint = initial.tracking_hint(
                frame.geometry,
                position_radius=position_radius,
                scale_radius=scale_radius,
                scale_step=scale_step,
            )
            if self._locked_scale is not None:
                hint["scale"] = self._locked_scale
                hint["locked_scale"] = self._locked_scale
                hint["scale_radius"] = 0.0
            return hint
        motion = relative_motion(anchor, frame)
        if motion is None:
            return None
        if self._locked_scale is not None:
            motion = self._translation_only_motion(motion)
        try:
            position, scale = propagate_localizer_hint(
                position=self._raw_anchor_position,
                scale=(
                    self._locked_scale
                    if self._locked_scale is not None
                    else self._raw_anchor_scale
                ),
                observation_bbox=self._raw_anchor_bbox,
                motion=motion,
            )
        except ValueError:
            return None
        hint = {
            "position": list(position),
            "scale": scale,
            "position_radius": position_radius,
            "scale_radius": scale_radius,
            "scale_step": scale_step,
        }
        if self._locked_scale is not None:
            hint["scale"] = self._locked_scale
            hint["locked_scale"] = self._locked_scale
            hint["scale_radius"] = 0.0
        return hint

    def _choose_structure_mode(self, frame: FastFrame, now: float) -> tuple[str, dict | None]:
        del now
        mode = self._search_mode
        if mode == "global":
            return (
                "global",
                {"locked_scale": self._locked_scale}
                if self._locked_scale is not None
                else None,
            )
        hint = self._tracking_hint_for(frame, mode)
        if hint is None:
            self._search_mode = "global"
            return "global", None
        return mode, hint

    def _submit_structure(self, frame: FastFrame, now: float) -> None:
        mode, hint = self._choose_structure_mode(frame, now)
        generation = self._generation
        self._structure_frame = frame
        self._last_structure_submit = now
        self._inflight_search_mode = mode
        if mode == "wide":
            self._last_wide_correction = now
        self._future = self._executor.submit(
            self._run_high_structure,
            generation,
            frame,
            hint,
            mode,
        )

    def _run_high_structure(
        self,
        generation: int,
        frame: FastFrame,
        hint: dict | None,
        mode: str,
    ) -> tuple[int, FastFrame, str, dict]:
        response = self._tracker.track_frame(
            frame.frame,
            tracking_hint=hint,
            search_mode=mode,
        )
        result = response.get("result")
        if not isinstance(result, dict):
            raise RuntimeError("realtime worker returned no tracking result")
        return generation, frame, mode, result

    def _poll_high_rate(self) -> None:
        self._timer = None
        if not self.active:
            return
        loop = self._frame_loop
        if loop is None:
            self.stop()
            return
        error = loop.error()
        if error is not None:
            self._apply_failure(self._generation, error)
            if self.active:
                self._schedule_high_rate()
            return

        newest = loop.latest(self._last_fast_sequence)
        if newest is not None:
            self._last_fast_sequence = newest.sequence
            self._latest_fast_frame = newest
            self._render_fast_frame(newest)

        future = self._future
        if future is not None and future.done():
            self._future = None
            try:
                generation, frame, mode, result = future.result()
            except Exception as exc:
                self._apply_high_structure_failure(exc, self._inflight_search_mode)
            else:
                self._apply_high_structure_result(generation, frame, mode, result)

        now = time.monotonic()
        latest = self._latest_fast_frame
        if (
            self.active
            and self._future is None
            and latest is not None
            and now - self._last_structure_submit >= self._structure_interval
        ):
            self._submit_structure(latest, now)

        if (
            self.active
            and self._ever_good
            and self._last_structure_good
            and now - self._last_structure_good >= self._freeze_timeout
        ):
            if self._overlay is not None:
                self._overlay.hide()
            self._state = OverlayState.PAUSED_NOT_VISIBLE
        if self.active:
            self._schedule_high_rate()

    def _render_fast_frame(self, frame: FastFrame) -> None:
        if (
            self._ever_good
            and self._last_structure_good
            and time.monotonic() - self._last_structure_good >= self._freeze_timeout
        ):
            return
        if (
            self._overlay is None
            or self._screen_anchor_matrix is None
            or self._anchor_frame is None
            or self._good_frames < self._good_frames_to_show
        ):
            return
        motion = relative_motion(self._anchor_frame, frame)
        if motion is None:
            return
        if self._locked_scale is not None:
            motion = self._translation_only_motion(motion)
        matrix = self._screen_motion_matrix(frame, motion) @ self._screen_anchor_matrix
        context = self._context
        if context is not None and self._overlay.update(matrix, opacity=context.opacity):
            self._state = OverlayState.TRACKING

    def _apply_high_structure_result(
        self,
        generation: int,
        frame: FastFrame,
        search_mode: str,
        result: dict,
    ) -> None:
        if generation != self._generation or not self.active:
            return
        status = str(result.get("status", "lost"))
        position = self._tuple(result.get("position"), 2)
        bbox = self._tuple(result.get("observation_bbox"), 4, int)
        crop_offset = self._tuple(result.get("template_crop_offset"), 2, int)
        scale_value = result.get("scale")
        if (
            status not in {"acquired", "tracked"}
            or position is None
            or bbox is None
            or crop_offset is None
            or scale_value is None
        ):
            self._apply_high_structure_failure(None, search_mode)
            return
        stabilized = self._stabilizer.update(
            position,
            float(scale_value),
            timestamp=frame.timestamp,
            confidence=float(result.get("score_gap", 1.0)),
            acquired=status == "acquired",
        )
        if stabilized.reacquire:
            self._apply_high_structure_failure(None, search_mode)
            return
        context = self._context
        if context is None:
            return
        self._screen_anchor_matrix = compose_screen_from_route_matrix(
            template_from_route=context.template_from_route,
            geometry=frame.geometry,
            observation_bbox=bbox,
            template_crop_offset=crop_offset,
            best_position=stabilized.position,
            best_scale=stabilized.scale,
        )
        self._anchor_frame = frame
        self._raw_anchor_position = position
        self._raw_anchor_scale = float(scale_value)
        self._raw_anchor_bbox = bbox
        self._last_structure_good = time.monotonic()
        self._structure_timestamps.append(self._last_structure_good)
        self._worker_failures = 0
        self._search_mode = "micro"
        self._search_failures = 0
        self._bad_frames = 0
        self._good_frames += 1
        self._ever_good = True
        required_good_frames = 1 if search_mode in {"micro", "wide"} else self._good_frames_to_show
        if self._good_frames < required_good_frames:
            self._state = OverlayState.ACQUIRING
            return
        latest = self._latest_fast_frame or frame
        self._render_fast_frame(latest)

    def _apply_high_structure_failure(
        self,
        error: Exception | None,
        search_mode: str | None = None,
    ) -> None:
        if not self.active:
            return
        if error is not None:
            self._worker_failures += 1
        mode = search_mode or self._search_mode
        self._search_failures += 1
        if mode == "micro" and self._search_failures >= self._local_failures_to_expand:
            self._search_mode = "wide"
            self._search_failures = 0
        elif mode == "wide" and self._search_failures >= self._wide_failures_to_global:
            self._search_mode = "global"
            self._search_failures = 0
        self._good_frames = 0 if not self._ever_good else self._good_frames
        if not self._ever_good:
            if mode == "global":
                self.stop()
            else:
                self._state = OverlayState.ACQUIRING
            return
        if self._worker_failures >= self._max_worker_failures:
            self.stop()
            return
        if (
            self._last_structure_good
            and time.monotonic() - self._last_structure_good >= self._freeze_timeout
        ):
            if self._overlay is not None:
                self._overlay.hide()
            self._state = OverlayState.PAUSED_NOT_VISIBLE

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
        response = self._tracker.track_frame(
            frame,
            tracking_hint=(
                {"locked_scale": self._locked_scale}
                if self._locked_scale is not None
                else None
            ),
        )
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
        self._stop_frame_loop()
        try:
            self._tracker.stop_session()
        except Exception:
            pass
        if self._overlay is not None:
            try:
                self._overlay.destroy()
            finally:
                self._overlay = None

    def _stop_frame_loop(self) -> None:
        loop, self._frame_loop = self._frame_loop, None
        if loop is not None:
            try:
                loop.stop()
            except Exception:
                pass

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
