from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from src.location_capture import CaptureGeometry
from src.fast_motion_tracker import MotionEstimate
from src.realtime_frame_loop import FastFrame
from src.realtime_anchor import RealtimeLocalizationAnchor
from src.realtime_overlay_controller import (
    OverlayState,
    RealtimeOverlayController,
    TrackingContext,
)


class _FakeScheduler:
    def __init__(self):
        self.callbacks = {}
        self.next_id = 1

    def call_later(self, _delay, callback):
        token = self.next_id
        self.next_id += 1
        self.callbacks[token] = callback
        return token

    def cancel(self, token):
        self.callbacks.pop(token, None)


class _FakeTracker:
    def __init__(self, results):
        self.results = iter(results)
        self.starts = []
        self.stops = 0

    def start_session(self, map_id, config):
        self.starts.append((map_id, config))

    def track_frame(self, _frame, **kwargs):
        self.last_track_kwargs = kwargs
        value = next(self.results)
        if isinstance(value, BaseException):
            raise value
        return {"result": value}

    def stop_session(self):
        self.stops += 1

    def close(self):
        pass


class _FakeOverlay:
    def __init__(self):
        self.updates = []
        self.hides = 0
        self.destroyed = 0

    def update(self, matrix, opacity=0.62):
        self.updates.append((matrix, opacity))
        return True

    def hide(self):
        self.hides += 1

    def destroy(self):
        self.destroyed += 1


class _FakeCheatsheet:
    def __init__(self):
        self.hidden = 0
        self.restored = []

    def snapshot(self):
        return {"visible": True, "value": 7}

    def hide(self):
        self.hidden += 1

    def restore(self, snapshot):
        self.restored.append(snapshot)


def _good(position=(20, 30), status="tracked"):
    return {
        "status": status,
        "position": list(position),
        "scale": 0.7,
        "score": 0.8,
        "score_gap": 0.2,
        "visible_pixels": 500,
        "observation_bbox": [1, 2, 100, 80],
        "template_crop_offset": [3, 4],
    }


def _bad(status="lost"):
    return {
        "status": status,
        "position": None,
        "scale": None,
        "score": 0.0,
        "score_gap": 0.0,
        "visible_pixels": 0,
        "observation_bbox": None,
        "template_crop_offset": None,
    }


def _geometry():
    return CaptureGeometry((0, 0, 200, 200), (0, 0, 200, 200), (200, 200), (200, 200))


def _context():
    return TrackingContext(
        map_id="map_01_1st",
        tracker_config={"scale_min": 0.5},
        route_image=np.ones((20, 20, 4), dtype=np.uint8),
        template_from_route=np.eye(3),
        capture=lambda: (np.zeros((20, 20, 3), dtype=np.uint8), _geometry()),
        opacity=0.6,
        revision="floor-1-layout-a",
    )


def _controller(results, *, capture=None, max_worker_failures=6):
    scheduler = _FakeScheduler()
    tracker = _FakeTracker(results)
    overlay = _FakeOverlay()
    cheatsheet = _FakeCheatsheet()
    context = _context()
    if capture is not None:
        context = TrackingContext(**{**context.__dict__, "capture": capture})
    controller = RealtimeOverlayController(
        scheduler=scheduler,
        tracker=tracker,
        overlay_factory=lambda _image: overlay,
        cheatsheet=cheatsheet,
        max_worker_failures=max_worker_failures,
    )
    return controller, context, tracker, overlay, cheatsheet


def test_normal_acquiring_tracking_requires_two_confident_frames() -> None:
    controller, context, _tracker, overlay, cheatsheet = _controller(
        [_good(status="acquired"), _good()]
    )

    controller.start(context)
    assert controller.state == OverlayState.ACQUIRING
    controller.process_once()
    assert overlay.updates == []
    controller.process_once()

    assert controller.state == OverlayState.TRACKING
    assert len(overlay.updates) == 1
    assert cheatsheet.hidden == 1


def test_initial_capture_failure_restores_normal_cheatsheet() -> None:
    def fail_capture():
        raise RuntimeError("map is closed")

    controller, context, tracker, overlay, cheatsheet = _controller([], capture=fail_capture)

    controller.start(context)
    controller.process_once()

    assert controller.state == OverlayState.NORMAL
    assert tracker.stops == 1
    assert overlay.destroyed == 1
    assert cheatsheet.restored == [{"visible": True, "value": 7}]


def test_initial_not_visible_result_also_restores_normal_cheatsheet() -> None:
    controller, context, _tracker, overlay, cheatsheet = _controller([_bad("not_visible")])

    controller.start(context)
    controller.process_once()

    assert controller.state == OverlayState.NORMAL
    assert overlay.destroyed == 1
    assert cheatsheet.restored


def test_three_bad_frames_hide_and_pause_then_two_good_frames_resume() -> None:
    controller, context, _tracker, overlay, cheatsheet = _controller(
        [_good(status="acquired"), _good(), _bad(), _bad(), _bad("not_visible"), _good(status="acquired"), _good()]
    )
    controller.start(context)
    for _ in range(5):
        controller.process_once()

    assert controller.state == OverlayState.PAUSED_NOT_VISIBLE
    assert overlay.hides >= 1
    assert cheatsheet.restored == []

    controller.process_once()
    assert controller.state == OverlayState.ACQUIRING
    controller.process_once()
    assert controller.state == OverlayState.TRACKING
    assert len(overlay.updates) == 2


def test_toggle_off_restores_snapshot_and_destroys_overlay() -> None:
    controller, context, tracker, overlay, cheatsheet = _controller([_good(), _good()])
    controller.start(context)
    controller.process_once()
    controller.process_once()

    controller.toggle()

    assert controller.state == OverlayState.NORMAL
    assert tracker.stops == 1
    assert overlay.destroyed == 1
    assert cheatsheet.restored[-1]["visible"] is True


def test_context_change_restarts_without_showing_normal_cheatsheet() -> None:
    controller, context, tracker, overlay, cheatsheet = _controller([_good()])
    controller.start(context)
    changed = TrackingContext(**{**context.__dict__, "map_id": "map_02_1st", "revision": "floor-1-layout-b"})

    controller.update_context(changed)

    assert controller.state == OverlayState.ACQUIRING
    assert tracker.starts[-1][0] == "map_02_1st"
    assert cheatsheet.restored == []
    assert cheatsheet.hidden == 1
    assert overlay.destroyed == 1


def test_late_generation_result_is_discarded() -> None:
    controller, context, _tracker, overlay, _cheatsheet = _controller([_good()])
    controller.start(context)
    old_generation = controller.generation
    controller.stop()

    controller.apply_result_for_test(old_generation, _good(), _geometry())

    assert overlay.updates == []
    assert controller.state == OverlayState.NORMAL


def test_repeated_worker_failures_stop_and_restore_normal_mode() -> None:
    controller, context, _tracker, _overlay, cheatsheet = _controller(
        [RuntimeError("worker down"), RuntimeError("worker down")],
        max_worker_failures=2,
    )
    controller.start(context)

    controller.process_once()
    controller.process_once()

    assert controller.state == OverlayState.NORMAL
    assert cheatsheet.restored


class _FakeFrameLoop:
    def __init__(self):
        self.packet = None
        self.started = 0
        self.stopped = 0

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1

    def latest(self, after_sequence=0):
        if self.packet is not None and self.packet.sequence > after_sequence:
            return self.packet
        return None

    def error(self):
        return None


def _fast_frame(sequence: int, cumulative: np.ndarray, *, trusted: bool) -> FastFrame:
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    motion = MotionEstimate(
        trusted=trusted,
        delta=np.eye(3),
        cumulative=cumulative,
        epoch=0,
        tracked_points=40,
        inliers=36,
        residual=0.4,
    )
    return FastFrame(sequence, float(sequence), frame, _geometry(), motion, 2.0, 1.0)


def test_high_rate_mode_anchors_then_applies_fast_motion() -> None:
    scheduler = _FakeScheduler()
    tracker = _FakeTracker([_good(position=(0, 0), status="acquired")])
    overlay = _FakeOverlay()
    cheatsheet = _FakeCheatsheet()
    loop = _FakeFrameLoop()
    controller = RealtimeOverlayController(
        scheduler=scheduler,
        tracker=tracker,
        overlay_factory=lambda _image: overlay,
        cheatsheet=cheatsheet,
        target_fps=40,
        structure_fps=10,
        good_frames_to_show=1,
        frame_loop_factory=lambda *_args, **_kwargs: loop,
    )
    context = _context()
    loop.packet = _fast_frame(1, np.eye(3), trusted=False)
    controller.start(context)
    controller._poll_high_rate()
    deadline = time.monotonic() + 1.0
    while controller._future is not None and not controller._future.done() and time.monotonic() < deadline:
        time.sleep(0.005)
    controller._poll_high_rate()

    assert controller.state == OverlayState.TRACKING
    assert tracker.last_track_kwargs["search_mode"] == "global"
    anchored_x = overlay.updates[-1][0][0, 2]

    moved = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    loop.packet = _fast_frame(2, moved, trusted=True)
    controller._poll_high_rate()

    assert overlay.updates[-1][0][0, 2] == anchored_x + 5.0
    controller.stop()


def test_locked_scale_uses_single_global_scale_and_translation_only_motion() -> None:
    scheduler = _FakeScheduler()
    tracker = _FakeTracker([_good(position=(0, 0), status="acquired")])
    overlay = _FakeOverlay()
    cheatsheet = _FakeCheatsheet()
    loop = _FakeFrameLoop()
    controller = RealtimeOverlayController(
        scheduler=scheduler,
        tracker=tracker,
        overlay_factory=lambda _image: overlay,
        cheatsheet=cheatsheet,
        target_fps=40,
        structure_fps=10,
        good_frames_to_show=1,
        frame_loop_factory=lambda *_args, **_kwargs: loop,
    )
    context = TrackingContext(**{**_context().__dict__, "locked_scale": 0.7})
    loop.packet = _fast_frame(1, np.eye(3), trusted=False)
    controller.start(context)
    controller._poll_high_rate()
    deadline = time.monotonic() + 1.0
    while controller._future is not None and not controller._future.done() and time.monotonic() < deadline:
        time.sleep(0.005)
    controller._poll_high_rate()

    assert tracker.last_track_kwargs["search_mode"] == "global"
    assert tracker.last_track_kwargs["tracking_hint"] == {"locked_scale": 0.7}
    assert controller.scale_locked
    assert controller.current_scale == 0.7
    anchored = overlay.updates[-1][0].copy()

    zoom_jitter = np.array(
        [[1.05, 0.0, 5.0], [0.0, 1.05, -3.0], [0.0, 0.0, 1.0]]
    )
    loop.packet = _fast_frame(2, zoom_jitter, trusted=True)
    controller._poll_high_rate()
    moved = overlay.updates[-1][0]

    assert moved[0, 0] == anchored[0, 0]
    assert moved[1, 1] == anchored[1, 1]
    assert moved[0, 2] == anchored[0, 2] + 5.0
    assert moved[1, 2] == anchored[1, 2] - 3.0
    controller.set_scale_lock(None)
    assert not controller.scale_locked
    controller.stop()


def test_high_rate_start_uses_initial_anchor_then_expands_before_global() -> None:
    scheduler = _FakeScheduler()
    tracker = _FakeTracker([_bad(), _bad(), _bad(), _bad(), _good(status="acquired")])
    overlay = _FakeOverlay()
    cheatsheet = _FakeCheatsheet()
    loop = _FakeFrameLoop()
    controller = RealtimeOverlayController(
        scheduler=scheduler,
        tracker=tracker,
        overlay_factory=lambda _image: overlay,
        cheatsheet=cheatsheet,
        target_fps=40,
        structure_fps=10,
        good_frames_to_show=1,
        frame_loop_factory=lambda *_args, **_kwargs: loop,
    )
    anchor = RealtimeLocalizationAnchor(
        map_id="map_01_1st",
        floor="1st",
        template_position=(23.0, 34.0),
        scale=0.7,
        visible_template_bbox=(23.0, 34.0, 70.0, 56.0),
        observation_bbox=(1, 2, 100, 80),
        screenshot_region=(0, 0, 200, 200),
        template_crop_offset=(3, 4),
        template_from_screen=((0.7, 0.0, 22.3), (0.0, 0.7, 32.6)),
        confidence=0.2,
        captured_at=1.0,
    )
    context = TrackingContext(**{**_context().__dict__, "initial_anchor": anchor})
    frame = _fast_frame(1, np.eye(3), trusted=False)
    controller.start(context)

    modes = []
    for _ in range(5):
        mode, hint = controller._choose_structure_mode(frame, time.monotonic())
        modes.append(mode)
        if mode == "global":
            assert hint is None
        else:
            assert hint is not None
            assert "template_from_screen" in hint
        result = tracker.track_frame(
            frame.frame,
            tracking_hint=hint,
            search_mode=mode,
        )["result"]
        if result["status"] == "lost":
            controller._apply_high_structure_failure(None, mode)
        else:
            controller._apply_high_structure_result(
                controller.generation,
                frame,
                mode,
                result,
            )

    assert modes == ["micro", "micro", "wide", "wide", "global"]
    assert controller.state == OverlayState.TRACKING
    controller.stop()
