from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.location_capture import CaptureGeometry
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

    def track_frame(self, _frame):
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
