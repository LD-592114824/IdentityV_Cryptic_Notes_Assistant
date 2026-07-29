from __future__ import annotations

import time

import numpy as np

from src.fast_motion_tracker import MotionEstimate
from src.location_capture import CaptureGeometry
from src.realtime_frame_loop import (
    RealtimeFrameLoop,
    propagate_localizer_hint,
    relative_motion,
)


class _IdentityTracker:
    def __init__(self):
        self.count = 0

    def update(self, _frame):
        self.count += 1
        matrix = np.array(
            [[1.0, 0.0, float(self.count)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        return MotionEstimate(True, np.eye(3), matrix, 0, 20, 20, 0.1)


def _geometry():
    return CaptureGeometry((800, 240, 40, 30), (0, 0, 40, 30), (2560, 1600), (2560, 1600))


def test_frame_loop_publishes_latest_frame_without_queueing_old_frames() -> None:
    counter = 0

    def capture():
        nonlocal counter
        counter += 1
        return np.full((30, 40, 3), counter, dtype=np.uint8), _geometry()

    loop = RealtimeFrameLoop(capture, tracker=_IdentityTracker(), target_fps=100)
    loop.start()
    time.sleep(0.08)
    latest = loop.latest()
    loop.stop()

    assert latest is not None
    assert latest.sequence >= 4
    assert int(latest.frame[0, 0, 0]) == latest.sequence
    assert loop.metrics().sequence == latest.sequence


def test_relative_motion_uses_frame_cumulative_transforms() -> None:
    tracker = _IdentityTracker()
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    first_motion = tracker.update(frame)
    second_motion = tracker.update(frame)
    from src.realtime_frame_loop import FastFrame

    first = FastFrame(1, 1.0, frame, _geometry(), first_motion, 1.0, 1.0)
    second = FastFrame(2, 2.0, frame, _geometry(), second_motion, 1.0, 1.0)

    result = relative_motion(first, second)

    assert result is not None
    assert result[0, 2] == 1.0


def test_localizer_hint_is_propagated_through_zoom_and_translation() -> None:
    motion = np.array(
        [[1.1, 0.0, 8.0], [0.0, 1.1, -4.0], [0.0, 0.0, 1.0]]
    )

    position, scale = propagate_localizer_hint(
        position=(100.0, 70.0),
        scale=0.66,
        observation_bbox=(10, 20, 100, 100),
        motion=motion,
    )

    assert abs(scale - 0.6) < 1e-9
    assert np.allclose(position, (94.6, 71.2))
