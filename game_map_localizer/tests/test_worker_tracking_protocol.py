from __future__ import annotations

import base64
from dataclasses import dataclass
from multiprocessing import shared_memory

import cv2
import numpy as np
import pytest

import localize_frame


@dataclass
class _FakeResult:
    status: str = "acquired"
    position: tuple[float, float] = (12.0, 13.0)
    scale: float = 0.7
    score: float = 0.8
    score_gap: float = 0.2
    visible_pixels: int = 100
    observation_bbox: tuple[int, int, int, int] = (1, 2, 3, 4)
    template_crop_offset: tuple[int, int] = (5, 6)


class _FakeSession:
    instances = []

    def __init__(self, cfg, map_id, **_kwargs):
        self.cfg = cfg
        self.map_id = map_id
        self.frames = []
        self.__class__.instances.append(self)

    def track(self, frame, **kwargs):
        self.frames.append(frame.copy())
        self.kwargs = kwargs
        return _FakeResult()


def _encoded_frame() -> tuple[np.ndarray, str]:
    frame = np.zeros((5, 7, 3), dtype=np.uint8)
    frame[:, :, 0] = 17
    frame[:, :, 1] = 33
    ok, encoded = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    assert ok
    return frame, base64.b64encode(encoded.tobytes()).decode("ascii")


def test_tracking_protocol_starts_decodes_frames_and_stops(monkeypatch) -> None:
    monkeypatch.setattr(localize_frame, "RealtimeTrackerSession", _FakeSession)
    state = localize_frame.WorkerState()

    started = localize_frame.handle_worker_request(
        {
            "operation": "track_start",
            "session_id": "s1",
            "map_id": "map_01_1st",
            "config": {"scale_min": 0.5},
        },
        state,
    )
    source, encoded = _encoded_frame()
    tracked = localize_frame.handle_worker_request(
        {
            "operation": "track_frame",
            "session_id": "s1",
            "frame_id": 12,
            "image_png_base64": encoded,
        },
        state,
    )
    stopped = localize_frame.handle_worker_request(
        {"operation": "track_stop", "session_id": "s1"},
        state,
    )

    assert started == {"session_id": "s1", "started": True}
    assert tracked["session_id"] == "s1"
    assert tracked["frame_id"] == 12
    assert tracked["result"]["status"] == "acquired"
    np.testing.assert_array_equal(_FakeSession.instances[-1].frames[0], source)
    assert stopped == {"session_id": "s1", "stopped": True}


def test_tracking_protocol_rejects_unknown_or_stopped_session(monkeypatch) -> None:
    monkeypatch.setattr(localize_frame, "RealtimeTrackerSession", _FakeSession)
    state = localize_frame.WorkerState()
    _source, encoded = _encoded_frame()

    with pytest.raises(ValueError, match="unknown realtime session"):
        localize_frame.handle_worker_request(
            {
                "operation": "track_frame",
                "session_id": "missing",
                "frame_id": 1,
                "image_png_base64": encoded,
            },
            state,
        )


def test_new_session_replaces_previous_session(monkeypatch) -> None:
    monkeypatch.setattr(localize_frame, "RealtimeTrackerSession", _FakeSession)
    state = localize_frame.WorkerState()
    for session_id in ("old", "new"):
        localize_frame.handle_worker_request(
            {
                "operation": "track_start",
                "session_id": session_id,
                "map_id": "map_01_1st",
                "config": {},
            },
            state,
        )

    assert state.tracking_session_id == "new"


def test_tracking_protocol_rejects_invalid_png(monkeypatch) -> None:
    monkeypatch.setattr(localize_frame, "RealtimeTrackerSession", _FakeSession)
    state = localize_frame.WorkerState()
    localize_frame.handle_worker_request(
        {
            "operation": "track_start",
            "session_id": "s1",
            "map_id": "map_01_1st",
            "config": {},
        },
        state,
    )

    with pytest.raises(ValueError, match="PNG"):
        localize_frame.handle_worker_request(
            {
                "operation": "track_frame",
                "session_id": "s1",
                "frame_id": 1,
                "image_png_base64": "not-base64",
            },
            state,
        )


def test_tracking_protocol_reads_shared_memory_and_forwards_hint(monkeypatch) -> None:
    monkeypatch.setattr(localize_frame, "RealtimeTrackerSession", _FakeSession)
    state = localize_frame.WorkerState()
    localize_frame.handle_worker_request(
        {
            "operation": "track_start",
            "session_id": "shared",
            "map_id": "map_01_1st",
            "config": {},
        },
        state,
    )
    source = np.full((8, 11, 3), (3, 17, 91), dtype=np.uint8)
    segment = shared_memory.SharedMemory(create=True, size=source.nbytes)
    try:
        np.ndarray(source.shape, dtype=source.dtype, buffer=segment.buf)[:] = source
        tracked = localize_frame.handle_worker_request(
            {
                "operation": "track_frame",
                "session_id": "shared",
                "frame_id": 3,
                "image_shared_memory": {
                    "name": segment.name,
                    "shape": list(source.shape),
                    "dtype": source.dtype.str,
                    "nbytes": source.nbytes,
                },
                "tracking_hint": {"position": [12, 13], "scale": 0.7},
                "search_mode": "micro",
            },
            state,
        )
    finally:
        segment.close()
        segment.unlink()

    session = _FakeSession.instances[-1]
    np.testing.assert_array_equal(session.frames[-1], source)
    assert session.kwargs["search_mode"] == "micro"
    assert session.kwargs["hint_override"]["scale"] == 0.7
    assert tracked["frame_id"] == 3
