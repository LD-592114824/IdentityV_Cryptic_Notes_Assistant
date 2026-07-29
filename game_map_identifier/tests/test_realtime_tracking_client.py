from __future__ import annotations

import json
import queue
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.realtime_tracking_client import RealtimeTrackingClient, TrackingWorkerError


class _FakeStdout:
    def __init__(self, responses: queue.Queue):
        self.responses = responses

    def readline(self):
        return self.responses.get()

    def close(self):
        pass


class _FakeStdin:
    def __init__(self, owner):
        self.owner = owner

    def write(self, raw):
        request = json.loads(raw)
        self.owner.requests.append(request)
        response = self.owner.handler(request)
        if response is not None:
            self.owner.responses.put(json.dumps({"ok": True, **response}) + "\n")

    def flush(self):
        pass

    def close(self):
        pass


class _FakeProcess:
    def __init__(self, handler):
        self.handler = handler
        self.requests = []
        self.responses = queue.Queue()
        self.stdin = _FakeStdin(self)
        self.stdout = _FakeStdout(self.responses)
        self.returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def kill(self):
        self.returncode = -9


def _handler(request):
    operation = request["operation"]
    if operation == "track_start":
        return {"session_id": request["session_id"], "started": True}
    if operation == "track_frame":
        return {
            "session_id": request["session_id"],
            "frame_id": request["frame_id"],
            "result": {"status": "tracked", "position": [1, 2], "scale": 0.7},
        }
    if operation == "track_stop":
        return {"session_id": request["session_id"], "stopped": True}
    if operation == "shutdown":
        return {"shutdown": True}
    raise AssertionError(operation)


def test_png_encoding_preserves_frame_shape_and_color() -> None:
    frame = np.zeros((6, 9, 3), dtype=np.uint8)
    frame[:, :, :] = (7, 31, 201)

    encoded = RealtimeTrackingClient.encode_frame(frame)
    decoded = cv2.imdecode(np.frombuffer(__import__("base64").b64decode(encoded), dtype=np.uint8), cv2.IMREAD_COLOR)

    np.testing.assert_array_equal(decoded, frame)


def test_client_sends_session_and_monotonic_frame_ids(tmp_path: Path) -> None:
    process = _FakeProcess(_handler)
    client = RealtimeTrackingClient(
        ["worker.exe", "--worker"],
        cwd=tmp_path,
        timeout_seconds=0.2,
        process_factory=lambda **_kwargs: process,
    )
    session_id = client.start_session("map_01_1st", {"scale_min": 0.5}, session_id="session-a")

    first = client.track_frame(np.zeros((4, 4, 3), dtype=np.uint8))
    second = client.track_frame(np.zeros((4, 4, 3), dtype=np.uint8))
    client.stop_session()

    assert session_id == "session-a"
    assert first["frame_id"] == 1
    assert second["frame_id"] == 2
    assert [item["operation"] for item in process.requests[:4]] == [
        "track_start",
        "track_frame",
        "track_frame",
        "track_stop",
    ]
    assert "image_shared_memory" in process.requests[1]


def test_client_forwards_fast_tracking_hint(tmp_path: Path) -> None:
    process = _FakeProcess(_handler)
    client = RealtimeTrackingClient(
        ["worker.exe", "--worker"],
        cwd=tmp_path,
        timeout_seconds=0.2,
        process_factory=lambda **_kwargs: process,
    )
    client.start_session("map_01_1st", {})

    client.track_frame(
        np.zeros((4, 4, 3), dtype=np.uint8),
        tracking_hint={"position": [10, 20], "scale": 0.72},
        search_mode="micro",
    )
    client.close()

    request = next(item for item in process.requests if item["operation"] == "track_frame")
    assert request["tracking_hint"]["position"] == [10, 20]
    assert request["search_mode"] == "micro"


def test_client_restarts_once_after_timeout_and_restores_session(tmp_path: Path) -> None:
    processes = []

    def factory(**_kwargs):
        index = len(processes)

        def handler(request):
            if index == 0 and request["operation"] == "track_frame":
                return None
            return _handler(request)

        process = _FakeProcess(handler)
        processes.append(process)
        return process

    client = RealtimeTrackingClient(
        ["worker.exe", "--worker"],
        cwd=tmp_path,
        timeout_seconds=0.05,
        process_factory=factory,
    )
    client.start_session("map_01_1st", {}, session_id="session-a")

    response = client.track_frame(np.zeros((2, 2, 3), dtype=np.uint8))

    assert response["result"]["status"] == "tracked"
    assert len(processes) == 2
    assert [item["operation"] for item in processes[1].requests] == ["track_start", "track_frame"]


def test_late_or_mismatched_response_is_rejected(tmp_path: Path) -> None:
    def wrong_handler(request):
        response = _handler(request)
        if request["operation"] == "track_frame":
            response["frame_id"] = request["frame_id"] - 1
        return response

    client = RealtimeTrackingClient(
        ["worker.exe"],
        cwd=tmp_path,
        timeout_seconds=0.2,
        process_factory=lambda **_kwargs: _FakeProcess(wrong_handler),
    )
    client.start_session("map_01_1st", {}, session_id="session-a")

    with pytest.raises(TrackingWorkerError, match="stale"):
        client.track_frame(np.zeros((2, 2, 3), dtype=np.uint8))


def test_concurrent_frames_are_serialized(tmp_path: Path) -> None:
    active = 0
    maximum = 0
    state_lock = threading.Lock()

    def handler(request):
        nonlocal active, maximum
        if request["operation"] == "track_frame":
            with state_lock:
                active += 1
                maximum = max(maximum, active)
            with state_lock:
                active -= 1
        return _handler(request)

    client = RealtimeTrackingClient(
        ["worker.exe"],
        cwd=tmp_path,
        timeout_seconds=0.2,
        process_factory=lambda **_kwargs: _FakeProcess(handler),
    )
    client.start_session("map_01_1st", {})
    threads = [
        threading.Thread(target=client.track_frame, args=(np.zeros((2, 2, 3), dtype=np.uint8),))
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert maximum == 1
