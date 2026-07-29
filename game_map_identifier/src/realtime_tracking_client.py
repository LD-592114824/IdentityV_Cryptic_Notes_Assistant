from __future__ import annotations

import base64
import json
import queue
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class TrackingWorkerError(RuntimeError):
    """Raised when the persistent realtime localization worker fails."""


class RealtimeTrackingClient:
    """Synchronous, serialized client for the localizer JSON-lines worker."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        cwd: Path,
        timeout_seconds: float = 3.0,
        process_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not command:
            raise ValueError("worker command must not be empty")
        self._command = [str(item) for item in command]
        self._cwd = Path(cwd)
        self._timeout_seconds = max(0.01, float(timeout_seconds))
        self._process_factory = process_factory or subprocess.Popen
        self._process = None
        self._lock = threading.RLock()
        self._session_id: str | None = None
        self._session_map_id: str | None = None
        self._session_config: dict | None = None
        self._next_frame_id = 1
        self._shared_frame: shared_memory.SharedMemory | None = None
        self._shared_capacity = 0

    @staticmethod
    def encode_frame(frame: np.ndarray) -> str:
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("frame must be a non-empty numpy image")
        ok, encoded = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise TrackingWorkerError("unable to encode realtime frame")
        return base64.b64encode(encoded.tobytes()).decode("ascii")

    @property
    def session_id(self) -> str | None:
        return self._session_id

    def _start_process(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self._process = self._process_factory(
            args=self._command,
            cwd=str(self._cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
        )
        if self._process.stdin is None or self._process.stdout is None:
            self._terminate_process()
            raise TrackingWorkerError("realtime worker has no standard I/O pipes")

    def _terminate_process(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=0.8)
        except Exception:
            pass
        for stream in (getattr(process, "stdin", None), getattr(process, "stdout", None)):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass

    def _release_shared_frame(self) -> None:
        segment, self._shared_frame = self._shared_frame, None
        self._shared_capacity = 0
        if segment is None:
            return
        try:
            segment.close()
        finally:
            try:
                segment.unlink()
            except FileNotFoundError:
                pass

    def _shared_frame_request(self, frame: np.ndarray) -> dict:
        contiguous = np.ascontiguousarray(frame)
        required = int(contiguous.nbytes)
        if required <= 0:
            raise ValueError("frame must not be empty")
        if self._shared_frame is None or self._shared_capacity < required:
            self._release_shared_frame()
            self._shared_frame = shared_memory.SharedMemory(create=True, size=required)
            self._shared_capacity = required
        target = np.ndarray(
            contiguous.shape,
            dtype=contiguous.dtype,
            buffer=self._shared_frame.buf,
        )
        np.copyto(target, contiguous)
        return {
            "name": self._shared_frame.name,
            "shape": list(contiguous.shape),
            "dtype": contiguous.dtype.str,
            "nbytes": required,
        }

    def _read_response(self) -> dict:
        process = self._process
        if process is None or process.stdout is None:
            raise TrackingWorkerError("realtime worker is not running")
        responses: queue.Queue[tuple[str | None, BaseException | None]] = queue.Queue(maxsize=1)

        def read_line() -> None:
            try:
                responses.put((process.stdout.readline(), None))
            except BaseException as exc:
                responses.put((None, exc))

        threading.Thread(target=read_line, daemon=True).start()
        try:
            raw, error = responses.get(timeout=self._timeout_seconds)
        except queue.Empty as exc:
            raise TrackingWorkerError("realtime worker response timed out") from exc
        if error is not None:
            raise TrackingWorkerError("failed to read realtime worker response") from error
        if not raw:
            raise TrackingWorkerError("realtime worker exited without a response")
        try:
            response = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TrackingWorkerError("realtime worker returned invalid JSON") from exc
        if not isinstance(response, dict):
            raise TrackingWorkerError("realtime worker response must be an object")
        if not bool(response.get("ok", False)):
            raise TrackingWorkerError(str(response.get("error", "realtime worker failed")))
        return response

    def _send_once(self, request: Mapping) -> dict:
        self._start_process()
        process = self._process
        if process is None or process.stdin is None:
            raise TrackingWorkerError("realtime worker is not running")
        try:
            process.stdin.write(json.dumps(dict(request), ensure_ascii=False) + "\n")
            process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise TrackingWorkerError("failed to write realtime worker request") from exc
        return self._read_response()

    def _restore_session(self) -> None:
        if self._session_id is None or self._session_map_id is None or self._session_config is None:
            return
        response = self._send_once(
            {
                "operation": "track_start",
                "session_id": self._session_id,
                "map_id": self._session_map_id,
                "config": self._session_config,
            }
        )
        if response.get("session_id") != self._session_id:
            raise TrackingWorkerError("realtime worker restored the wrong session")

    def _request(self, request: Mapping, *, retry: bool = True) -> dict:
        with self._lock:
            for attempt in range(2 if retry else 1):
                try:
                    return self._send_once(request)
                except TrackingWorkerError:
                    self._terminate_process()
                    if attempt > 0 or not retry:
                        raise
                    if request.get("operation") not in {"track_start", "shutdown"}:
                        self._start_process()
                        self._restore_session()
            raise TrackingWorkerError("realtime worker request failed")

    def start_session(
        self,
        map_id: str,
        config: Mapping,
        *,
        session_id: str | None = None,
    ) -> str:
        if not str(map_id).strip():
            raise ValueError("map_id must not be empty")
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping")
        with self._lock:
            self._session_id = session_id or uuid.uuid4().hex
            self._session_map_id = str(map_id)
            self._session_config = dict(config)
            self._next_frame_id = 1
            response = self._request(
                {
                    "operation": "track_start",
                    "session_id": self._session_id,
                    "map_id": self._session_map_id,
                    "config": self._session_config,
                }
            )
            if response.get("session_id") != self._session_id:
                self._clear_session()
                raise TrackingWorkerError("realtime worker started the wrong session")
            return self._session_id

    def track_frame(
        self,
        frame: np.ndarray,
        *,
        tracking_hint: Mapping | None = None,
        search_mode: str = "auto",
    ) -> dict:
        with self._lock:
            if self._session_id is None:
                raise TrackingWorkerError("no active realtime session")
            frame_id = self._next_frame_id
            self._next_frame_id += 1
            session_id = self._session_id
            request = {
                "operation": "track_frame",
                "session_id": session_id,
                "frame_id": frame_id,
                "image_shared_memory": self._shared_frame_request(frame),
                "search_mode": str(search_mode),
            }
            if tracking_hint is not None:
                request["tracking_hint"] = dict(tracking_hint)
            response = self._request(request)
            if response.get("session_id") != session_id or int(response.get("frame_id", -1)) != frame_id:
                raise TrackingWorkerError("stale realtime worker response")
            return response

    def _clear_session(self) -> None:
        self._session_id = None
        self._session_map_id = None
        self._session_config = None
        self._next_frame_id = 1

    def stop_session(self) -> None:
        with self._lock:
            if self._session_id is None:
                return
            session_id = self._session_id
            try:
                self._request(
                    {"operation": "track_stop", "session_id": session_id},
                    retry=False,
                )
            finally:
                self._clear_session()
                self._release_shared_frame()

    def close(self) -> None:
        with self._lock:
            try:
                if self._session_id is not None:
                    self.stop_session()
                if self._process is not None and self._process.poll() is None:
                    try:
                        self._send_once({"operation": "shutdown"})
                    except TrackingWorkerError:
                        pass
            finally:
                self._clear_session()
                self._terminate_process()
                self._release_shared_frame()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
