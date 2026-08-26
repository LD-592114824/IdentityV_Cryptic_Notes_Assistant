from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageTk


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime_diagnostics import diagnostic_event, diagnostic_path, mark_clean_exit
from src.windows import enable_physical_pixel_coordinates
from tools.run_f2_f5_roi_replay import (
    ALIGNMENT_ROI,
    GAME_CLIENT_SIZE,
    ReplaySample,
    create_app,
    discover_samples,
)


POLL_INTERVAL_MS = 20
DEFAULT_CYCLES = 100
DEFAULT_BETWEEN_CYCLES_MS = 0
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_VISIBLE_HOLD_MS = 200


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def process_resource_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "thread_count": threading.active_count(),
    }
    if not sys.platform.startswith("win"):
        return snapshot
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        user32.GetGuiResources.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        user32.GetGuiResources.restype = ctypes.c_ulong
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        process = kernel32.GetCurrentProcess()
        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(counters)
        if psapi.GetProcessMemoryInfo(
            process,
            ctypes.byref(counters),
            counters.cb,
        ):
            snapshot.update(
                {
                    "working_set_mb": round(counters.WorkingSetSize / (1024 * 1024), 3),
                    "peak_working_set_mb": round(counters.PeakWorkingSetSize / (1024 * 1024), 3),
                    "private_mb": round(counters.PrivateUsage / (1024 * 1024), 3),
                }
            )
        snapshot["gdi_handles"] = int(user32.GetGuiResources(process, 0))
        snapshot["user_handles"] = int(user32.GetGuiResources(process, 1))
    except Exception as exc:
        snapshot["snapshot_error"] = repr(exc)
    return snapshot


@dataclass
class CycleResult:
    cycle: int
    sample_index: int
    sample_name: str
    expected_floor: str
    request_id: Optional[int]
    status: str
    response_ms: Optional[float]
    pipeline_return_ms: Optional[float]
    post_alignment_busy_ms: Optional[float]
    aligned_phase: Optional[str]
    detected_floor: Optional[str]
    floor_correct: Optional[bool]
    overlay_visible: bool
    error: Optional[str]
    resources: dict[str, Any]


class RouteOverlayStressWindow:
    def __init__(
        self,
        app: Any,
        samples: list[ReplaySample],
        *,
        initial_cycles: int = DEFAULT_CYCLES,
        initial_interval_ms: int = DEFAULT_BETWEEN_CYCLES_MS,
        initial_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        initial_visible_hold_ms: int = DEFAULT_VISIBLE_HOLD_MS,
        autostart: bool = False,
        exit_on_complete: bool = False,
    ) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.app = app
        self.samples = samples
        self.index = 0
        self.photo: Optional[ImageTk.PhotoImage] = None
        self.running = False
        self.run_started_at = 0.0
        self.cycle_started_at = 0.0
        self.current_request_id: Optional[int] = None
        self._aligned_at: Optional[float] = None
        self._aligned_event: Optional[dict[str, Any]] = None
        self._pipeline_returned_at: Optional[float] = None
        self.completed_cycles = 0
        self.results: list[CycleResult] = []
        self._after_id: Optional[str] = None
        self._current_cycle_target = 0
        self._current_sample: Optional[ReplaySample] = None
        self._initial_resources: dict[str, Any] = {}
        self._exit_on_complete = bool(exit_on_complete)
        self.report_path = diagnostic_path(
            f"route_overlay_stress_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        self.app._aligned_overlay_rendered_observer = self._on_aligned_overlay_rendered

        self.window = tk.Toplevel(app)
        self.window.title("虚像对齐压力测试")
        self.window.configure(bg="black")
        self.window.geometry(f"{GAME_CLIENT_SIZE[0]}x{GAME_CLIENT_SIZE[1]}+0+0")
        self.window.resizable(False, False)
        self.window.overrideredirect(True)
        self.window.attributes("-topmost", True)
        self.canvas = tk.Canvas(
            self.window,
            width=GAME_CLIENT_SIZE[0],
            height=GAME_CLIENT_SIZE[1],
            bg="black",
            highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True)
        self.image_item = self.canvas.create_image(ALIGNMENT_ROI[0], ALIGNMENT_ROI[1], anchor="nw")

        panel = tk.Frame(self.window, bg="#111820", bd=1, relief="solid")
        panel.place(x=22, y=22, width=770, height=390)
        tk.Label(
            panel,
            text="虚像对齐循环压力测试",
            bg="#111820",
            fg="#ffffff",
            font=("Microsoft YaHei UI", 20, "bold"),
        ).place(x=24, y=18)
        tk.Label(
            panel,
            text="完成响应后立即关闭虚像、切换 ROI，再按设定间隔开始下一轮",
            bg="#111820",
            fg="#9fb0bc",
            font=("Microsoft YaHei UI", 11),
        ).place(x=25, y=62)

        self.cycles_var = tk.StringVar(value=str(max(0, initial_cycles)))
        self.interval_var = tk.StringVar(value=str(max(0, initial_interval_ms)))
        self.timeout_var = tk.StringVar(value=str(max(0.5, initial_timeout_seconds)))
        self.visible_hold_var = tk.StringVar(value=str(max(0, initial_visible_hold_ms)))
        fields = (
            ("循环次数（0=持续）", self.cycles_var, 25),
            ("轮间等待（毫秒）", self.interval_var, 205),
            ("虚像保持（毫秒）", self.visible_hold_var, 385),
            ("单轮超时（秒）", self.timeout_var, 565),
        )
        for label, variable, x in fields:
            tk.Label(
                panel,
                text=label,
                bg="#111820",
                fg="#d9e2e8",
                font=("Microsoft YaHei UI", 10),
            ).place(x=x, y=104)
            ttk.Entry(panel, textvariable=variable, width=14).place(x=x, y=132, width=160, height=30)

        self.start_button = ttk.Button(panel, text="开始", command=self.start)
        self.start_button.place(x=25, y=180, width=150, height=38)
        self.stop_button = ttk.Button(panel, text="停止", command=lambda: self.stop("user_stop"))
        self.stop_button.place(x=190, y=180, width=150, height=38)
        ttk.Button(panel, text="关闭", command=self.close).place(x=355, y=180, width=150, height=38)
        ttk.Button(panel, text="打开日志目录", command=self.open_log_directory).place(
            x=520, y=180, width=190, height=38
        )

        self.status_var = tk.StringVar(value="准备就绪")
        self.sample_var = tk.StringVar(value="")
        self.metrics_var = tk.StringVar(value="")
        tk.Label(
            panel,
            textvariable=self.status_var,
            anchor="w",
            bg="#111820",
            fg="#ffd36a",
            font=("Microsoft YaHei UI", 11, "bold"),
        ).place(x=25, y=238, width=690, height=28)
        tk.Label(
            panel,
            textvariable=self.sample_var,
            anchor="nw",
            justify="left",
            bg="#111820",
            fg="#d9e2e8",
            font=("Consolas", 10),
        ).place(x=25, y=272, width=710, height=45)
        tk.Label(
            panel,
            textvariable=self.metrics_var,
            anchor="nw",
            justify="left",
            bg="#111820",
            fg="#9fb0bc",
            font=("Microsoft YaHei UI", 10),
        ).place(x=25, y=322, width=710, height=55)

        self.window.bind("<Escape>", lambda _event: self.close())
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.show_sample(0)
        self.window.after(150, self._focus)
        self._write_report("ready")
        if autostart:
            self.window.after(250, self.start)

    def _focus(self) -> None:
        self.window.lift()
        self.window.attributes("-topmost", True)
        self.window.focus_force()

    def _schedule(self, delay_ms: int, callback: Any) -> None:
        if self._after_id is not None:
            try:
                self.window.after_cancel(self._after_id)
            except Exception:
                pass
        self._after_id = self.window.after(max(0, delay_ms), callback)

    def show_sample(self, index: int) -> ReplaySample:
        self.index = index % len(self.samples)
        sample = self.samples[self.index]
        with Image.open(sample.image_path) as source:
            image = source.convert("RGB")
        expected_size = ALIGNMENT_ROI[2:]
        if image.size != expected_size:
            raise RuntimeError(
                f"Unexpected ROI size for {sample.image_path}: {image.size}, expected {expected_size}"
            )
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.itemconfigure(self.image_item, image=self.photo)
        self.sample_var.set(
            f"ROI {self.index + 1}/{len(self.samples)}  expected={sample.floor}\n{sample.name}"
        )
        self.window.update_idletasks()
        return sample

    def _settings(self) -> tuple[int, int, float, int]:
        cycles = max(0, int(self.cycles_var.get().strip()))
        interval_ms = max(0, int(self.interval_var.get().strip()))
        timeout_seconds = max(0.5, float(self.timeout_var.get().strip()))
        visible_hold_ms = max(0, int(self.visible_hold_var.get().strip()))
        return cycles, interval_ms, timeout_seconds, visible_hold_ms

    def start(self) -> None:
        if self.running:
            return
        try:
            self._settings()
        except ValueError:
            self.status_var.set("参数无效：请输入有效数字")
            return
        self.running = True
        self.results.clear()
        self.completed_cycles = 0
        self.run_started_at = time.perf_counter()
        self._initial_resources = process_resource_snapshot()
        self.start_button.state(["disabled"])
        self.status_var.set("压力测试启动中")
        diagnostic_event(
            "overlay_stress_test_started",
            sample_count=len(self.samples),
            cycles=self._settings()[0],
            between_cycles_ms=self._settings()[1],
            timeout_seconds=self._settings()[2],
            visible_hold_ms=self._settings()[3],
            report_path=str(self.report_path),
            resources=self._initial_resources,
        )
        self._write_report("running")
        self._schedule(0, self._begin_cycle)

    def _begin_cycle(self) -> None:
        self._after_id = None
        if not self.running:
            return
        cycle_limit, _interval_ms, _timeout, _visible_hold_ms = self._settings()
        if cycle_limit and self.completed_cycles >= cycle_limit:
            self.stop("completed")
            return

        cycle_number = self.completed_cycles + 1
        sample = self.show_sample(self.completed_cycles)
        self._current_cycle_target = cycle_number
        self._current_sample = sample
        self._aligned_at = None
        self._aligned_event = None
        self._pipeline_returned_at = None
        self.app._route_overlay_cancel_reason = "stress_cycle_prepare"
        self.app._cancel_route_overlay_generation()
        self.app._first_location_map_zoom_pending = False
        self.app._first_floor_side_door_constraint_active = False
        self.app._second_floor_transition_constraint_active = False
        self.cycle_started_at = time.perf_counter()
        self.status_var.set(f"第 {cycle_number} 轮：正在定位")
        diagnostic_event(
            "overlay_stress_cycle_started",
            cycle=cycle_number,
            sample_index=self.index,
            sample_name=sample.name,
            expected_floor=sample.floor,
            resources=process_resource_snapshot(),
        )
        self._write_report("running", active_cycle=cycle_number, active_sample=sample.name)
        try:
            self.app._request_map_location_after_toggle(None)
            self.current_request_id = self.app._route_overlay_request_id
        except BaseException as exc:
            self._finish_cycle("exception", error=repr(exc))
            return
        self._schedule(POLL_INTERVAL_MS, self._poll_cycle)

    def _on_aligned_overlay_rendered(self, event: dict[str, Any]) -> None:
        if not self.running or self._current_sample is None:
            return
        request_id = event.get("visible_request_id")
        if (
            not bool(event.get("shown", False))
            or self.current_request_id is None
            or request_id != self.current_request_id
            or self._aligned_at is not None
        ):
            return
        self._aligned_at = time.perf_counter()
        self._aligned_event = dict(event)
        response_ms = round((self._aligned_at - self.cycle_started_at) * 1000.0, 3)
        diagnostic_event(
            "overlay_stress_alignment_reached",
            cycle=self._current_cycle_target,
            request_id=self.current_request_id,
            sample_name=self._current_sample.name,
            response_ms=response_ms,
            aligned_event=event,
        )
        _cycles, _interval, _timeout, visible_hold_ms = self._settings()
        if visible_hold_ms <= 0:
            self.app._route_overlay_cancel_reason = "stress_aligned_overlay_rendered"
            self.app._cancel_route_overlay_generation()

    def _poll_cycle(self) -> None:
        self._after_id = None
        if not self.running or self._current_sample is None:
            return
        elapsed = time.perf_counter() - self.cycle_started_at
        _cycles, _interval, timeout_seconds, visible_hold_ms = self._settings()
        request_id = self.current_request_id
        active_id = self.app._active_route_overlay_request_id
        if active_id is None:
            if request_id is not None and self._aligned_at is not None:
                if self._pipeline_returned_at is None:
                    self._pipeline_returned_at = time.perf_counter()
                visible_until = self._aligned_at + (visible_hold_ms / 1000.0)
                remaining_ms = round((visible_until - time.perf_counter()) * 1000.0)
                if remaining_ms > 0:
                    self._schedule(remaining_ms, self._poll_cycle)
                    return
                self._finish_cycle("success")
            else:
                visible_id = self.app._route_overlay_visible_request_id
                status_text = str(self.app.status_var.get())
                self._finish_cycle(
                    "no_overlay",
                    error=(
                        f"request={request_id}, active={active_id}, visible={visible_id}, "
                        f"app_status={status_text}"
                    ),
                )
            return
        if elapsed >= timeout_seconds:
            self._finish_cycle(
                "timeout",
                error=f"request {request_id} did not complete within {timeout_seconds:.3f}s",
            )
            return
        self._schedule(POLL_INTERVAL_MS, self._poll_cycle)

    def _finish_cycle(self, status: str, *, error: Optional[str] = None) -> None:
        sample = self._current_sample
        if sample is None:
            return
        finished_at = time.perf_counter()
        pipeline_returned_at = self._pipeline_returned_at or finished_at
        pipeline_return_ms = round((pipeline_returned_at - self.cycle_started_at) * 1000.0, 3)
        response_ms = (
            round((self._aligned_at - self.cycle_started_at) * 1000.0, 3)
            if self._aligned_at is not None
            else None
        )
        post_alignment_busy_ms = (
            round(pipeline_return_ms - response_ms, 3)
            if response_ms is not None
            else None
        )
        detected_floor = getattr(self.app, "_active_floor_suffix", None)
        aligned_event = self._aligned_event or {}
        visible = bool(aligned_event.get("shown", False))
        result = CycleResult(
            cycle=self._current_cycle_target,
            sample_index=self.index,
            sample_name=sample.name,
            expected_floor=sample.floor,
            request_id=self.current_request_id,
            status=status,
            response_ms=response_ms,
            pipeline_return_ms=pipeline_return_ms,
            post_alignment_busy_ms=post_alignment_busy_ms,
            aligned_phase=str(aligned_event.get("phase")) if aligned_event else None,
            detected_floor=detected_floor,
            floor_correct=detected_floor == sample.floor if detected_floor in {"1st", "2nd"} else None,
            overlay_visible=bool(visible),
            error=error,
            resources=process_resource_snapshot(),
        )
        self.results.append(result)
        self.completed_cycles += 1
        diagnostic_event("overlay_stress_cycle_completed", **asdict(result))

        self.app._route_overlay_cancel_reason = "stress_cycle_complete"
        self.app._cancel_route_overlay_generation()
        self.current_request_id = None
        self._current_sample = None
        self._update_metrics()
        self._write_report("running")
        _cycles, interval_ms, _timeout, _visible_hold_ms = self._settings()
        self._schedule(interval_ms, self._begin_cycle)

    def _update_metrics(self) -> None:
        successes = [item for item in self.results if item.status == "success"]
        durations = [item.response_ms for item in successes if item.response_ms is not None]
        floor_correct = sum(item.floor_correct is True for item in self.results)
        latest = self.results[-1] if self.results else None
        latest_text = (
            f"最新：{latest.status} / {latest.response_ms:.1f} ms / floor={latest.detected_floor}"
            if latest and latest.response_ms is not None
            else ""
        )
        average = statistics.fmean(durations) if durations else 0.0
        self.metrics_var.set(
            f"完成 {len(self.results)}，成功 {len(successes)}，楼层正确 {floor_correct}/{len(self.results)}，"
            f"平均响应 {average:.1f} ms\n{latest_text}"
        )
        self.status_var.set(f"第 {len(self.results)} 轮已完成，虚像已关闭")

    def _report_payload(self, status: str, **extra: Any) -> dict[str, Any]:
        successes = [item for item in self.results if item.status == "success"]
        durations = [item.response_ms for item in successes if item.response_ms is not None]
        final_resources = process_resource_snapshot()
        return {
            "status": status,
            "updated_at": datetime.now().astimezone().isoformat(),
            "report_path": str(self.report_path),
            "sample_count": len(self.samples),
            "settings": {
                "cycles": self._settings()[0],
                "between_cycles_ms": self._settings()[1],
                "timeout_seconds": self._settings()[2],
                "visible_hold_ms": self._settings()[3],
            },
            "summary": {
                "completed": len(self.results),
                "successes": len(successes),
                "failures": len(self.results) - len(successes),
                "floor_correct": sum(item.floor_correct is True for item in self.results),
                "average_response_ms": round(statistics.fmean(durations), 3) if durations else None,
                "minimum_response_ms": min(durations) if durations else None,
                "maximum_response_ms": max(durations) if durations else None,
                "elapsed_seconds": round(time.perf_counter() - self.run_started_at, 3)
                if self.run_started_at
                else 0.0,
            },
            "initial_resources": self._initial_resources,
            "current_resources": final_resources,
            "resource_delta": {
                key: round(float(final_resources[key]) - float(self._initial_resources[key]), 3)
                for key in ("working_set_mb", "private_mb", "gdi_handles", "user_handles", "thread_count")
                if key in final_resources and key in self._initial_resources
            },
            "cycles": [asdict(item) for item in self.results],
            **extra,
        }

    def _write_report(self, status: str, **extra: Any) -> None:
        try:
            payload = self._report_payload(status, **extra)
            temporary = self.report_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(self.report_path)
        except Exception:
            pass

    def stop(self, reason: str) -> None:
        if self._after_id is not None:
            try:
                self.window.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        was_running = self.running
        self.running = False
        self.app._route_overlay_cancel_reason = f"stress_test_{reason}"
        self.app._cancel_route_overlay_generation()
        self.start_button.state(["!disabled"])
        self.status_var.set(f"压力测试已停止：{reason}")
        self._write_report(reason)
        if was_running:
            summary_payload = self._report_payload(reason)
            diagnostic_event(
                "overlay_stress_test_stopped",
                reason=reason,
                report_path=str(self.report_path),
                summary=summary_payload.get("summary"),
                resource_delta=summary_payload.get("resource_delta"),
            )
        if reason == "completed" and self._exit_on_complete:
            self.window.after(100, self._shutdown)

    def open_log_directory(self) -> None:
        if sys.platform.startswith("win"):
            import os

            os.startfile(str(self.report_path.parent))  # type: ignore[attr-defined]

    def close(self) -> None:
        self.stop("window_closed")
        self._shutdown()

    def _shutdown(self) -> None:
        if getattr(self.app, "_aligned_overlay_rendered_observer", None) == self._on_aligned_overlay_rendered:
            self.app._aligned_overlay_rendered_observer = None
        try:
            self.window.destroy()
        finally:
            self.app.destroy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Route overlay response stress test")
    parser.add_argument("--cycles", type=int, default=DEFAULT_CYCLES)
    parser.add_argument("--interval-ms", type=int, default=DEFAULT_BETWEEN_CYCLES_MS)
    parser.add_argument("--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--visible-hold-ms", type=int, default=DEFAULT_VISIBLE_HOLD_MS)
    parser.add_argument("--autostart", action="store_true")
    parser.add_argument("--exit-on-complete", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    enable_physical_pixel_coordinates()
    samples = discover_samples()
    app = create_app()
    app._first_location_map_zoom_pending = False
    app._semantic_cv_initial_location_floors.update({"1st", "2nd"})
    app._semantic_cv_scale_retry_floors.clear()
    stress_window = RouteOverlayStressWindow(
        app,
        samples,
        initial_cycles=args.cycles,
        initial_interval_ms=args.interval_ms,
        initial_timeout_seconds=args.timeout_seconds,
        initial_visible_hold_ms=args.visible_hold_ms,
        autostart=args.autostart,
        exit_on_complete=args.exit_on_complete,
    )
    diagnostic_event("overlay_stress_interface_ready", samples=[sample.name for sample in samples])
    print(f"stress_report={stress_window.report_path}", flush=True)
    try:
        app.mainloop()
    finally:
        mark_clean_exit("route_overlay_stress_test_closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
