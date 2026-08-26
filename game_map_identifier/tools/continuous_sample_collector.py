from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import sys
import threading
import time
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.capture import CaptureError, CaptureInfo
from src.cnn_sample_capture import (
    FIXED_CNN_SAMPLE_APP_CONFIG,
    capture_fixed_cnn_sample_roi,
)
from src.profile_sample_store import ProfileSampleStore
from src.recognition_profiles import RecognitionProfile, get_recognition_profile


HOTKEY_ID = 0x5151
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
VK_P = 0x50
WM_HOTKEY = 0x0312


def collection_profile(profile: RecognitionProfile) -> RecognitionProfile:
    """Extend collection-only labels without changing the deployed model profile."""
    if profile.key != "nightmare" or "nightmare_14" in profile.labels:
        return profile
    return replace(profile, labels=profile.labels + ("nightmare_14",))


class ImagePanel(ttk.Frame):
    def __init__(self, master, title: str, width: int, height: int) -> None:
        super().__init__(master)
        self.width = width
        self.height = height
        self._photo: Optional[ImageTk.PhotoImage] = None
        ttk.Label(self, text=title).pack(anchor="w")
        self.label = ttk.Label(self, anchor="center", relief="solid")
        self.label.pack(fill="both", expand=True)

    def set_image(self, image: Optional[np.ndarray]) -> None:
        if image is None:
            self._photo = None
            self.label.configure(image="", text="No image")
            return
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        pil = Image.fromarray(rgb)
        pil.thumbnail((self.width, self.height), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (self.width, self.height), (32, 32, 32))
        x = (self.width - pil.width) // 2
        y = (self.height - pil.height) // 2
        canvas.paste(pil, (x, y))
        self._photo = ImageTk.PhotoImage(canvas)
        self.label.configure(image=self._photo, text="")


class GlobalPauseHotkey:
    def __init__(self, callback) -> None:
        self.callback = callback
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.ready = False
        self.error = ""
        self.thread_id: Optional[int] = None

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name="collector-hotkey", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        try:
            if self.thread_id is not None:
                ctypes.windll.user32.PostThreadMessageW(self.thread_id, 0, 0, 0)
        except Exception:
            pass

    def _run(self) -> None:
        user32 = ctypes.windll.user32
        self.thread_id = int(ctypes.windll.kernel32.GetCurrentThreadId())
        if not user32.RegisterHotKey(None, HOTKEY_ID, MOD_CONTROL | MOD_ALT, VK_P):
            self.error = "Failed to register Ctrl+Alt+P. Run as administrator or close other apps using this hotkey."
            return
        self.ready = True
        msg = wintypes.MSG()
        try:
            while not self.stop_event.is_set():
                ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret == 0 or ret == -1:
                    break
                if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID:
                    self.callback()
        finally:
            user32.UnregisterHotKey(None, HOTKEY_ID)
            self.thread_id = None


class ContinuousSampleCollector(tk.Tk):
    """Continuously capture samples into one manually selected map group.

    The selected map group is fixed while sampling is running. This tool does
    not run any recognition or matching; it only captures ROI images and writes
    them as labelled samples.
    """

    def __init__(self, profile: RecognitionProfile) -> None:
        super().__init__()
        self.profile = profile
        self.sample_store = ProfileSampleStore(ROOT, profile)

        first_map = profile.labels[0] if profile.labels else ""
        self.map_var = tk.StringVar(value=first_map)
        self.interval_var = tk.DoubleVar(value=2.5)
        self.running = False
        self.paused = False
        self.active_map_id = ""
        self.saved_this_run = 0
        self.control_path = ROOT / "config" / "collector_control.json"
        self.last_control_mtime = 0.0
        self.last_capture: Optional[CaptureInfo] = None
        self.last_roi: Optional[np.ndarray] = None
        self._capture_job: Optional[str] = None

        self.status_var = tk.StringVar(value="")
        self.run_var = tk.StringVar(value="Stopped")

        self.title(f"Continuous Sample Collector - {profile.display_name} - no recognition")
        self.geometry("1120x760")
        self.minsize(980, 680)
        self._build()
        self._bind_keys()
        self._refresh_counts()

        self.hotkey = GlobalPauseHotkey(lambda: self.after(0, self.toggle_pause))
        self.hotkey.start()
        self.after(800, self._show_hotkey_status)
        self.after(500, self._poll_control_file)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        toolbar = ttk.Frame(root)
        toolbar.pack(fill="x")
        ttk.Label(toolbar, text="Map group").pack(side="left")
        values = [f"{label} {self.profile.label_name(label)}" for label in self.profile.labels]
        self.map_combo = ttk.Combobox(toolbar, textvariable=self.map_var, values=values, width=22, state="readonly")
        if values:
            self.map_combo.set(values[0])
        self.map_combo.pack(side="left", padx=(4, 12))

        ttk.Label(toolbar, text="Interval seconds").pack(side="left")
        ttk.Spinbox(toolbar, textvariable=self.interval_var, from_=0.1, to=10.0, increment=0.1, width=6).pack(side="left", padx=(4, 12))
        ttk.Button(toolbar, text="Start (F6)", command=self.start_sampling).pack(side="left")
        ttk.Button(toolbar, text="Pause/Resume (Ctrl+Alt+P / F7)", command=self.toggle_pause).pack(side="left", padx=8)
        ttk.Button(toolbar, text="Stop (F8)", command=self.stop_sampling).pack(side="left")
        ttk.Button(toolbar, text="Exit", command=self.on_close).pack(side="right")

        ttk.Label(
            root,
            text=(
                f"Profile: {self.profile.display_name}; entry: {self.profile.entry_floor} / {self.profile.entry_door}. "
                "Select the known layout before Start. File commands: pause/resume/toggle/stop."
            ),
        ).pack(fill="x", pady=(8, 6))

        state_row = ttk.Frame(root)
        state_row.pack(fill="x")
        ttk.Label(state_row, text="State:").pack(side="left")
        ttk.Label(state_row, textvariable=self.run_var, font=("Microsoft YaHei UI", 12, "bold")).pack(side="left", padx=6)

        main = ttk.PanedWindow(root, orient="horizontal")
        main.pack(fill="both", expand=True, pady=(8, 0))

        left = ttk.Frame(main)
        right = ttk.Frame(main)
        main.add(left, weight=3)
        main.add(right, weight=1)

        self.raw_panel = ImagePanel(left, "Latest raw capture", 680, 330)
        self.roi_panel = ImagePanel(left, "Latest saved feature ROI", 680, 300)
        self.raw_panel.pack(fill="both", expand=True, pady=(0, 8))
        self.roi_panel.pack(fill="both", expand=True)

        ttk.Label(right, text="Sample counts").pack(anchor="w")
        self.counts_text = tk.Text(right, height=26, width=34, wrap="none")
        self.counts_text.pack(fill="both", expand=True, pady=(4, 8))
        self.counts_text.configure(state="disabled")

        ttk.Label(root, textvariable=self.status_var, relief="sunken", anchor="w").pack(fill="x", pady=(8, 0))

    def _bind_keys(self) -> None:
        self.bind("<F6>", lambda _event: self.start_sampling())
        self.bind("<F7>", lambda _event: self.toggle_pause())
        self.bind("<F8>", lambda _event: self.stop_sampling())
        self.bind("<Escape>", lambda _event: self.on_close())

    def _selected_map_id(self) -> str:
        raw = self.map_var.get().strip()
        return raw.split()[0] if raw else ""

    def _refresh_counts(self) -> None:
        counts = self.sample_store.counts()
        lines = [f"Profile: {self.profile.key}", f"Total: {sum(counts.values())}", ""]
        for map_id in sorted(counts):
            lines.append(f"{map_id:12s} {counts[map_id]:3d}  {self.profile.label_name(map_id)}")
        lines.extend(["", f"This run: {self.saved_this_run}"])
        self.counts_text.configure(state="normal")
        self.counts_text.delete("1.0", "end")
        self.counts_text.insert("1.0", "\n".join(lines))
        self.counts_text.configure(state="disabled")

    def _show_hotkey_status(self) -> None:
        if self.hotkey.ready:
            self.status_var.set("Global hotkey ready: Ctrl+Alt+P pauses/resumes sampling.")
        elif self.hotkey.error:
            self.status_var.set(self.hotkey.error)

    def _poll_control_file(self) -> None:
        try:
            if self.control_path.exists():
                mtime = self.control_path.stat().st_mtime
                if mtime > self.last_control_mtime:
                    self.last_control_mtime = mtime
                    with self.control_path.open("r", encoding="utf-8") as f:
                        data = json.load(f)
                    command = str(data.get("command", "")).strip().lower()
                    self._apply_control_command(command)
        except Exception as exc:
            self.status_var.set(f"Control file error: {exc}")
        finally:
            self.after(500, self._poll_control_file)

    def _apply_control_command(self, command: str) -> None:
        if command == "pause":
            if self.running and not self.paused:
                self.toggle_pause()
            else:
                self.status_var.set("Control command pause received, already paused or not running.")
        elif command == "resume":
            if self.running and self.paused:
                self.toggle_pause()
            else:
                self.status_var.set("Control command resume received, already running or not started.")
        elif command == "toggle":
            self.toggle_pause()
        elif command == "stop":
            self.stop_sampling()
        elif command:
            self.status_var.set(f"Unknown control command: {command}")

    def start_sampling(self) -> None:
        if self.running:
            return
        map_id = self._selected_map_id()
        if map_id not in self.profile.labels:
            messagebox.showerror("Invalid map", f"Please select a valid map group: {map_id}")
            return
        try:
            interval = float(self.interval_var.get())
        except Exception:
            interval = 2.5
            self.interval_var.set(interval)
        if interval < 0.1:
            messagebox.showerror("Interval too short", "Please use an interval of at least 0.1 second.")
            return
        self.active_map_id = map_id
        self.running = True
        self.paused = False
        self.saved_this_run = 0
        self.map_combo.configure(state="disabled")
        self.run_var.set(f"Running -> {map_id}, every {interval:.1f}s")
        self.status_var.set("Sampling started.")
        self._capture_once()

    def stop_sampling(self) -> None:
        if not self.running:
            return
        self.running = False
        self.paused = False
        self._cancel_capture_job()
        self.active_map_id = ""
        self.map_combo.configure(state="readonly")
        self.run_var.set("Stopped")
        self.status_var.set(f"Sampling stopped. Saved {self.saved_this_run} samples this run.")

    def toggle_pause(self) -> None:
        if not self.running:
            self.status_var.set("Not running. Press F6 or Start first.")
            return
        self.paused = not self.paused
        if self.paused:
            self._cancel_capture_job()
        self.run_var.set("Paused" if self.paused else f"Running -> {self.active_map_id}, every {float(self.interval_var.get()):.1f}s")
        self.status_var.set("Paused." if self.paused else "Resumed.")
        if not self.paused:
            self._schedule_next()

    def _schedule_next(self) -> None:
        if not self.running or self.paused:
            return
        self._cancel_capture_job()
        interval_ms = max(100, int(float(self.interval_var.get()) * 1000))
        self._capture_job = self.after(interval_ms, self._capture_once)

    def _cancel_capture_job(self) -> None:
        if self._capture_job is None:
            return
        try:
            self.after_cancel(self._capture_job)
        except tk.TclError:
            pass
        self._capture_job = None

    def _capture_once(self) -> None:
        self._capture_job = None
        if not self.running or self.paused:
            return
        try:
            capture, roi = capture_fixed_cnn_sample_roi()
            sample = self.sample_store.save(
                self.active_map_id,
                roi,
                roi_version=str(FIXED_CNN_SAMPLE_APP_CONFIG["current_map_feature_roi_version"]),
                note="continuous_collector_no_match",
            )
        except (CaptureError, ValueError, RuntimeError) as exc:
            self.status_var.set(f"Capture/save failed: {exc}")
            self._schedule_next()
            return

        self.last_capture = capture
        self.last_roi = roi
        self.saved_this_run += 1
        self.raw_panel.set_image(capture.image)
        self.roi_panel.set_image(roi)
        self._refresh_counts()
        self.status_var.set(f"Saved {sample['sample_id']} -> {sample['map_id']}.")
        self._schedule_next()

    def on_close(self) -> None:
        self.running = False
        self._cancel_capture_job()
        try:
            self.hotkey.stop()
        except Exception:
            pass
        self.destroy()


def validate_collector_setup(profile: RecognitionProfile) -> dict[str, object]:
    store = ProfileSampleStore(ROOT, profile)
    manifest = store.read_manifest()
    x, y, width, height = FIXED_CNN_SAMPLE_APP_CONFIG["screen_capture_roi"]
    if min(int(x), int(y)) < 0 or min(int(width), int(height)) <= 0:
        raise ValueError("fixed CNN capture ROI is invalid")
    manifest_labels = tuple(manifest.get("labels", profile.labels))
    accepted_labels = {profile.labels}
    if profile.key == "nightmare" and profile.labels[-1:] == ("nightmare_14",):
        accepted_labels.add(profile.labels[:-1])
    if manifest_labels not in accepted_labels:
        raise ValueError(f"manifest labels do not match profile {profile.key}")
    return {
        "profile": profile.key,
        "labels": len(profile.labels),
        "manifest": str(store.manifest_path),
        "sample_dir": str(store.sample_dir),
        "entry_floor": profile.entry_floor,
        "entry_door": profile.entry_door,
        "capture_roi": [int(x), int(y), int(width), int(height)],
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Continuously capture labelled CNN map samples without recognition.")
    parser.add_argument("--profile", default="difficulty", choices=("difficulty", "nightmare"))
    parser.add_argument("--check", action="store_true", help="Validate the selected profile without opening the GUI or capturing the screen.")
    args = parser.parse_args(argv)
    profile = collection_profile(get_recognition_profile(args.profile))
    if args.check:
        print(json.dumps(validate_collector_setup(profile), ensure_ascii=False, indent=2))
        return 0
    app = ContinuousSampleCollector(profile)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
