from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.capture import CaptureError, CaptureInfo, capture_from_config
from src.config import ConfigError, load_project_config, roi_from_app
from src.preprocess import preprocess_config_from_dict
from src.sample_database import ScreenshotSampleDatabase
from src.utils import crop_roi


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
        if image.ndim == 2:
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        pil.thumbnail((self.width, self.height), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (self.width, self.height), (32, 32, 32))
        x = (self.width - pil.width) // 2
        y = (self.height - pil.height) // 2
        canvas.paste(pil, (x, y))
        self._photo = ImageTk.PhotoImage(canvas)
        self.label.configure(image=self._photo, text="")


class ManualSampleCollector(tk.Tk):
    """Capture ROI samples and bind them to a user-selected map id.

    This tool intentionally does not call any matcher or recognition code. It
    only captures the configured ROI, lets the user choose the known map group,
    and saves the ROI into the screenshot sample manifest.
    """

    def __init__(self) -> None:
        super().__init__()
        self.project = load_project_config(ROOT)
        self.preprocess_config = preprocess_config_from_dict(self.project.app.get("preprocess"))
        self.sample_db = ScreenshotSampleDatabase(ROOT, self.project.maps, self.preprocess_config).load()

        self.last_capture: Optional[CaptureInfo] = None
        self.last_current_roi: Optional[np.ndarray] = None
        self.raw_photo: Optional[ImageTk.PhotoImage] = None

        first_map = next(iter(self.project.maps.keys()), "")
        self.map_var = tk.StringVar(value=first_map)
        self.status_var = tk.StringVar(value="")
        self.counts_var = tk.StringVar(value="")

        self.title("Manual Sample Collector - no recognition")
        self.geometry("1120x760")
        self.minsize(980, 680)
        self._build()
        self._bind_keys()
        self._refresh_counts()

    def _build(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        toolbar = ttk.Frame(root)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Capture ROI (F8)", command=self.capture_roi).pack(side="left")
        ttk.Label(toolbar, text="Map group").pack(side="left", padx=(14, 4))
        values = [f"{map_id} {cfg.name}" for map_id, cfg in self.project.maps.items()]
        self.map_combo = ttk.Combobox(toolbar, textvariable=self.map_var, values=values, width=22, state="readonly")
        if values:
            self.map_combo.set(values[0])
        self.map_combo.pack(side="left")
        ttk.Button(toolbar, text="Save to group (F10 / S)", command=self.save_to_group).pack(side="left", padx=8)
        ttk.Button(toolbar, text="Save pending (F11)", command=self.save_pending).pack(side="left")
        ttk.Button(toolbar, text="Exit (Esc)", command=self.destroy).pack(side="right")

        hint = ttk.Label(
            root,
            text="This collector only captures and saves manually labelled samples. It does not run Top5 matching or recognition.",
        )
        hint.pack(fill="x", pady=(8, 6))

        main = ttk.PanedWindow(root, orient="horizontal")
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main)
        right = ttk.Frame(main)
        main.add(left, weight=3)
        main.add(right, weight=1)

        self.raw_panel = ImagePanel(left, "Raw capture preview", 680, 330)
        self.roi_panel = ImagePanel(left, "Current feature ROI preview", 680, 300)
        self.raw_panel.pack(fill="both", expand=True, pady=(0, 8))
        self.roi_panel.pack(fill="both", expand=True)

        ttk.Label(right, text="Sample counts").pack(anchor="w")
        self.counts_text = tk.Text(right, height=26, width=32, wrap="none")
        self.counts_text.pack(fill="both", expand=True, pady=(4, 8))
        self.counts_text.configure(state="disabled")

        ttk.Label(root, textvariable=self.status_var, relief="sunken", anchor="w").pack(fill="x", pady=(8, 0))

    def _bind_keys(self) -> None:
        self.bind("<F8>", lambda _event: self.capture_roi())
        self.bind("<F10>", lambda _event: self.save_to_group())
        self.bind("<F11>", lambda _event: self.save_pending())
        self.bind("<s>", lambda _event: self.save_to_group())
        self.bind("<S>", lambda _event: self.save_to_group())
        self.bind("<Escape>", lambda _event: self.destroy())

    def _selected_map_id(self) -> str:
        raw = self.map_var.get().strip()
        return raw.split()[0] if raw else ""

    def _refresh_counts(self) -> None:
        counts: dict[str, int] = {map_id: 0 for map_id in self.project.maps}
        for sample in self.sample_db.samples:
            counts[sample.map_id] = counts.get(sample.map_id, 0) + 1

        lines = [f"Total: {len(self.sample_db.samples)}", ""]
        for map_id in sorted(counts):
            name = self.project.maps[map_id].name
            lines.append(f"{map_id:6s} {counts[map_id]:3d}  {name}")
        lines.extend(["", f"Pending: {self.sample_db.pending_count()}"])

        self.counts_text.configure(state="normal")
        self.counts_text.delete("1.0", "end")
        self.counts_text.insert("1.0", "\n".join(lines))
        self.counts_text.configure(state="disabled")

    def capture_roi(self) -> None:
        try:
            capture = capture_from_config(self.project.app, allow_fallback=True)
            current_roi = crop_roi(
                capture.image,
                roi_from_app(self.project.app, "current_map_feature_roi"),
                "current_map_feature_roi",
            )
        except (CaptureError, ValueError) as exc:
            self.status_var.set(f"Capture failed: {exc}")
            messagebox.showerror("Capture failed", str(exc))
            return

        self.last_capture = capture
        self.last_current_roi = current_roi
        self.raw_panel.set_image(capture.image)
        self.roi_panel.set_image(current_roi)
        self.status_var.set(f"Captured ROI {current_roi.shape[1]}x{current_roi.shape[0]} from {capture.roi}. Choose a group, then press F10.")

    def save_to_group(self) -> None:
        if self.last_current_roi is None:
            self.status_var.set("No captured ROI. Press F8 first.")
            return
        map_id = self._selected_map_id()
        if map_id not in self.project.maps:
            messagebox.showerror("Invalid map", f"Please select a valid map group: {map_id}")
            return
        sample = self.sample_db.save_sample(
            map_id,
            self.last_current_roi,
            note="manual_collector_no_match",
            app_config=self.project.app,
        )
        self._refresh_counts()
        self.status_var.set(f"Saved {sample.sample_id} -> {sample.map_id}. Press F8 for the next sample.")

    def save_pending(self) -> None:
        if self.last_current_roi is None:
            self.status_var.set("No captured ROI. Press F8 first.")
            return
        item = self.sample_db.save_pending_sample(
            self.last_current_roi,
            note="manual_collector_no_match",
            app_config=self.project.app,
        )
        self._refresh_counts()
        self.status_var.set(f"Saved pending sample {item['sample_id']}.")


def main() -> int:
    try:
        app = ManualSampleCollector()
    except ConfigError as exc:
        print(f"Startup failed: {exc}", file=sys.stderr)
        return 2
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
