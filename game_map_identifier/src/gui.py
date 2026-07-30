from __future__ import annotations

import logging
import ctypes
from dataclasses import dataclass
import importlib.util
import json
import queue
import re
import socket
import subprocess
import threading
from ctypes import wintypes
from pathlib import Path
import sys
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from .alignment import align_unknown_to_known, load_known_anchor, resolve_config_path
from .capture import CaptureError, CaptureInfo, capture_from_config
from .cnn_sample_capture import capture_scaled_cnn_recognition_roi
from .config import ProjectConfig, roi_from_app, save_app_config
from .global_hotkey import GlobalHotkeyListener
from .location_capture import (
    CaptureGeometry,
    PersistentRealtimeCapture,
    capture_location_roi,
    capture_location_roi_with_geometry,
)
from .map_database import MapDatabase
from .matcher import MatchSummary
from .matcher import MatchResult
from .preprocess import PreprocessConfig
from .sample_database import ScreenshotSampleDatabase
from .realtime_anchor import RealtimeLocalizationAnchor
from .realtime_overlay_controller import OverlayState, RealtimeOverlayController, TrackingContext
from .realtime_tracking_client import RealtimeTrackingClient
from .route_transform import build_template_from_route_matrix
from .structure_registration import StructureRegistrationResult, align_structure_to_known, parse_scales, resolve_template_path
from .tracked_map_overlay import TrackedMapOverlay
from .utils import crop_roi, ensure_dir, imread_unicode, imwrite_unicode, make_side_by_side, timestamp

LOGGER = logging.getLogger(__name__)

HOTKEY_DEFAULTS = {
    "recognize": "F8",
    "confirm": "F3",
    "switch_layout": "F1",
    "locate_first_floor": "F2",
    "locate_second_floor": "F5",
    "toggle_realtime_overlay": "F7",
    "toggle_realtime_scale_lock": "F9",
}
HOTKEY_LABELS = {
    "recognize": "开始识别",
    "confirm": "确认地图",
    "switch_layout": "切换同结构布局",
    "locate_first_floor": "一楼定位",
    "locate_second_floor": "二楼切换并定位",
    "toggle_realtime_overlay": "实时同比覆盖",
    "toggle_realtime_scale_lock": "锁定实时缩放",
}
HOTKEY_KEYS = tuple(f"F{index}" for index in range(1, 13))


class _TkScheduler:
    def __init__(self, root: tk.Misc) -> None:
        self.root = root

    def call_later(self, delay_ms: int, callback):
        return self.root.after(delay_ms, callback)

    def cancel(self, token) -> None:
        self.root.after_cancel(token)


@dataclass(frozen=True)
class _CheatsheetSnapshot:
    visible: bool
    collapsed: bool
    content: Optional[tuple[str, tuple]]


class _CheatsheetAdapter:
    def __init__(self, cheatsheet: "CheatSheetWindow") -> None:
        self.cheatsheet = cheatsheet

    def snapshot(self) -> _CheatsheetSnapshot:
        visible = (
            str(self.cheatsheet.window.state()) != "withdrawn"
            or str(self.cheatsheet.anchor.state()) != "withdrawn"
        )
        return _CheatsheetSnapshot(
            visible=visible,
            collapsed=bool(self.cheatsheet.is_collapsed),
            content=self.cheatsheet._last_content,
        )

    def hide(self) -> None:
        self.cheatsheet.hide()

    def restore(self, snapshot: _CheatsheetSnapshot) -> None:
        self.cheatsheet._last_content = snapshot.content
        if not snapshot.visible:
            self.cheatsheet.hide()
            return
        if snapshot.content is not None:
            self.cheatsheet._rerender_last_content()
        self.cheatsheet.set_collapsed(snapshot.collapsed)


class ImagePanel(ttk.Frame):
    def __init__(self, master, title: str, width: int = 300, height: int = 220) -> None:
        super().__init__(master)
        self.width = width
        self.height = height
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._display_info: Optional[tuple[int, int, int, int, int, int]] = None
        ttk.Label(self, text=title).pack(anchor="w")
        self.label = ttk.Label(self, relief="solid", anchor="center")
        self.label.pack(fill="both", expand=True)

    def set_image(self, image: Optional[np.ndarray]) -> None:
        if image is None:
            self.label.configure(image="", text="暂无图像")
            self._photo = None
            self._display_info = None
            return
        src_h, src_w = image.shape[:2]
        if image.ndim == 2:
            pil = Image.fromarray(image)
        else:
            pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        pil.thumbnail((self.width, self.height), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (self.width, self.height), (32, 32, 32))
        x = (self.width - pil.width) // 2
        y = (self.height - pil.height) // 2
        canvas.paste(pil.convert("RGB"), (x, y))
        self._display_info = (x, y, pil.width, pil.height, src_w, src_h)
        self._photo = ImageTk.PhotoImage(canvas)
        self.label.configure(image=self._photo, text="")

    def widget_to_image_point(self, event_x: int, event_y: int) -> Optional[tuple[float, float]]:
        if self._display_info is None:
            return None
        x, y, display_w, display_h, src_w, src_h = self._display_info
        if event_x < x or event_y < y or event_x >= x + display_w or event_y >= y + display_h:
            return None
        return (
            float((event_x - x) * src_w / max(display_w, 1)),
            float((event_y - y) * src_h / max(display_h, 1)),
        )

class CheatSheetWindow:
    def __init__(self, master: tk.Tk, project_config: ProjectConfig) -> None:
        self.master = master
        self.project_config = project_config
        self._last_content: Optional[tuple[str, tuple]] = None
        self.window = tk.Toplevel(master)
        self.window.withdraw()
        self.window.overrideredirect(True)
        self.window.configure(bg="#05070a")
        self.window.attributes("-topmost", True)
        self.alpha = float(project_config.app.get("cheatsheet_alpha", 0.82))
        self.window.attributes("-alpha", self.alpha)
        self.photo: Optional[ImageTk.PhotoImage] = None
        self._image_display_info: Optional[tuple[int, int, int, int, int, int]] = None
        self._click_handler = None
        self._hud_click_passthrough_enabled = True
        self._hud_hit_test_procs: dict[int, object] = {}
        default_height = int(project_config.app.get("cheatsheet_height", 480))
        default_y = max(0, self.master.winfo_screenheight() // 2 - default_height // 2)
        self.x = int(project_config.app.get("cheatsheet_x", 0))
        self.y = int(project_config.app.get("cheatsheet_y", default_y))
        self._drag_offset_x = 0
        self._drag_offset_y = 0
        self.is_collapsed = False

        self.body = tk.Label(self.window, bg="#05070a", bd=0, highlightthickness=0)
        self.body.pack(fill="both", expand=True)
        self.window.bind("<ButtonPress-1>", self._handle_body_click)
        self.body.bind("<ButtonPress-1>", self._handle_body_click)
        self.anchor = tk.Toplevel(master)
        self.anchor.withdraw()
        self.anchor.overrideredirect(True)
        self.anchor.attributes("-topmost", True)
        self.anchor.attributes("-alpha", 0.78)
        self.anchor.configure(bg="#111827")
        self.anchor_label = tk.Label(
            self.anchor,
            text="移动小抄",
            bg="#111827",
            fg="#f9fafb",
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=8,
            pady=4,
            cursor="fleur",
        )
        self.anchor_label.pack(side="left")
        self.toggle_button = tk.Button(
            self.anchor,
            text="最小化",
            bg="#111827",
            fg="#f9fafb",
            activebackground="#1f2937",
            activeforeground="#f9fafb",
            relief="flat",
            bd=0,
            padx=8,
            pady=4,
            command=self.toggle_collapsed,
        )
        self.toggle_button.pack(side="left")
        self.anchor_label.bind("<ButtonPress-1>", self._start_drag)
        self.anchor_label.bind("<B1-Motion>", self._drag)

    def _geometry(self) -> tuple[int, int]:
        screen_w = max(1, self.master.winfo_screenwidth())
        screen_h = max(1, self.master.winfo_screenheight())
        width = int(self.project_config.app.get("cheatsheet_width", screen_w // 2))
        height = int(self.project_config.app.get("cheatsheet_height", screen_h // 2))
        width = max(320, min(width, screen_w))
        height = max(240, min(height, screen_h))
        self.x = max(0, min(int(self.x), max(0, screen_w - 1)))
        self.y = max(0, min(int(self.y), max(0, screen_h - 1)))
        self.window.geometry(f"{width}x{height}+{self.x}+{self.y}")
        self.anchor.geometry(f"+{self.x}+{self.y}")
        return width, height

    def set_alpha(self, value: float) -> None:
        self.alpha = max(0.25, min(1.0, float(value)))
        self.project_config.app["cheatsheet_alpha"] = self.alpha
        self.window.attributes("-alpha", self.alpha)
        self.window.update_idletasks()

    def set_size(self, width: int, height: int) -> None:
        screen_w = max(1, self.master.winfo_screenwidth())
        screen_h = max(1, self.master.winfo_screenheight())
        self.project_config.app["cheatsheet_width"] = max(320, min(int(width), screen_w))
        self.project_config.app["cheatsheet_height"] = max(240, min(int(height), screen_h))
        self._geometry()
        self._rerender_last_content()

    def set_position(self, x: int, y: int) -> None:
        self.x = int(x)
        self.y = int(y)
        self.project_config.app["cheatsheet_x"] = self.x
        self.project_config.app["cheatsheet_y"] = self.y
        self._geometry()

    def _start_drag(self, event: tk.Event) -> None:
        self._drag_offset_x = int(event.x_root) - self.x
        self._drag_offset_y = int(event.y_root) - self.y

    def _drag(self, event: tk.Event) -> None:
        self.set_position(int(event.x_root) - self._drag_offset_x, int(event.y_root) - self._drag_offset_y)

    def _ignore_body_click(self, _event: tk.Event) -> str:
        self.window.attributes("-topmost", True)
        self.anchor.attributes("-topmost", True)
        try:
            self.master.focus_force()
        except tk.TclError:
            pass
        return "break"

    def set_click_handler(self, handler) -> None:
        self._click_handler = handler
        self._set_hud_click_passthrough(False)

    def clear_click_handler(self) -> None:
        self._click_handler = None
        self._set_hud_click_passthrough(True)

    def _set_hud_click_passthrough(self, enabled: bool) -> None:
        self._hud_click_passthrough_enabled = bool(enabled)
        # Window styles are deliberately applied only after Tk has rendered
        # new content in _show_no_activate().  Updating them before rendering
        # can leave a layered Tk toplevel blank on some Windows builds.

    def _display_point_to_image_point(self, event_x: int, event_y: int) -> Optional[tuple[float, float]]:
        if self._image_display_info is None:
            return None
        x, y, display_w, display_h, src_w, src_h = self._image_display_info
        if event_x < x or event_y < y or event_x >= x + display_w or event_y >= y + display_h:
            return None
        return (
            float((event_x - x) * src_w / max(display_w, 1)),
            float((event_y - y) * src_h / max(display_h, 1)),
        )

    def _handle_body_click(self, event: tk.Event) -> str:
        self.window.attributes("-topmost", True)
        self.anchor.attributes("-topmost", True)
        point = self._display_point_to_image_point(int(event.x), int(event.y))
        if point is not None and self._click_handler is not None:
            try:
                handled = bool(self._click_handler(point))
                if handled:
                    return "break"
            except Exception:
                LOGGER.exception("cheatsheet click handler failed")
        try:
            self.master.focus_force()
        except tk.TclError:
            pass
        return "break"

    def toggle_collapsed(self) -> None:
        self.set_collapsed(not self.is_collapsed)

    def set_collapsed(self, collapsed: bool) -> None:
        self.is_collapsed = collapsed
        if collapsed:
            self.window.withdraw()
            self.toggle_button.configure(text="展开")
        else:
            self.window.deiconify()
            self.window.lift()
            self.toggle_button.configure(text="最小化")
        self.anchor.deiconify()
        self.anchor.lift()
        self.anchor.attributes("-topmost", True)

    def show_map(self, map_id: str, confidence: float) -> None:
        width, height = self._geometry()
        cfg = self.project_config.maps.get(map_id)
        if cfg is None:
            return
        image = imread_unicode(cfg.full_image)
        if image is None:
            self.show_message(f"无法读取完整地图：{map_id}", title="小抄界面")
            return
        self.show_image(image, title=f"{map_id} / {cfg.name}    CNN {confidence:.3f}")

    def show_image(self, image: np.ndarray, title: str, footer: str = "", compact_footer: bool = False) -> None:
        self.clear_click_handler()
        if footer:
            self._last_content = ("image_with_message", (image.copy(), title, footer, compact_footer))
            self._render_image_with_message(image, title, footer, compact_footer=compact_footer)
            return
        self._last_content = ("image", (image.copy(), title))
        self._render_image(image, title)

    def show_interactive_image(self, image: np.ndarray, title: str) -> None:
        """Render an image without clearing its registered image click handler."""
        self._last_content = ("interactive_image", (image.copy(), title))
        self._render_image(image, title)
        self._force_interactive_input_mode()

    def _force_interactive_input_mode(self) -> None:
        """Make a manual-choice sheet receive mouse input after it is painted."""
        self._hud_click_passthrough_enabled = False
        if not sys.platform.startswith("win"):
            return
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            gwl_exstyle = -20
            ws_ex_transparent = 0x00000020
            ga_root = 2
            swp_framechanged = 0x0020
            swp_no_move = 0x0002
            swp_no_size = 0x0001
            swp_no_activate = 0x0010
            hwnd = int(self.window.winfo_id())
            root_hwnd = int(user32.GetAncestor(hwnd, ga_root) or hwnd)
            for target_hwnd in {hwnd, root_hwnd}:
                style = user32.GetWindowLongW(target_hwnd, gwl_exstyle)
                user32.SetWindowLongW(target_hwnd, gwl_exstyle, style & ~ws_ex_transparent)
                user32.SetWindowPos(
                    target_hwnd,
                    0,
                    0,
                    0,
                    0,
                    0,
                    swp_framechanged | swp_no_move | swp_no_size | swp_no_activate,
                )
            self.window.update_idletasks()
        except Exception:
            LOGGER.debug("failed to enable interactive cheatsheet input", exc_info=True)

    def _render_image(self, image: np.ndarray, title: str) -> None:
        width, height = self._geometry()
        full = Image.new("RGB", (width, height), (5, 7, 10))
        draw = ImageDraw.Draw(full)
        title_h = 34
        draw.rectangle((0, 0, width, title_h), fill=(10, 14, 20))
        self._draw_fitted_text(draw, title, (10, 2, width - 10, title_h - 2), max_size=16, min_size=9, bold=True)
        pil = self._image_to_pil(image, trim_dark_border=self._click_handler is None)
        image_h = max(1, height - title_h)
        pil.thumbnail((width, image_h), Image.Resampling.LANCZOS)
        x = (width - pil.width) // 2
        y = title_h + (image_h - pil.height) // 2
        full.paste(pil, (x, y))
        self._image_display_info = (x, y, pil.width, pil.height, image.shape[1], image.shape[0])
        self.photo = ImageTk.PhotoImage(full)
        self.body.configure(image=self.photo)
        self._show_no_activate(width, height)
        self.window.update_idletasks()

    def show_image_with_message(self, image: np.ndarray, title: str, message: str) -> None:
        self._last_content = ("image_with_message", (image.copy(), title, message, False))
        self._render_image_with_message(image, title, message, compact_footer=False)

    def _render_image_with_message(self, image: np.ndarray, title: str, message: str, *, compact_footer: bool = False) -> None:
        width, height = self._geometry()
        full = Image.new("RGB", (width, height), (5, 7, 10))
        draw = ImageDraw.Draw(full)
        title_h = 34
        footer_h = 30 if compact_footer else min(max(84, int(height * 0.30)), max(60, height - title_h - 70))
        draw.rectangle((0, 0, width, title_h), fill=(10, 14, 20))
        self._draw_fitted_text(draw, title, (10, 2, width - 10, title_h - 2), max_size=16, min_size=9, bold=True)
        pil = self._image_to_pil(image, trim_dark_border=self._click_handler is None)
        image_h = max(1, height - title_h - footer_h)
        pil.thumbnail((width, image_h), Image.Resampling.LANCZOS)
        x = (width - pil.width) // 2
        y = title_h + (image_h - pil.height) // 2
        full.paste(pil, (x, y))
        self._image_display_info = (x, y, pil.width, pil.height, image.shape[1], image.shape[0])
        draw.rectangle((0, height - footer_h, width, height), fill=(10, 14, 20))
        if compact_footer:
            self._draw_fitted_text(
                draw,
                message,
                (10, height - footer_h + 4, width - 10, height - 4),
                max_size=16,
                min_size=6,
                bold=True,
                spacing=0,
            )
        else:
            self._draw_fitted_text(
                draw,
                message,
                (16, height - footer_h + 8, width - 16, height - 8),
                max_size=18,
                min_size=6,
                bold=True,
                spacing=5,
            )
        self.photo = ImageTk.PhotoImage(full)
        self.body.configure(image=self.photo)
        self._show_no_activate(width, height)
        self.window.update_idletasks()

    def show_message(self, message: str, title: str = "识别提示") -> None:
        self.clear_click_handler()
        self._last_content = ("message", (message, title))
        self._render_message(message, title)

    def _render_message(self, message: str, title: str = "识别提示") -> None:
        width, height = self._geometry()
        full = Image.new("RGB", (width, height), (5, 7, 10))
        draw = ImageDraw.Draw(full)
        title_h = 34
        draw.rectangle((0, 0, width, title_h), fill=(10, 14, 20))
        self._draw_fitted_text(draw, title, (10, 2, width - 10, title_h - 2), max_size=16, min_size=9, bold=True)
        self._draw_fitted_text(
            draw,
            message,
            (24, title_h + 18, width - 24, height - 18),
            max_size=20,
            min_size=6,
            bold=True,
            spacing=8,
        )
        self.photo = ImageTk.PhotoImage(full)
        self._image_display_info = None
        self.body.configure(image=self.photo)
        self._show_no_activate(width, height)
        self.window.update_idletasks()

    def _rerender_last_content(self) -> None:
        if self._last_content is None:
            return
        kind, payload = self._last_content
        if kind == "image":
            image, title = payload
            self._render_image(image, title)
        elif kind == "image_with_message":
            image, title, message, compact_footer = payload
            self._render_image_with_message(image, title, message, compact_footer=compact_footer)
        elif kind == "interactive_image":
            image, title = payload
            self._render_image(image, title)
        elif kind == "message":
            message, title = payload
            self._render_message(message, title)

    def _font(self, size: int, bold: bool = False) -> ImageFont.ImageFont:
        try:
            name = "msyhbd.ttc" if bold else "msyh.ttc"
            return ImageFont.truetype(name, size)
        except OSError:
            return ImageFont.load_default()

    def _image_to_pil(self, image: np.ndarray, *, trim_dark_border: bool = True) -> Image.Image:
        if trim_dark_border and bool(self.project_config.app.get("cheatsheet_trim_dark_border", True)):
            image = self._trim_dark_border(image)
        if image.ndim == 2:
            return Image.fromarray(image).convert("RGB")
        return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    def _trim_dark_border(self, image: np.ndarray) -> np.ndarray:
        if image.size == 0:
            return image
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        threshold = int(self.project_config.app.get("cheatsheet_trim_dark_threshold", 12))
        mask = gray > threshold
        if int(mask.sum()) < 64:
            return image
        ys, xs = np.where(mask)
        h, w = gray.shape[:2]
        margin = int(self.project_config.app.get("cheatsheet_trim_dark_margin", 8))
        x0 = max(0, int(xs.min()) - margin)
        x1 = min(w, int(xs.max()) + margin + 1)
        y0 = max(0, int(ys.min()) - margin)
        y1 = min(h, int(ys.max()) + margin + 1)
        if (x1 - x0) < int(w * 0.55) or (y1 - y0) < int(h * 0.55):
            return image
        if x0 <= 0 and y0 <= 0 and x1 >= w and y1 >= h:
            return image
        return image[y0:y1, x0:x1].copy()

    def _draw_fitted_text(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        box: tuple[int, int, int, int],
        *,
        max_size: int,
        min_size: int,
        bold: bool,
        spacing: int = 4,
        fill: tuple[int, int, int] = (249, 250, 251),
    ) -> None:
        x0, y0, x1, y1 = box
        box_w = max(1, x1 - x0)
        box_h = max(1, y1 - y0)
        fitted_font = self._font(min_size, bold=bold)
        fitted_lines = self._wrap_text(draw, text, fitted_font, box_w)
        fitted_spacing = max(1, spacing)
        for size in range(max_size, min_size - 1, -1):
            font = self._font(size, bold=bold)
            lines = self._wrap_text(draw, text, font, box_w)
            line_h = self._line_height(draw, font)
            total_h = len(lines) * line_h + max(0, len(lines) - 1) * spacing
            if total_h <= box_h:
                fitted_font = font
                fitted_lines = lines
                fitted_spacing = spacing
                break
        draw.multiline_text((x0, y0), "\n".join(fitted_lines), fill=fill, font=fitted_font, spacing=fitted_spacing)

    def _wrap_text(self, draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
        lines: list[str] = []
        for raw_line in str(text).splitlines() or [""]:
            current = ""
            for char in raw_line:
                candidate = current + char
                if current and self._text_width(draw, candidate, font) > max_width:
                    lines.append(current)
                    current = char
                else:
                    current = candidate
            lines.append(current)
        return lines

    def _text_width(self, draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> int:
        bbox = draw.textbbox((0, 0), text, font=font)
        return int(bbox[2] - bbox[0])

    def _line_height(self, draw: ImageDraw.ImageDraw, font: ImageFont.ImageFont) -> int:
        bbox = draw.textbbox((0, 0), "汉Ay", font=font)
        return max(1, int(bbox[3] - bbox[1]))

    def hide(self) -> None:
        self.window.withdraw()
        self.anchor.withdraw()

    def _install_hud_hit_test_passthrough(self) -> None:
        if not sys.platform.startswith("win"):
            return
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            get_window_long = user32.GetWindowLongPtrW
            set_window_long = user32.SetWindowLongPtrW
            call_window_proc = user32.CallWindowProcW
            try:
                get_window_long.restype = ctypes.c_void_p
                set_window_long.restype = ctypes.c_void_p
                call_window_proc.restype = ctypes.c_ssize_t
            except AttributeError:
                pass
            wndproc_type = ctypes.WINFUNCTYPE(
                ctypes.c_ssize_t,
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_size_t,
                ctypes.c_ssize_t,
            )
            gwl_wndproc = -4
            wm_nchittest = 0x0084
            ht_transparent = -1
            ht_client = 1
            ga_root = 2
            handles: set[int] = set()
            for widget in (self.window, self.body):
                hwnd = int(widget.winfo_id())
                handles.add(hwnd)
                try:
                    root_hwnd = int(user32.GetAncestor(hwnd, ga_root) or hwnd)
                    handles.add(root_hwnd)
                except Exception:
                    pass
            for hwnd in handles:
                if hwnd in self._hud_hit_test_procs:
                    continue
                original_proc = get_window_long(hwnd, gwl_wndproc)

                @wndproc_type
                def hit_test_proc(window_handle, message, wparam, lparam, original=original_proc):
                    if message == wm_nchittest:
                        return ht_transparent if self._hud_click_passthrough_enabled else ht_client
                    return call_window_proc(original, window_handle, message, wparam, lparam)

                set_window_long(hwnd, gwl_wndproc, ctypes.cast(hit_test_proc, ctypes.c_void_p).value)
                self._hud_hit_test_procs[hwnd] = hit_test_proc
        except Exception:
            LOGGER.debug("failed to install cheatsheet hit-test passthrough", exc_info=True)

    def _show_no_activate(self, width: int, height: int) -> None:
        if not self.is_collapsed:
            self.window.deiconify()
        self.anchor.deiconify()
        if not self.is_collapsed:
            self.window.lift()
        self.anchor.lift()
        if not self.is_collapsed:
            self.window.attributes("-topmost", True)
        self.anchor.attributes("-topmost", True)
        if sys.platform.startswith("win"):
            try:
                hwnd = int(self.window.winfo_id())
                user32 = ctypes.windll.user32  # type: ignore[attr-defined]
                gwl_exstyle = -20
                ws_ex_toolwindow = 0x00000080
                ws_ex_transparent = 0x00000020
                hwnd_topmost = -1
                swp_showwindow = 0x0040
                swp_framechanged = 0x0020
                if not self.is_collapsed:
                    ga_root = 2
                    try:
                        root_hwnd = int(user32.GetAncestor(hwnd, ga_root) or hwnd)
                    except Exception:
                        root_hwnd = hwnd
                    for target_hwnd in {hwnd, root_hwnd}:
                        style = user32.GetWindowLongW(target_hwnd, gwl_exstyle)
                        style |= ws_ex_toolwindow
                        if self._hud_click_passthrough_enabled:
                            style |= ws_ex_transparent
                        else:
                            style &= ~ws_ex_transparent
                        user32.SetWindowLongW(target_hwnd, gwl_exstyle, style)
                    self.window.attributes("-alpha", self.alpha)
                    user32.SetWindowPos(root_hwnd, hwnd_topmost, self.x, self.y, width, height, swp_showwindow | swp_framechanged)
                    self.window.update_idletasks()
                    self._install_hud_hit_test_passthrough()
                anchor_hwnd = int(self.anchor.winfo_id())
                anchor_style = user32.GetWindowLongW(anchor_hwnd, gwl_exstyle)
                user32.SetWindowLongW(anchor_hwnd, gwl_exstyle, anchor_style | ws_ex_toolwindow)
            except Exception:
                LOGGER.debug("failed to apply no-activate style to cheatsheet", exc_info=True)


def make_top_candidate_contact_sheet(
    current_roi: np.ndarray,
    summary: MatchSummary,
    map_db: MapDatabase,
    sample_db: Optional[ScreenshotSampleDatabase] = None,
) -> np.ndarray:
    target_w, target_h = 180, 160
    header_h = 28

    def fit_tile(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        tile = np.full((target_h + header_h, target_w, 3), 32, dtype=np.uint8)
        h, w = image.shape[:2]
        scale = min(target_w / max(w, 1), target_h / max(h, 1))
        resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        y = header_h + (target_h - resized.shape[0]) // 2
        x = (target_w - resized.shape[1]) // 2
        tile[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        return tile

    def label(tile: np.ndarray, text: str) -> np.ndarray:
        out = tile.copy()
        cv2.putText(out, text[:26], (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 235, 235), 1, cv2.LINE_AA)
        return out

    tiles = [label(fit_tile(current_roi), "current ROI")]
    for idx, result in enumerate(summary.top3, 1):
        image = None
        if result.source in {"sample", "sample_map"} and sample_db is not None:
            image = sample_db.image_by_sample_id(result.sample_id)
        elif result.map_id in map_db.templates:
            image = map_db.templates[result.map_id].template
        if image is None:
            continue
        title = f"{idx} {result.map_id} f={result.final_score:.3f}"
        tiles.append(label(fit_tile(image), title))
    return np.hstack(tiles)


def base_map_id_from_alignment(map_id: str) -> str:
    for suffix in ("_1st", "_2nd"):
        if map_id.endswith(suffix):
            return map_id[: -len(suffix)]
    return map_id


def floor_template_dir(app: dict, floor_suffix: str) -> Path:
    if floor_suffix == "2nd":
        raw_dir = app.get(
            "second_floor_template_maps_dir",
            app.get("second_floor_structure_templates_dir", r"C:\Users\LD\Desktop\摸金工具\地图合集\二楼"),
        )
    else:
        raw_dir = app.get("floor_template_maps_dir", r"C:\Users\LD\Desktop\摸金工具\maps")
    return Path(str(raw_dir))


def resolve_floor_template_path(app: dict, alignment_map_id: str, floor_suffix: str) -> Optional[Path]:
    base = base_map_id_from_alignment(alignment_map_id)
    directory = floor_template_dir(app, floor_suffix)
    expected_stem = f"{base}_{floor_suffix}"
    for ext in (".jpg", ".png", ".jpeg"):
        path = directory / f"{expected_stem}{ext}"
        if path.exists():
            return path
    # Historical source images for layouts 23-28 retain their collection suffix,
    # for example ``map_23_1st(03).jpg``. They are the same localization source.
    try:
        candidates = sorted(
            path
            for path in directory.iterdir()
            if path.suffix.lower() in {".jpg", ".png", ".jpeg"}
            and path.stem.startswith(f"{expected_stem}(")
            and path.stem.endswith(")")
        )
    except OSError:
        candidates = []
    if candidates:
        return candidates[0]
    return None


def load_floor_template(app: dict, alignment_map_id: str, floor_suffix: str) -> Optional[np.ndarray]:
    path = resolve_floor_template_path(app, alignment_map_id, floor_suffix)
    if path is None:
        return None
    return imread_unicode(path)


def entry_template_dir(app: dict) -> Path:
    raw_dir = app.get("recognition_entry_template_dir")
    if raw_dir:
        return Path(str(raw_dir))
    first_floor_dir = floor_template_dir(app, "1st")
    return first_floor_dir.parent / "入口"


def resolve_entry_template_path(app: dict, alignment_map_id: str) -> Optional[Path]:
    base = base_map_id_from_alignment(alignment_map_id)
    match = re.search(r"map_(\d+)", base)
    if match is None:
        return None
    number = str(int(match.group(1)))
    directory = entry_template_dir(app)
    if not directory.exists():
        return None
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".png", ".jpeg"}:
            continue
        stem = path.stem.strip()
        if stem == number or (stem.startswith(number) and (len(stem) == len(number) or not stem[len(number)].isdigit())):
            return path
    return None


def load_entry_template(app: dict, alignment_map_id: str) -> Optional[np.ndarray]:
    path = resolve_entry_template_path(app, alignment_map_id)
    if path is None:
        return None
    return imread_unicode(path)


def make_floor_contact_sheet(app: dict, alignment_map_id: str, *, player_map: Optional[np.ndarray] = None, active_floor: str = "1st") -> Optional[np.ndarray]:
    first = player_map if active_floor == "1st" and player_map is not None else load_floor_template(app, alignment_map_id, "1st")
    second = player_map if active_floor == "2nd" and player_map is not None else load_floor_template(app, alignment_map_id, "2nd")
    images: list[tuple[str, np.ndarray]] = []
    if first is not None:
        images.append(("1F", first))
    if second is not None:
        images.append(("2F", second))
    if not images:
        return None
    width = max(image.shape[1] for _label, image in images)
    header_h = 34
    total_h = sum(image.shape[0] + header_h for _label, image in images)
    out = np.full((total_h, width, 3), (5, 7, 10), dtype=np.uint8)
    y = 0
    for label, image in images:
        cv2.rectangle(out, (0, y), (width, y + header_h), (10, 14, 20), -1)
        cv2.putText(out, f"{label}  {alignment_map_id}", (12, y + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (249, 250, 251), 2, cv2.LINE_AA)
        x = (width - image.shape[1]) // 2
        out[y + header_h : y + header_h + image.shape[0], x : x + image.shape[1]] = image
        y += image.shape[0] + header_h
    return out


class GameMapIdentifierGUI(tk.Tk):
    def __init__(
        self,
        project_config: ProjectConfig,
        preprocess_config: PreprocessConfig,
        map_db: MapDatabase,
        sample_db: ScreenshotSampleDatabase,
    ) -> None:
        super().__init__()
        self.project_config = project_config
        self.preprocess_config = preprocess_config
        self.map_db = map_db
        self.sample_db = sample_db
        variant_name = str(project_config.app.get("app_variant_name", "")).strip()
        if variant_name:
            self.title(f"游戏地图识别与对齐 - {variant_name}")
        else:
            self.title("游戏地图识别与对齐")
        self.geometry("1180x760")
        self.minsize(1080, 680)

        self.last_capture: Optional[CaptureInfo] = None
        self.last_current_roi: Optional[np.ndarray] = None
        self.last_alignment_capture: Optional[CaptureInfo] = None
        self.last_alignment_roi: Optional[np.ndarray] = None
        self._last_alignment_geometry: Optional[CaptureGeometry] = None
        self._realtime_localization_anchors: dict[str, RealtimeLocalizationAnchor] = {}
        self.last_summary: Optional[MatchSummary] = None
        self.cnn_load_error = ""
        self.cnn_classifier = self._load_cnn_classifier()
        self.last_cnn_scores: dict[str, float] = {}
        self._hotkeys = self._load_hotkeys()
        self._realtime_hotkey_listener = GlobalHotkeyListener()
        self._scale_lock_hotkey_listener = GlobalHotkeyListener()
        self._hotkey_configuring = False
        self._hotkey_capture_action: Optional[str] = None
        self._hotkey_settings_window: Optional[tk.Toplevel] = None
        self._hotkey_action_times: dict[str, float] = {}
        self._hotkey_down = False
        self._player_relocate_key_down = False
        self._second_floor_key_down = False
        self._realtime_overlay_key_down = False
        self._scale_lock_key_down = False
        self._realtime_scale_lock: Optional[tuple[str, float]] = None
        self._second_floor_location_pending = False
        self._second_floor_transition_constraint_active = False
        self._first_floor_side_door_constraint_active = False
        self._last_second_floor_request_time = 0.0
        self._last_mouse_left_down = False
        self._anchor_key_down = False
        self._awaiting_click_started_at = 0.0
        self._last_hotkey_time = 0.0
        self._recognition_running = False
        self._recognition_loop_active = False
        self._recognition_confirm_pending = False
        self._recognition_loop_from_hotkey = False
        self._recognition_frame_index = 0
        self._confirm_key_down = False
        self._awaiting_unknown_anchor = False
        self._pending_alignment_map_id: Optional[str] = None
        self._manual_map_select_active = False
        self._confirmed_alignment_map_id: Optional[str] = None
        self._active_floor_suffix = "1st"
        self._last_unknown_anchor: Optional[tuple[float, float]] = None
        self.last_alignment_result = None
        self.last_structure_result: Optional[StructureRegistrationResult] = None
        self._semantic_cv_pf = None
        self._semantic_cv_pf_key: Optional[str] = None
        self._semantic_cv_pf_updated_at: Optional[float] = None
        self._semantic_cv_pf_last_motion_at: Optional[float] = None
        self._semantic_cv_pf_motion_hint: tuple[float, float] = (0.0, 0.0)
        self._semantic_cv_pf_motion_accum: tuple[float, float] = (0.0, 0.0)
        self._semantic_cv_pf_motion_radius_accum = 0.0
        self._semantic_cv_pf_motion_radius_max = 0.0
        self._semantic_cv_pf_motion_seconds = 0.0
        self._semantic_cv_pf_estimate_floor = "1st"
        self._semantic_cv_player_pfs: dict[str, Any] = {}
        self._semantic_cv_player_pf_key: Optional[str] = None
        self._semantic_cv_player_pf_updated_at: dict[str, float] = {}
        self._last_player_marker_candidates: list[tuple[float, float, float, tuple[int, int, int, int]]] = []
        self._last_player_marker_mask: Optional[np.ndarray] = None
        self._layout_switch_key_down = False
        self._side_door_layout_variants = self._load_side_door_layout_variants()
        self._active_route_layouts: tuple[str, ...] = ()
        self._active_route_layout_index = 0
        self._ambiguous_map_groups: dict[str, tuple[str, ...]] = {
            "map_01_18": ("map_01", "map_18"),
            "map_04_16_20_21": ("map_04", "map_16", "map_20", "map_21"),
        }
        self._ambiguous_map_ids = tuple(
            map_id for group in self._ambiguous_map_groups.values() for map_id in group
        )
        self._active_ambiguous_map_ids = self._ambiguous_map_groups["map_04_16_20_21"]
        self._ambiguous_choice_photos: dict[str, ImageTk.PhotoImage] = {}
        self._ambiguous_choice_buttons: dict[str, ttk.Button] = {}
        self._ambiguous_choice_visible = False
        self._ambiguous_cheatsheet_click_regions: list[tuple[str, tuple[int, int, int, int]]] = []
        self._manual_choice_window: Optional[tk.Toplevel] = None
        self._manual_choice_window_photos: list[ImageTk.PhotoImage] = []
        self._debug_cleanup_running = False
        self._yolo_server_prewarm_started = False
        self._semantic_cv_worker: Optional[subprocess.Popen] = None
        self._semantic_cv_worker_warmup_pending = False

        self.result_var = tk.StringVar(value="尚未识别")
        cnn_text = "CNN启用" if self.cnn_classifier is not None else "CNN关闭"
        self.status_var = tk.StringVar(
            value=f"已加载 {len(map_db.templates)} 张地图模板 / {len(sample_db.samples)} 个截图样本 / "
            f"{sample_db.pending_count()} 个待标注样本 / {cnn_text}"
        )
        first_map = next(iter(project_config.maps.keys()), "")
        self.sample_map_var = tk.StringVar(value=first_map)
        self.cheatsheet_alpha_var = tk.DoubleVar(value=float(project_config.app.get("cheatsheet_alpha", 0.82)))
        self.cheatsheet_base_width = 760
        self.cheatsheet_base_height = 480
        current_width = float(project_config.app.get("cheatsheet_width", self.cheatsheet_base_width))
        self.cheatsheet_size_var = tk.DoubleVar(value=max(0.5, min(1.6, current_width / self.cheatsheet_base_width)))
        self.cheatsheet = CheatSheetWindow(self, project_config)
        realtime_key = self._hotkeys.get("toggle_realtime_overlay", "F7")
        self.realtime_overlay_button_var = tk.StringVar(value=f"开启实时同比覆盖 ({realtime_key})")
        self._last_realtime_overlay_state = OverlayState.NORMAL
        self._realtime_overlay_controller = self._create_realtime_overlay_controller()

        self._build_widgets()
        self._bind_keys()
        self._restart_realtime_global_hotkey()
        self.protocol("WM_DELETE_WINDOW", self._shutdown_application)
        self.after(80, self._poll_global_hotkey)
        self.after(1000, self._prewarm_yolo_player_server)
        self.after(1200, self._prewarm_semantic_cv_worker)
        self.after(160, self._poll_realtime_overlay_status)

    def _load_cnn_classifier(self):
        if not bool(self.project_config.app.get("enable_cnn_match", True)):
            self.cnn_load_error = "配置 enable_cnn_match=false"
            return None
        try:
            from .cnn_classifier import OpenCVDNNClassifier, TorchCNNClassifier

            model_path = self.project_config.root_dir / "models" / "map_cnn.pt"
            onnx_path = self.project_config.root_dir / "models" / "map_cnn.onnx"
            info_path = self.project_config.root_dir / "models" / "map_cnn_info.json"
            if onnx_path.exists() and info_path.exists():
                return OpenCVDNNClassifier(onnx_path, info_path)
            if not model_path.exists() or not info_path.exists():
                self.cnn_load_error = f"缺少 CNN 模型文件：{onnx_path} 或 {info_path}"
                return None
            return TorchCNNClassifier(model_path, info_path)
        except Exception as exc:
            self.cnn_load_error = str(exc)
            LOGGER.warning("CNN classifier disabled: %s", exc)
            return None

    def _build_widgets(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        toolbar = ttk.Frame(root)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="截取当前地图并识别", command=self.request_recognition_start).pack(side="left")
        ttk.Button(toolbar, text="重新定位玩家", command=self.relocate_player_marker).pack(side="left", padx=8)
        ttk.Button(
            toolbar,
            textvariable=self.realtime_overlay_button_var,
            command=self.toggle_realtime_overlay,
        ).pack(side="left", padx=(0, 8))
        ttk.Button(toolbar, text="自定义热键", command=self.open_hotkey_settings).pack(side="left", padx=(0, 8))
        ttk.Button(toolbar, text="清理识别缓存", command=self.clear_recognition_cache).pack(side="left", padx=(0, 8))
        # Debug/development controls intentionally hidden for the runtime workflow:
        # save_debug_images (F9), manual sample map selector, save sample (F10),
        # save pending sample (F11), and manual alignment.
        map_values = [f"{map_id} {cfg.name}" for map_id, cfg in self.project_config.maps.items()]
        self.sample_map_combo = ttk.Combobox(toolbar, textvariable=self.sample_map_var, values=map_values, width=18, state="readonly")
        if map_values:
            self.sample_map_combo.set(map_values[0])
        ttk.Button(toolbar, text="隐藏主窗口", command=self.iconify).pack(side="left", padx=8)
        ttk.Label(toolbar, text="小抄透明度").pack(side="left", padx=(6, 2))
        ttk.Scale(
            toolbar,
            from_=0.35,
            to=1.0,
            variable=self.cheatsheet_alpha_var,
            command=self._on_cheatsheet_alpha_change,
            length=120,
        ).pack(side="left")
        ttk.Label(toolbar, text="小抄大小").pack(side="left", padx=(8, 2))
        ttk.Scale(
            toolbar,
            from_=0.5,
            to=1.6,
            variable=self.cheatsheet_size_var,
            command=self._on_cheatsheet_size_change,
            length=140,
        ).pack(side="left")
        ttk.Button(toolbar, text="保存小抄设置", command=self.save_cheatsheet_settings).pack(side="left", padx=6)
        ttk.Button(toolbar, text="退出 (Esc)", command=self._shutdown_application).pack(side="right")

        ttk.Label(root, textvariable=self.result_var, font=("Microsoft YaHei UI", 18, "bold")).pack(fill="x", pady=(12, 6))

        main = ttk.PanedWindow(root, orient="horizontal")
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main)
        right = ttk.Frame(main)
        main.add(left, weight=2)
        main.add(right, weight=1)

        previews = ttk.Frame(left)
        previews.pack(fill="both", expand=True)
        self.raw_panel = ImagePanel(previews, "当前截图预览", 460, 280)
        self.roi_panel = ImagePanel(previews, "当前特征 ROI 预览", 300, 240)
        self.template_panel = ImagePanel(previews, "匹配/差分预览", 300, 240)
        self.raw_panel.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=4, pady=4)
        self.roi_panel.grid(row=1, column=0, sticky="nsew", padx=4, pady=4)
        self.template_panel.grid(row=1, column=1, sticky="nsew", padx=4, pady=4)
        previews.columnconfigure(0, weight=1)
        previews.columnconfigure(1, weight=1)
        previews.rowconfigure(0, weight=1)
        previews.rowconfigure(1, weight=1)

        ttk.Label(right, text="Top 5 匹配结果").pack(anchor="w")
        columns = ("rank", "map", "final", "cnn", "gap", "samples", "source")
        self.tree = ttk.Treeview(right, columns=columns, show="headings", height=8)
        headers = {
            "rank": "#",
            "map": "地图",
            "final": "综合",
            "cnn": "CNN",
            "gap": "分差",
            "samples": "样本",
            "source": "来源",
        }
        widths = {"rank": 32, "map": 132, "final": 64, "cnn": 64, "gap": 64, "samples": 64, "source": 90}
        for col in columns:
            self.tree.heading(col, text=headers[col])
            self.tree.column(col, width=widths[col], anchor="center")
        self.tree.pack(fill="x", pady=(4, 12))

        self.log_label = ttk.Label(right, text="全部排名日志")
        self.log_label.pack(anchor="w")
        self.log_text = tk.Text(right, height=22, wrap="word")
        self.log_text.pack(fill="both", expand=True)

        status = ttk.Label(root, textvariable=self.status_var, relief="sunken", anchor="w")
        status.pack(fill="x", pady=(8, 0))

    def _bind_keys(self) -> None:
        for key in HOTKEY_KEYS:
            self.bind_all(f"<{key}>", self._handle_tk_hotkey)
        self.bind_all("<Return>", lambda _event: self.confirm_recognized_map())
        self.bind_all("<space>", lambda _event: self.confirm_recognized_map())
        # Old debug/development hotkeys remain disabled; F7 and F9 are now
        # assigned to realtime overlay and realtime scale lock.
        self.bind_all("<Escape>", lambda _event: self._shutdown_application())

    def _load_hotkeys(self) -> dict[str, str]:
        configured = self.project_config.app.get("hotkeys")
        values = dict(HOTKEY_DEFAULTS)
        used: set[str] = set()
        for action, default_key in HOTKEY_DEFAULTS.items():
            candidate = configured.get(action, default_key) if isinstance(configured, dict) else default_key
            key = str(candidate).upper()
            if key not in HOTKEY_KEYS or key in used:
                key = next((item for item in HOTKEY_KEYS if item not in used), default_key)
            values[action] = key
            used.add(key)
        return values

    def _hotkey_virtual_key(self, action: str) -> int:
        key = self._hotkeys.get(action, HOTKEY_DEFAULTS[action])
        return 0x70 + int(key[1:]) - 1

    def _restart_realtime_global_hotkey(self) -> None:
        registrations = (
            (
                self._realtime_hotkey_listener,
                "toggle_realtime_overlay",
                "realtime overlay",
            ),
            (
                self._scale_lock_hotkey_listener,
                "toggle_realtime_scale_lock",
                "realtime scale lock",
            ),
        )
        for listener, action, label in registrations:
            registered = listener.start(self._hotkey_virtual_key(action))
            if not registered:
                LOGGER.warning(
                    "RegisterHotKey failed for %s; falling back to polling (error=%s)",
                    label,
                    listener.last_error,
                )

    def _action_for_hotkey(self, key: str) -> Optional[str]:
        normalized = key.upper()
        for action, assigned_key in self._hotkeys.items():
            if assigned_key == normalized:
                return action
        return None

    def _handle_tk_hotkey(self, event: tk.Event) -> Optional[str]:
        if self._hotkey_configuring:
            return None
        action = self._action_for_hotkey(str(event.keysym))
        if action is None:
            return None
        self._trigger_hotkey_action(action)
        return "break"

    def _trigger_hotkey_action(self, action: str) -> None:
        if self._hotkey_configuring:
            return
        now = time.monotonic()
        if now - self._hotkey_action_times.get(action, 0.0) < 0.15:
            return
        self._hotkey_action_times[action] = now
        if action == "recognize":
            self.request_recognition_start(from_hotkey=True)
        elif action == "confirm":
            self.confirm_recognized_map()
        elif action == "switch_layout":
            self.cycle_side_door_layout()
        elif action == "locate_first_floor":
            self.relocate_player_marker()
        elif action == "locate_second_floor":
            self._request_second_floor_location()
        elif action == "toggle_realtime_overlay":
            self.toggle_realtime_overlay()
        elif action == "toggle_realtime_scale_lock":
            self.toggle_realtime_scale_lock()

    def _build_ambiguous_choice_panel(self, parent: ttk.Frame) -> None:
        self.ambiguous_choice_frame = ttk.LabelFrame(parent, text="易混淆地图人工锁定")
        hint = ttk.Label(
            self.ambiguous_choice_frame,
            text="识别到 04 / 16 / 20 / 21 时显示。请在小抄界面点击入口结构图手动锁定。",
            wraplength=320,
        )
        hint.pack(fill="x", padx=6, pady=(6, 4))
        grid = ttk.Frame(self.ambiguous_choice_frame)
        grid.pack(fill="x", padx=6, pady=(4, 8))
        for idx, map_id in enumerate(self._ambiguous_map_ids):
            block = ttk.Frame(grid)
            block.grid(row=idx // 2, column=idx % 2, sticky="nsew", padx=4, pady=5)
            photo = self._make_ambiguous_entry_photo(map_id, max_width=150, max_height=70)
            image_label = ttk.Label(block, anchor="center", relief="solid")
            if photo is not None:
                self._ambiguous_choice_photos[map_id] = photo
                image_label.configure(image=photo)
            else:
                image_label.configure(text=f"{map_id}\n入口结构图未找到")
            image_label.pack(fill="x")
            button = ttk.Button(block, text=f"锁定 {map_id}", command=lambda value=map_id: self.confirm_manual_map_choice(value))
            button.pack(fill="x", pady=(3, 0))
            self._ambiguous_choice_buttons[map_id] = button
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)
        for row in range(2):
            grid.rowconfigure(row, weight=1)

    def _ambiguous_entry_dir(self) -> Path:
        raw = self.project_config.app.get(
            "ambiguous_map_entry_dir",
            r"C:\Users\LD\Desktop\摸金工具\地图合集\易混淆",
        )
        return Path(str(raw))

    def _ambiguous_entry_image_path(self, map_id: str) -> Optional[Path]:
        folder = self._ambiguous_entry_dir()
        if not folder.exists():
            return None
        target = int(map_id.split("_")[-1])
        suffixes = {".png", ".jpg", ".jpeg", ".bmp"}
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in suffixes:
                continue
            prefix = ""
            for char in path.stem.strip():
                if char.isdigit():
                    prefix += char
                else:
                    break
            if prefix and int(prefix) == target:
                return path
        return None

    def _make_ambiguous_entry_photo(self, map_id: str, *, max_width: int, max_height: int) -> Optional[ImageTk.PhotoImage]:
        path = self._ambiguous_entry_image_path(map_id)
        if path is None:
            return None
        image = imread_unicode(path)
        if image is None:
            return None
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)) if image.ndim == 3 else Image.fromarray(image).convert("RGB")
        pil.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (max_width, max_height), (32, 32, 32))
        x = (max_width - pil.width) // 2
        y = (max_height - pil.height) // 2
        canvas.paste(pil, (x, y))
        return ImageTk.PhotoImage(canvas)

    def _hide_manual_layout_chooser(self) -> None:
        if self._manual_choice_window is not None:
            try:
                self._manual_choice_window.destroy()
            except tk.TclError:
                pass
        self._manual_choice_window = None
        self._manual_choice_window_photos = []

    def _show_manual_layout_chooser(self, template_image: Optional[np.ndarray], template_title: str) -> None:
        self._hide_manual_layout_chooser()
        dialog = tk.Toplevel(self)
        dialog.title("选择正确布局")
        dialog.configure(bg="#111827")
        dialog.attributes("-topmost", True)
        dialog.resizable(False, False)
        dialog.transient(self)
        dialog.protocol("WM_DELETE_WINDOW", dialog.withdraw)
        self._manual_choice_window = dialog

        body = tk.Frame(dialog, bg="#111827", padx=10, pady=10)
        body.pack(fill="both", expand=True)
        tk.Label(
            body,
            text=f"请选择正确布局：{' / '.join(self._active_ambiguous_map_ids)}",
            bg="#111827",
            fg="#f9fafb",
            font=("Microsoft YaHei UI", 12, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 8))

        if template_image is not None:
            if template_image.ndim == 2:
                template_image = cv2.cvtColor(template_image, cv2.COLOR_GRAY2BGR)
            template_pil = Image.fromarray(cv2.cvtColor(template_image, cv2.COLOR_BGR2RGB))
            template_pil.thumbnail((520, 190), Image.Resampling.LANCZOS)
            template_photo = ImageTk.PhotoImage(template_pil)
            self._manual_choice_window_photos.append(template_photo)
            tk.Label(
                body,
                image=template_photo,
                text=template_title,
                compound="top",
                bg="#0a0e14",
                fg="#f9fafb",
                font=("Microsoft YaHei UI", 9),
                padx=6,
                pady=6,
            ).pack(fill="x", pady=(0, 10))

        grid = tk.Frame(body, bg="#111827")
        grid.pack(fill="both", expand=True)
        is_two_choice_group = len(self._active_ambiguous_map_ids) == 2
        image_w = 300 if is_two_choice_group else 230
        image_h = 210 if is_two_choice_group else 145
        for idx, map_id in enumerate(self._active_ambiguous_map_ids):
            photo = self._make_ambiguous_entry_photo(map_id, max_width=image_w, max_height=image_h)
            if photo is not None:
                self._manual_choice_window_photos.append(photo)
            button = tk.Button(
                grid,
                text=map_id if photo is None else map_id,
                image=photo,
                compound="top",
                command=lambda value=map_id: self.confirm_manual_map_choice(value),
                bg="#1f2937",
                fg="#f9fafb",
                activebackground="#374151",
                activeforeground="#ffffff",
                relief="raised",
                bd=2,
                font=("Microsoft YaHei UI", 11, "bold"),
                padx=4,
                pady=4,
            )
            button.grid(row=idx // 2, column=idx % 2, padx=5, pady=5, sticky="nsew")
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)
        for row in range((len(self._active_ambiguous_map_ids) + 1) // 2):
            grid.rowconfigure(row, weight=1)
        dialog.update_idletasks()
        dialog.lift()
        dialog.focus_force()

    def _set_ambiguous_choice_visible(self, visible: bool, summary: Optional[MatchSummary] = None) -> None:
        self._manual_map_select_active = visible
        self._ambiguous_choice_visible = False
        if not visible:
            self._hide_manual_layout_chooser()

    def _update_ambiguous_choice_button_scores(self, summary: Optional[MatchSummary]) -> None:
        scores = self.last_cnn_scores if self.last_cnn_scores else {}
        for map_id, button in self._ambiguous_choice_buttons.items():
            score = float(scores.get(map_id, 0.0))
            button.configure(text=f"锁定 {map_id}    CNN {score:.3f}")

    def _is_ambiguous_family_present(self, summary: Optional[MatchSummary]) -> bool:
        if summary is None or summary.best is None:
            return False
        return summary.best.map_id in self._ambiguous_map_ids

    def _ambiguous_map_ids_for_summary(self, summary: Optional[MatchSummary]) -> tuple[str, ...]:
        if summary is None or summary.best is None:
            return ()
        map_id = summary.best.map_id
        for group in self._ambiguous_map_groups.values():
            if map_id in group:
                return group
        return ()

    def _ambiguous_manual_prompt(self) -> str:
        map_names = " / ".join(self._active_ambiguous_map_ids)
        return f"当前结果属于易混淆组：{map_names}\n可直接点击下方入口结构图手动锁定。"

    @staticmethod
    def _draw_ambiguous_section_title(image: np.ndarray, title: str) -> np.ndarray:
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        try:
            font = ImageFont.truetype("msyhbd.ttc", 19)
        except OSError:
            font = ImageFont.load_default()
        draw.text((12, 6), title, fill=(249, 250, 251), font=font)
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

    def _make_ambiguous_entry_contact_sheet(self) -> tuple[Optional[np.ndarray], list[tuple[str, tuple[int, int, int, int]]]]:
        tiles: list[np.ndarray] = []
        tile_regions: list[tuple[str, tuple[int, int, int, int]]] = []
        is_two_choice_group = len(self._active_ambiguous_map_ids) == 2
        tile_w = 360
        tile_h = 270 if is_two_choice_group else 210
        label_h = 30
        for map_id in self._active_ambiguous_map_ids:
            path = self._ambiguous_entry_image_path(map_id)
            image = imread_unicode(path) if path is not None else None
            tile = np.full((tile_h + label_h, tile_w, 3), (5, 7, 10), dtype=np.uint8)
            cv2.rectangle(tile, (0, 0), (tile_w, label_h), (10, 14, 20), -1)
            cv2.putText(tile, map_id, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (249, 250, 251), 1, cv2.LINE_AA)
            if image is not None:
                if image.ndim == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                h, w = image.shape[:2]
                scale = min(tile_w / max(w, 1), tile_h / max(h, 1))
                resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
                x = (tile_w - resized.shape[1]) // 2
                y = label_h + (tile_h - resized.shape[0]) // 2
                tile[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
                tile_regions.append((map_id, (0, 0, tile_w, tile_h + label_h)))
            else:
                cv2.putText(tile, "entry image missing", (10, label_h + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
                tile_regions.append((map_id, (0, label_h, tile_w, label_h + tile_h)))
            tiles.append(tile)
        if not tiles:
            return None, []
        rows = []
        regions: list[tuple[str, tuple[int, int, int, int]]] = []
        for idx in range(0, len(tiles), 2):
            row_tiles = tiles[idx : idx + 2]
            if len(row_tiles) == 1:
                row_tiles.append(np.full_like(row_tiles[0], (5, 7, 10)))
            row = idx // 2
            for col in range(min(2, len(tiles) - idx)):
                map_id, (x1, y1, x2, y2) = tile_regions[idx + col]
                regions.append((map_id, (x1 + col * tile_w, y1 + row * (tile_h + label_h), x2 + col * tile_w, y2 + row * (tile_h + label_h))))
            rows.append(np.hstack(row_tiles))
        return np.vstack(rows), regions

    def _make_ambiguous_confirmation_sheet(self, template_image: Optional[np.ndarray], template_title: str) -> tuple[Optional[np.ndarray], list[tuple[str, tuple[int, int, int, int]]]]:
        entry_sheet, entry_regions = self._make_ambiguous_entry_contact_sheet()
        if template_image is None:
            return entry_sheet, entry_regions
        if template_image.ndim == 2:
            template_image = cv2.cvtColor(template_image, cv2.COLOR_GRAY2BGR)
        if entry_sheet is None:
            return template_image.copy(), []
        width = max(template_image.shape[1], entry_sheet.shape[1])
        title_h = 34

        def fit_section(image: np.ndarray, title: str, target_h: int) -> tuple[np.ndarray, tuple[int, int, float]]:
            section = np.full((target_h + title_h, width, 3), (5, 7, 10), dtype=np.uint8)
            cv2.rectangle(section, (0, 0), (width, title_h), (10, 14, 20), -1)
            section = self._draw_ambiguous_section_title(section, title)
            h, w = image.shape[:2]
            scale = min(width / max(w, 1), target_h / max(h, 1))
            resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            x = (width - resized.shape[1]) // 2
            y = title_h + (target_h - resized.shape[0]) // 2
            section[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
            return section, (x, y, scale)

        is_two_choice_group = len(self._active_ambiguous_map_ids) == 2
        template_h = 300 if is_two_choice_group else 250
        entry_h = 330 if is_two_choice_group else 480
        template_section, _template_meta = fit_section(template_image, template_title, template_h)
        entry_title = "或者手动点击选择地图"
        entry_section, (entry_x, entry_y, entry_scale) = fit_section(entry_sheet, entry_title, entry_h)
        y_offset = template_section.shape[0]
        regions: list[tuple[str, tuple[int, int, int, int]]] = []
        for map_id, (x1, y1, x2, y2) in entry_regions:
            regions.append(
                (
                    map_id,
                    (
                        int(round(entry_x + x1 * entry_scale)),
                        int(round(y_offset + entry_y + y1 * entry_scale)),
                        int(round(entry_x + x2 * entry_scale)),
                        int(round(y_offset + entry_y + y2 * entry_scale)),
                    ),
                )
            )
        return np.vstack([template_section, entry_section]), regions

    def _register_ambiguous_cheatsheet_regions(self, regions: list[tuple[str, tuple[int, int, int, int]]]) -> None:
        self._ambiguous_cheatsheet_click_regions = regions

        def handle(point: tuple[float, float]) -> bool:
            x, y = point
            if not self._manual_map_select_active:
                return False
            for map_id, (x1, y1, x2, y2) in self._ambiguous_cheatsheet_click_regions:
                if x1 <= x <= x2 and y1 <= y <= y2:
                    self.confirm_manual_map_choice(map_id)
                    return True
            return False

        self.cheatsheet.set_click_handler(handle)

    def _on_cheatsheet_alpha_change(self, _value: str) -> None:
        self.cheatsheet.set_alpha(self.cheatsheet_alpha_var.get())

    def _current_cheatsheet_size(self) -> tuple[int, int]:
        scale = max(0.5, min(1.6, float(self.cheatsheet_size_var.get())))
        return int(round(self.cheatsheet_base_width * scale)), int(round(self.cheatsheet_base_height * scale))

    def _on_cheatsheet_size_change(self, _value: str) -> None:
        width, height = self._current_cheatsheet_size()
        self.cheatsheet.set_size(width, height)

    def save_cheatsheet_settings(self) -> None:
        self._on_cheatsheet_size_change("")
        self.project_config.app["cheatsheet_alpha"] = float(self.cheatsheet_alpha_var.get())
        self.project_config.app["cheatsheet_x"] = int(self.cheatsheet.x)
        self.project_config.app["cheatsheet_y"] = int(self.cheatsheet.y)
        path = self.project_config.app_config_path
        try:
            save_app_config(path, self.project_config.app)
        except OSError as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        width = int(self.project_config.app.get("cheatsheet_width", 0))
        height = int(self.project_config.app.get("cheatsheet_height", 0))
        self.status_var.set(
            f"小抄设置已保存：{width} x {height}，位置 {self.cheatsheet.x},{self.cheatsheet.y}，透明度 {self.cheatsheet_alpha_var.get():.2f}"
        )

    def open_hotkey_settings(self) -> None:
        if self._hotkey_settings_window is not None and self._hotkey_settings_window.winfo_exists():
            self._hotkey_settings_window.focus_force()
            return
        dialog = tk.Toplevel(self)
        dialog.title("自定义热键")
        dialog.transient(self)
        dialog.resizable(False, False)
        dialog.grab_set()
        self._hotkey_settings_window = dialog
        working = dict(self._hotkeys)
        capture_status = tk.StringVar(value="")
        key_buttons: dict[str, ttk.Button] = {}

        body = ttk.Frame(dialog, padding=14)
        body.pack(fill="both", expand=True)
        for row, action in enumerate(HOTKEY_DEFAULTS):
            ttk.Label(body, text=HOTKEY_LABELS[action], width=20, anchor="w").grid(row=row, column=0, sticky="w", padx=(0, 12), pady=4)
            button = ttk.Button(body, width=9, command=lambda value=action: begin_capture(value))
            button.grid(row=row, column=1, sticky="ew", pady=4)
            key_buttons[action] = button

        status_label = ttk.Label(body, textvariable=capture_status, anchor="w")
        status_label.grid(row=len(HOTKEY_DEFAULTS), column=0, columnspan=2, sticky="ew", pady=(8, 6))
        controls = ttk.Frame(body)
        controls.grid(row=len(HOTKEY_DEFAULTS) + 1, column=0, columnspan=2, sticky="e")

        def refresh() -> None:
            for action, button in key_buttons.items():
                button.configure(text=working[action])

        def begin_capture(action: str) -> None:
            self._hotkey_configuring = True
            self._hotkey_capture_action = action
            capture_status.set(f"为“{HOTKEY_LABELS[action]}”按下 F1-F12")
            dialog.focus_force()

        def cancel_capture() -> None:
            self._hotkey_configuring = False
            self._hotkey_capture_action = None
            capture_status.set("")

        def handle_key(event: tk.Event) -> str:
            action = self._hotkey_capture_action
            if action is None:
                return "break"
            key = str(event.keysym).upper()
            if key == "ESCAPE":
                cancel_capture()
                return "break"
            if key not in HOTKEY_KEYS:
                return "break"
            owner = next((name for name, assigned_key in working.items() if assigned_key == key and name != action), None)
            if owner is not None:
                capture_status.set(f"{key} 已分配给“{HOTKEY_LABELS[owner]}”")
                return "break"
            working[action] = key
            refresh()
            cancel_capture()
            return "break"

        def save() -> None:
            self._hotkeys = dict(working)
            self.project_config.app["hotkeys"] = dict(working)
            try:
                save_app_config(self.project_config.app_config_path, self.project_config.app)
            except OSError as exc:
                messagebox.showerror("保存失败", str(exc), parent=dialog)
                return
            self._restart_realtime_global_hotkey()
            self.status_var.set("自定义热键已保存并立即生效。")
            close()

        def reset() -> None:
            working.clear()
            working.update(HOTKEY_DEFAULTS)
            refresh()
            cancel_capture()

        def close() -> None:
            cancel_capture()
            self._hotkey_settings_window = None
            dialog.grab_release()
            dialog.destroy()

        ttk.Button(controls, text="恢复默认", command=reset).pack(side="left", padx=(0, 8))
        ttk.Button(controls, text="取消", command=close).pack(side="left", padx=(0, 8))
        ttk.Button(controls, text="保存", command=save).pack(side="left")
        dialog.bind("<KeyPress>", handle_key)
        dialog.protocol("WM_DELETE_WINDOW", close)
        refresh()
        dialog.focus_force()

    def _poll_global_hotkey(self) -> None:
        try:
            pressed = self._is_global_key_down(self._hotkey_virtual_key("recognize"))
            now = time.monotonic()
            if pressed and not self._hotkey_down and now - self._last_hotkey_time > 0.45:
                self._last_hotkey_time = now
                self._trigger_hotkey_action("recognize")
            self._hotkey_down = pressed
            self._poll_layout_switch_key()
            self._poll_player_relocate_key()
            self._poll_second_floor_key()
            self._poll_realtime_overlay_key()
            self._poll_scale_lock_key()
            self._poll_confirm_keys()
            self._poll_pf_motion_keys()
        finally:
            self.after(80, self._poll_global_hotkey)

    def _is_global_key_down(self, virtual_key: int) -> bool:
        if not sys.platform.startswith("win"):
            return False
        try:
            return bool(ctypes.windll.user32.GetAsyncKeyState(virtual_key) & 0x8000)  # type: ignore[attr-defined]
        except Exception:
            return False

    def _poll_confirm_keys(self) -> None:
        confirm_key = self._hotkey_virtual_key("confirm")
        if not self._recognition_confirm_pending:
            self._confirm_key_down = self._is_global_key_down(confirm_key) or self._is_global_key_down(0x0D) or self._is_global_key_down(0x20)
            return
        confirm_down = self._is_global_key_down(confirm_key) or self._is_global_key_down(0x0D) or self._is_global_key_down(0x20)
        if confirm_down and not self._confirm_key_down:
            self._trigger_hotkey_action("confirm")
        self._confirm_key_down = confirm_down

    def _poll_player_relocate_key(self) -> None:
        pressed = self._is_global_key_down(self._hotkey_virtual_key("locate_first_floor"))
        if pressed and not self._player_relocate_key_down:
            self._trigger_hotkey_action("locate_first_floor")
        self._player_relocate_key_down = pressed

    def _poll_layout_switch_key(self) -> None:
        pressed = self._is_global_key_down(self._hotkey_virtual_key("switch_layout"))
        if pressed and not self._layout_switch_key_down:
            self._trigger_hotkey_action("switch_layout")
        self._layout_switch_key_down = pressed

    def _poll_second_floor_key(self) -> None:
        pressed = self._is_global_key_down(self._hotkey_virtual_key("locate_second_floor"))
        if pressed and not self._second_floor_key_down:
            self._trigger_hotkey_action("locate_second_floor")
        self._second_floor_key_down = pressed

    def _poll_realtime_overlay_key(self) -> None:
        listener = self._realtime_hotkey_listener
        if listener.registered:
            triggered = listener.pop_triggered()
            if not self._hotkey_configuring:
                for _ in range(triggered):
                    self._trigger_hotkey_action("toggle_realtime_overlay")
            self._realtime_overlay_key_down = False
            return
        pressed = self._is_global_key_down(self._hotkey_virtual_key("toggle_realtime_overlay"))
        if pressed and not self._realtime_overlay_key_down:
            self._trigger_hotkey_action("toggle_realtime_overlay")
        self._realtime_overlay_key_down = pressed

    def _poll_scale_lock_key(self) -> None:
        listener = self._scale_lock_hotkey_listener
        if listener.registered:
            triggered = listener.pop_triggered()
            if not self._hotkey_configuring:
                for _ in range(triggered):
                    self._trigger_hotkey_action("toggle_realtime_scale_lock")
            self._scale_lock_key_down = False
            return
        pressed = self._is_global_key_down(
            self._hotkey_virtual_key("toggle_realtime_scale_lock")
        )
        if pressed and not self._scale_lock_key_down:
            self._trigger_hotkey_action("toggle_realtime_scale_lock")
        self._scale_lock_key_down = pressed

    def _poll_pf_motion_keys(self) -> None:
        if not bool(self.project_config.app.get("semantic_cv_enable_particle_filter", True)):
            self._semantic_cv_player_pfs.clear()
            self._semantic_cv_player_pf_updated_at.clear()
            self._semantic_cv_player_pf_key = None
            self._semantic_cv_pf_motion_hint = (0.0, 0.0)
            self._semantic_cv_pf_last_motion_at = None
            return
        if not bool(self.project_config.app.get("semantic_cv_pf_keyboard_motion_enabled", True)):
            self._semantic_cv_pf_motion_hint = (0.0, 0.0)
            self._semantic_cv_pf_last_motion_at = None
            return
        dx = 0.0
        dy = 0.0
        if self._is_global_key_down(0x41):  # A
            dx -= 1.0
        if self._is_global_key_down(0x44):  # D
            dx += 1.0
        if self._is_global_key_down(0x57):  # W
            dy -= 1.0
        if self._is_global_key_down(0x53):  # S
            dy += 1.0
        if dx != 0.0 and dy != 0.0:
            inv = 2 ** -0.5
            dx *= inv
            dy *= inv
        now = time.monotonic()
        self._semantic_cv_pf_motion_hint = (dx, dy)
        if dx == 0.0 and dy == 0.0:
            self._semantic_cv_pf_last_motion_at = None
            return
        active_filters = {
            player_id: particle_filter
            for player_id, particle_filter in self._semantic_cv_player_pfs.items()
            if getattr(particle_filter, "initialized", False)
        }
        if not active_filters:
            self._semantic_cv_pf_last_motion_at = now
            return
        last = self._semantic_cv_pf_last_motion_at or now
        dt = max(0.0, min(0.25, now - last))
        self._semantic_cv_pf_last_motion_at = now
        if dt <= 0:
            return
        speed_modes = self.project_config.app.get("semantic_cv_pf_keyboard_speed_modes")
        pixels_per_second = float(self.project_config.app.get("semantic_cv_pf_keyboard_speed", 90.0))
        noise = float(self.project_config.app.get("semantic_cv_pf_keyboard_noise", 2.0))
        try:
            if isinstance(speed_modes, list) and speed_modes:
                radii: list[tuple[float, float]] = []
                for player_id, particle_filter in active_filters.items():
                    radii.append(
                        particle_filter.apply_motion_diffusion(
                            speed_modes,
                            dt,
                            direction_bias=(dx, dy) if player_id == "1" else None,
                            direction_bias_strength=(
                                float(self.project_config.app.get("semantic_cv_pf_keyboard_direction_bias_strength", 0.0))
                                if player_id == "1"
                                else 0.0
                            ),
                            noise=noise,
                        )
                    )
                    self._diffuse_player_filter_transitions(particle_filter, self._semantic_cv_player_pf_key)
                mean_radius = float(np.mean([item[0] for item in radii])) if radii else 0.0
                max_radius = float(max((item[1] for item in radii), default=0.0))
                move_dx = 0.0
                move_dy = 0.0
            else:
                move_dx = dx * pixels_per_second * dt
                move_dy = dy * pixels_per_second * dt
                for player_id, particle_filter in active_filters.items():
                    particle_filter.apply_motion_hint(
                        move_dx if player_id == "1" else 0.0,
                        move_dy if player_id == "1" else 0.0,
                        noise=noise,
                    )
                    self._diffuse_player_filter_transitions(particle_filter, self._semantic_cv_player_pf_key)
                mean_radius = float((move_dx * move_dx + move_dy * move_dy) ** 0.5)
                max_radius = mean_radius
        except AttributeError:
            return
        accum_x, accum_y = self._semantic_cv_pf_motion_accum
        self._semantic_cv_pf_motion_accum = (accum_x + move_dx, accum_y + move_dy)
        self._semantic_cv_pf_motion_radius_accum += float(mean_radius)
        self._semantic_cv_pf_motion_radius_max = max(self._semantic_cv_pf_motion_radius_max, float(max_radius))
        self._semantic_cv_pf_motion_seconds += dt

    def _global_cursor_position(self) -> Optional[tuple[int, int]]:
        if not sys.platform.startswith("win"):
            return None
        try:
            point = wintypes.POINT()
            if not ctypes.windll.user32.GetCursorPos(ctypes.byref(point)):  # type: ignore[attr-defined]
                return None
            return int(point.x), int(point.y)
        except Exception:
            return None

    def _poll_side_door_anchor_key(self) -> None:
        if not self._awaiting_unknown_anchor:
            self._anchor_key_down = self._is_global_key_down(0x70)
            return
        key_down = self._is_global_key_down(0x70)
        if not key_down or self._anchor_key_down:
            self._anchor_key_down = key_down
            return
        self._anchor_key_down = key_down
        self.confirm_side_door_cursor()

    def _use_structure_registration_location(self) -> bool:
        return str(self.project_config.app.get("player_location_method", "")).strip().lower() == "structure_registration"

    def _use_roi_affine_location(self) -> bool:
        return str(self.project_config.app.get("player_location_method", "")).strip().lower() == "roi_affine"

    def _use_semantic_cv_location(self) -> bool:
        return str(self.project_config.app.get("player_location_method", "")).strip().lower() in {
            "semantic_cv",
            "masked_template",
            "cv_localizer",
        }

    def confirm_side_door_cursor(self) -> None:
        if not self._awaiting_unknown_anchor:
            return
        if self._use_semantic_cv_location():
            try:
                self._capture_and_run_semantic_cv_location("1st")
            except Exception as exc:
                self.status_var.set(f"CV定位失败：{exc}")
                self.result_var.set("CV定位失败")
                messagebox.showerror("CV定位失败", str(exc))
            finally:
                self._awaiting_unknown_anchor = False
            return
        if self._use_roi_affine_location():
            try:
                self._capture_and_run_roi_affine_location()
            except Exception as exc:
                self.status_var.set(f"全局仿射定位失败：{exc}")
                self.result_var.set("全局仿射定位失败")
                messagebox.showerror("全局仿射定位失败", str(exc))
            finally:
                self._awaiting_unknown_anchor = False
            return
        if self._use_structure_registration_location():
            try:
                self._capture_and_run_structure_registration()
            except Exception as exc:
                self.status_var.set(f"结构配准定位失败：{exc}")
                self.result_var.set("结构配准定位失败")
                messagebox.showerror("结构配准定位失败", str(exc))
            finally:
                self._awaiting_unknown_anchor = False
            return
        point = self._global_cursor_position()
        if point is None:
            self.status_var.set("无法读取鼠标位置，请重新移动光标并按 F2。")
            self.cheatsheet.show_message("无法读取鼠标位置\n请重新移动光标到侧门锚点并按 F2", title="侧门锚点失败")
            return
        self.status_var.set(f"收到侧门锚点：屏幕坐标 {point}")
        unknown_anchor = self._capture_alignment_roi_and_point(point)
        if unknown_anchor is None:
            self.status_var.set("光标不在本次地图截图区域内，请把光标移到侧门锚点上方并按 F2。")
            app = self.project_config.app
            capture_key = str(app.get("alignment_screen_capture_roi_key", "alignment_screen_capture_roi"))
            self.cheatsheet.show_message(
                f"光标未落入对齐截图区域\n光标坐标：{point}\n{capture_key}={app.get(capture_key)}\n请确认游戏地图在该截图区域内",
                title="侧门锚点未命中",
            )
            return
        try:
            self._last_unknown_anchor = unknown_anchor
            self._run_background_alignment(unknown_anchor)
        except Exception as exc:
            self.status_var.set(f"后台对齐失败：{exc}")
            self.result_var.set("后台对齐失败")
            messagebox.showerror("后台对齐失败", str(exc))
        finally:
            self._awaiting_unknown_anchor = False

    def _capture_alignment_roi_and_point(self, screen_point: tuple[int, int]) -> Optional[tuple[float, float]]:
        app = self.project_config.app
        capture_key = str(app.get("alignment_screen_capture_roi_key", "alignment_screen_capture_roi"))
        map_roi_key = str(app.get("alignment_map_roi_key", "alignment_map_roi"))
        try:
            capture, alignment_roi, scaled_map_roi = capture_location_roi(
                app,
                capture_key=capture_key,
                map_roi_key=map_roi_key,
                message="对齐比例尺截图成功",
            )
        except (CaptureError, ValueError, RuntimeError) as exc:
            self.status_var.set(f"对齐截图失败：{exc}")
            self.cheatsheet.show_message(
                f"对齐截图失败\n{capture_key}={app.get(capture_key)}\n{map_roi_key}={app.get(map_roi_key)}\n{exc}",
                title="对齐截图失败",
            )
            return None
        capture_x, capture_y, capture_w, capture_h = capture.roi
        screen_x, screen_y = screen_point
        local_x = screen_x - capture_x
        local_y = screen_y - capture_y
        if local_x < 0 or local_y < 0 or local_x >= capture_w or local_y >= capture_h:
            return None
        map_x, map_y, map_w, map_h = scaled_map_roi
        if local_x < map_x or local_y < map_y or local_x >= map_x + map_w or local_y >= map_y + map_h:
            return None
        roi_x = local_x - map_x
        roi_y = local_y - map_y
        image_h, image_w = alignment_roi.shape[:2]
        if image_w <= 0 or image_h <= 0:
            return None
        self.last_alignment_capture = capture
        self.last_alignment_roi = alignment_roi
        self.raw_panel.set_image(capture.image)
        self.roi_panel.set_image(alignment_roi)
        return (
            max(0.0, min(float(image_w - 1), float(roi_x))),
            max(0.0, min(float(image_h - 1), float(roi_y))),
        )

    def _set_log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.insert("1.0", text)
        self.log_text.configure(state="disabled")

    def _selected_sample_map_id(self) -> str:
        raw = self.sample_map_var.get().strip()
        return raw.split()[0] if raw else ""

    def _load_side_door_layout_variants(self) -> dict[str, tuple[str, ...]]:
        configured = self.project_config.app.get(
            "side_door_layout_variants_path",
            "config/side_door_layout_variants.json",
        )
        path = resolve_config_path(self.project_config.root_dir, str(configured))
        try:
            with path.open("r", encoding="utf-8-sig") as f:
                data = json.load(f)
        except Exception:
            LOGGER.debug("failed to load side-door layout variants: %s", path, exc_info=True)
            return {}
        groups = data.get("groups") if isinstance(data, dict) else None
        if not isinstance(groups, list):
            return {}
        variants: dict[str, tuple[str, ...]] = {}
        for item in groups:
            if not isinstance(item, dict):
                continue
            layouts = item.get("layouts")
            if not isinstance(layouts, list):
                continue
            normalized = tuple(dict.fromkeys(str(layout).strip() for layout in layouts if str(layout).strip()))
            if len(normalized) < 2:
                continue
            for layout in normalized:
                variants[layout] = normalized
        return variants

    def _set_active_route_layouts(self, map_id: str) -> None:
        base = base_map_id_from_alignment(map_id)
        layouts = self._side_door_layout_variants.get(base, (base,))
        self._active_route_layouts = layouts
        self._active_route_layout_index = layouts.index(base) if base in layouts else 0

    def _active_route_layout_id(self) -> Optional[str]:
        if self._active_route_layouts:
            return self._active_route_layouts[self._active_route_layout_index]
        map_id = self._confirmed_alignment_map_id or self._pending_alignment_map_id
        return base_map_id_from_alignment(map_id) if map_id else None

    def _location_layout_map_id(self) -> Optional[str]:
        return self._active_route_layout_id()

    def _has_multiple_route_layouts(self) -> bool:
        return len(self._active_route_layouts) > 1

    def _route_layout_switch_hint(self) -> str:
        return "当前侧门结构对应多种布局，可以按F1切换布局"

    def _show_active_route_layout(self) -> bool:
        layout_id = self._active_route_layout_id()
        if layout_id is None:
            return False
        floor_map_id = self._floor_map_id(layout_id, self._active_floor_suffix)
        route_path = self._resolve_route_template_path(floor_map_id)
        if route_path is None:
            self.cheatsheet.show_message(
                f"缺少路线图：{floor_map_id}",
                title="路线图",
            )
            return False
        image = imread_unicode(route_path)
        footer = self._route_layout_switch_hint() if self._has_multiple_route_layouts() else ""
        self.cheatsheet.show_image(image, title=f"路线图：{floor_map_id}", footer=footer, compact_footer=True)
        return True

    def cycle_side_door_layout(self) -> None:
        if not self._has_multiple_route_layouts():
            return
        self._active_route_layout_index = (self._active_route_layout_index + 1) % len(self._active_route_layouts)
        layout_id = self._active_route_layout_id()
        if self._realtime_overlay_controller.active:
            self._refresh_realtime_overlay_context()
            if layout_id is not None:
                self.status_var.set(f"已切换实时路线布局：{layout_id}_{self._active_floor_suffix}")
            return
        if self._show_active_route_layout() and layout_id is not None:
            self.status_var.set(f"已切换路线布局：{layout_id}_{self._active_floor_suffix}")

    def _summary_from_cnn(self, current_roi: np.ndarray, cnn_scores: dict[str, float]) -> MatchSummary:
        current_pre = cv2.cvtColor(current_roi, cv2.COLOR_BGR2GRAY)
        ranked = sorted(cnn_scores.items(), key=lambda item: item[1], reverse=True)
        results: list[MatchResult] = []
        for rank, (map_id, score) in enumerate(ranked, 1):
            cfg = self.project_config.maps.get(map_id)
            if cfg is None:
                continue
            results.append(
                MatchResult(
                    map_id=map_id,
                    map_name=cfg.name,
                    color_score=0.0,
                    ssim_score=0.0,
                    deep_score=0.0,
                    candidate_score=score,
                    template_score=0.0,
                    feature_score=0.0,
                    structure_score=0.0,
                    partial_structure_score=0.0,
                    entrance_patch_score=0.0,
                    entrance_shape_score=0.0,
                    entrance_direction_score=0.0,
                    entrance_corridor_pair_score=0.0,
                    anchored_subset_score=0.0,
                    corridor_component_score=0.0,
                    entry_corridor_score=0.0,
                    door_anchor_score=0.0,
                    final_score=score,
                    cnn_score=score,
                    cnn_rank=rank,
                    source="cnn",
                    sample_count=len([sample for sample in self.sample_db.samples if sample.map_id == map_id]),
                )
            )
        display_n = int(self.project_config.app.get("display_top_n", 5))
        top = results[:display_n]
        best = top[0] if top else None
        reliable = False
        status = "cnn no result"
        if best is not None:
            second = top[1].cnn_score if len(top) > 1 else 0.0
            second_map_id = top[1].map_id if len(top) > 1 else ""
            margin = best.cnn_score - second
            threshold = float(self.project_config.app.get("cnn_only_threshold", 0.50))
            required_margin = float(self.project_config.app.get("cnn_only_margin", 0.15))
            force_confirm_pair = {best.map_id, second_map_id} == {"map_01", "map_18"}
            if force_confirm_pair:
                status = (
                    f"cnn-only ambiguous: {best.map_id} vs {second_map_id}, "
                    f"cnn={best.cnn_score:.3f}, second={second:.3f}, margin={margin:.3f}"
                )
            elif best.cnn_score >= threshold and margin >= required_margin:
                reliable = True
                status = f"cnn-only matched: {best.map_id} / {best.map_name}, cnn={best.cnn_score:.3f}, margin={margin:.3f}"
            else:
                status = f"cnn-only uncertain: cnn={best.cnn_score:.3f}, margin={margin:.3f}"
            best.is_reliable = reliable
            best.reason = status
        return MatchSummary(
            results=results,
            top3=top,
            top_candidates=[],
            best=best,
            is_reliable=reliable,
            status=status,
            current_preprocessed=current_pre,
            best_template_preprocessed=None,
        )

    def save_current_roi_as_sample(self) -> None:
        if self.last_current_roi is None:
            messagebox.showinfo("没有截图", "请先按 F8 截取当前游戏地图 ROI。")
            return
        map_id = self._selected_sample_map_id()
        if map_id not in self.project_config.maps:
            messagebox.showerror("地图无效", f"请选择有效地图：{map_id}")
            return
        try:
            sample = self.sample_db.save_sample(map_id, self.last_current_roi, app_config=self.project_config.app)
        except Exception as exc:
            messagebox.showerror("保存样本失败", str(exc))
            return
        self.status_var.set(f"已保存截图样本：{sample.sample_id} -> {sample.map_id}，版本 {sample.roi_version}，样本总数 {len(self.sample_db.samples)}")
        messagebox.showinfo("保存成功", f"已把当前 ROI 保存为样本：\n{sample.sample_id}\n绑定地图：{sample.map_id} / {sample.map_name}\nROI版本：{sample.roi_version}")

    def save_current_roi_as_pending(self) -> None:
        if self.last_current_roi is None:
            messagebox.showinfo("没有截图", "请先按 F8 截取当前游戏地图 ROI。")
            return
        try:
            item = self.sample_db.save_pending_sample(self.last_current_roi, app_config=self.project_config.app)
        except Exception as exc:
            messagebox.showerror("保存待标注失败", str(exc))
            return
        self.status_var.set(f"已保存待标注样本：{item['sample_id']}，版本 {item.get('roi_version', '')}，待标注总数 {self.sample_db.pending_count()}")
        messagebox.showinfo("保存成功", f"已保存为待标注样本：\n{item['sample_id']}\nROI版本：{item.get('roi_version', '')}\n之后可以再绑定到新地图。")

    def _update_cheatsheet(self, summary: MatchSummary) -> None:
        if summary.best is None:
            return
        min_score = float(self.project_config.app.get("cheatsheet_min_confidence", 0.35))
        score = summary.best.cnn_score if summary.best.cnn_score > 0 else summary.best.final_score
        if score >= min_score:
            alignment_map_id = self._alignment_map_id(summary.best.map_id)
            image = load_entry_template(self.project_config.app, alignment_map_id)
            if image is None:
                image = load_floor_template(self.project_config.app, alignment_map_id, "1st")
            if image is not None:
                self.cheatsheet.show_image(image, title=f"{alignment_map_id} / 入口结构    CNN {score:.3f}")
            else:
                self.cheatsheet.show_map(summary.best.map_id, score)
        else:
            self.cheatsheet.show_message(
                f"识别置信度偏低：{summary.best.map_id} / {summary.best.map_name}  {score:.3f}",
                title="暂不显示完整地图",
            )

    def _best_confidence(self, summary: MatchSummary) -> float:
        if summary.best is None:
            return 0.0
        return float(summary.best.cnn_score if summary.best.cnn_score > 0 else summary.best.final_score)

    def _recognition_confirm_threshold(self, summary: Optional[MatchSummary] = None) -> float:
        if self._is_ambiguous_family_present(summary):
            return float(self.project_config.app.get("ambiguous_map_confirm_threshold", self.project_config.app.get("map04_map16_confirm_threshold", 0.60)))
        return float(self.project_config.app.get("recognition_confirm_threshold", 0.70))

    def _recognition_loop_interval_ms(self) -> int:
        return max(80, int(self.project_config.app.get("recognition_loop_interval_ms", 180)))

    def _show_map_confirmation(self, summary: MatchSummary) -> None:
        if summary.best is None:
            return
        self._active_ambiguous_map_ids = self._ambiguous_map_ids_for_summary(summary)
        score = self._best_confidence(summary)
        confirm_map_id = self._alignment_map_id(summary.best.map_id)
        message = f"置信度 {score:.3f}\nF3：确认当前地图\n如果不是这张图，请按 F8 重新识别"
        if self._is_ambiguous_family_present(summary):
            message = f"{self._ambiguous_manual_prompt()}\n{message}"
        template_image = load_entry_template(self.project_config.app, confirm_map_id)
        template_title = f"当前单帧识别入口结构：{confirm_map_id}"
        if template_image is None:
            template_image = load_floor_template(self.project_config.app, confirm_map_id, "1st")
            template_title = f"当前单帧识别模板：{confirm_map_id}"
        if self._active_ambiguous_map_ids:
            template_title = "可确认所识别地图（默认F3确认）"
        image = None
        if self._is_ambiguous_family_present(summary):
            image, regions = self._make_ambiguous_confirmation_sheet(template_image, template_title)
            self._register_ambiguous_cheatsheet_regions(regions)
        if image is None:
            image = template_image
        try:
            if image is None:
                known_anchors_path = resolve_config_path(
                    self.project_config.root_dir,
                    str(self.project_config.app.get("alignment_known_anchors_path", "config/side_door_anchors_1st.json")),
                )
                _known_point, full_image_path = load_known_anchor(self.project_config.root_dir, known_anchors_path, confirm_map_id)
                image = imread_unicode(full_image_path)
            if image is None:
                raise RuntimeError(f"无法读取一楼模板图：{confirm_map_id}")
        except Exception as exc:
            LOGGER.debug("failed to load known first-floor map for confirmation", exc_info=True)
            image = None
            message = f"{summary.best.map_id} / {summary.best.map_name}\n置信度 {score:.3f}\nF3：确认\n如果不是这张图，请按 F8 重新识别\n{exc}"
            if self._is_ambiguous_family_present(summary):
                message = f"{self._ambiguous_manual_prompt()}\n{message}"
        if image is not None and self._active_ambiguous_map_ids:
            self.cheatsheet.show_interactive_image(
                image,
                title=f"选择正确布局：{' / '.join(self._active_ambiguous_map_ids)}",
            )
        elif image is not None:
            self.cheatsheet.clear_click_handler()
            self.cheatsheet.show_image_with_message(image, title=f"确认当前地图：{confirm_map_id}", message=message)
        else:
            self.cheatsheet.clear_click_handler()
            self.cheatsheet.show_message(message, title="确认当前地图吗？")
        self.status_var.set(f"等待确认当前地图：{summary.best.map_id}，置信度 {score:.3f}")
        self.result_var.set(f"确认地图：{summary.best.map_id} / {summary.best.map_name}  {score:.3f}")

    def start_recognition_loop(self, from_hotkey: bool = False) -> None:
        self._awaiting_unknown_anchor = False
        self._pending_alignment_map_id = None
        self._set_ambiguous_choice_visible(False)
        self._recognition_confirm_pending = False
        self._recognition_loop_active = False
        self._recognition_loop_from_hotkey = from_hotkey
        self._recognition_frame_index = 0
        self.cheatsheet.clear_click_handler()
        self.status_var.set("开始单帧识别，识别后等待 F3 确认。")
        self.run_recognition(from_hotkey=from_hotkey, loop_mode=False)

    def request_recognition_start(self, from_hotkey: bool = False) -> None:
        if self._realtime_overlay_controller.active:
            self._realtime_overlay_controller.stop()
        self._confirmed_alignment_map_id = None
        self._last_unknown_anchor = None
        self._first_floor_side_door_constraint_active = False
        self.start_recognition_loop(from_hotkey=from_hotkey)

    def confirm_recognized_map(self) -> None:
        if not self._recognition_confirm_pending:
            return
        self._recognition_confirm_pending = False
        self._recognition_loop_active = False
        self._set_ambiguous_choice_visible(False)
        self.cheatsheet.clear_click_handler()
        self._confirm_key_down = self._is_global_key_down(0x72) or self._is_global_key_down(0x0D) or self._is_global_key_down(0x20)
        self.request_side_door_alignment(silent=True)

    def confirm_manual_map_choice(self, map_id: str) -> None:
        if not self._manual_map_select_active or self.last_summary is None:
            return
        selected = next((result for result in self.last_summary.results if result.map_id == map_id), None)
        if selected is None:
            cfg = self.project_config.maps.get(map_id)
            if cfg is None:
                return
            selected = MatchResult(
                map_id=map_id,
                map_name=cfg.name,
                color_score=0.0,
                ssim_score=0.0,
                deep_score=0.0,
                candidate_score=0.0,
                template_score=0.0,
                feature_score=0.0,
                structure_score=0.0,
                partial_structure_score=0.0,
                entrance_patch_score=0.0,
                entrance_shape_score=0.0,
                entrance_direction_score=0.0,
                entrance_corridor_pair_score=0.0,
                anchored_subset_score=0.0,
                corridor_component_score=0.0,
                entry_corridor_score=0.0,
                door_anchor_score=0.0,
                final_score=1.0,
                cnn_score=float(self.last_cnn_scores.get(map_id, 0.0)),
                source="manual",
            )
        self.last_summary.best = selected
        self.last_summary.is_reliable = True
        self.last_summary.status = f"manual selected: {map_id}"
        selected.is_reliable = True
        selected.reason = self.last_summary.status
        self._set_ambiguous_choice_visible(False)
        self._recognition_confirm_pending = False
        self._recognition_loop_active = False
        self.cheatsheet.clear_click_handler()
        self._active_floor_suffix = "1st"
        self._pending_alignment_map_id = self._alignment_map_id(selected.map_id)
        self._confirmed_alignment_map_id = self._pending_alignment_map_id
        self._set_active_route_layouts(selected.map_id)
        self._show_active_route_layout()
        self.result_var.set(f"已手动确认：{selected.map_id} / {selected.map_name}")
        self.status_var.set(f"已手动确认地图：{selected.map_id}")
        self.request_side_door_alignment(silent=True)

    def reject_recognized_map(self) -> None:
        self.status_var.set("F4 已停用；如需重新识别请按 F8。")

    def run_recognition(self, from_hotkey: bool = False, loop_mode: bool = False) -> None:
        if loop_mode and (not self._recognition_loop_active or self._recognition_confirm_pending):
            return
        if self._recognition_running:
            return
        self._recognition_running = True
        try:
            capture, current_roi = capture_scaled_cnn_recognition_roi()
            cnn_scores: dict[str, float] = {}
            if self.cnn_classifier is None:
                detail = self.cnn_load_error or "未知原因"
                raise RuntimeError(
                    "CNN 未启用，已取消识别。当前版本只允许使用 CNN，不再回退到 map_template。"
                    f"\n原因：{detail}"
                    "\n请确认 models/map_cnn.onnx 和 models/map_cnn_info.json 与 exe 在同一个解压目录内。"
                )
            cnn_scores = dict(self.cnn_classifier.predict_proba(current_roi))
            if not cnn_scores:
                raise RuntimeError("CNN 没有返回任何分数，已取消识别。")
            self.last_cnn_scores = cnn_scores
            summary = self._summary_from_cnn(current_roi, cnn_scores)
        except (CaptureError, ValueError, RuntimeError) as exc:
            self.status_var.set(f"识别失败：{exc}")
            self.result_var.set("识别失败")
            if from_hotkey:
                self.cheatsheet.show_message(f"识别失败：{exc}", title="识别失败")
            else:
                messagebox.showerror("识别失败", str(exc))
            self._recognition_running = False
            return

        try:
            self.last_capture = capture
            self.last_current_roi = current_roi
            self.last_summary = summary
            self.raw_panel.set_image(capture.image)
            self.roi_panel.set_image(current_roi)

            best_template = None
            if summary.best is not None and summary.best.source in {"sample", "sample_map"}:
                best_template = self.sample_db.image_by_sample_id(summary.best.sample_id)
            elif summary.best is not None and summary.best.map_id in self.map_db.templates:
                best_template = self.map_db.templates[summary.best.map_id].template
            self.template_panel.set_image(best_template)

            for item in self.tree.get_children():
                self.tree.delete(item)
            top_scores = [result.cnn_score if result.cnn_score > 0 else result.final_score for result in summary.top3]
            for idx, result in enumerate(summary.top3, 1):
                score = result.cnn_score if result.cnn_score > 0 else result.final_score
                next_score = top_scores[idx] if idx < len(top_scores) else 0.0
                self.tree.insert(
                    "",
                    "end",
                    values=(
                        idx,
                        f"{result.map_id} {result.map_name}",
                        f"{result.final_score:.3f}",
                        f"{result.cnn_score:.3f}" if result.cnn_score > 0 else "",
                        f"{score - next_score:.3f}",
                        str(result.sample_count),
                        result.source,
                    ),
                )

            if summary.best is None:
                self.result_var.set("无法识别")
            else:
                prefix = "[OK]" if summary.is_reliable else "[?]"
                self.result_var.set(
                    f"{prefix} {summary.best.map_id} / {summary.best.map_name}  分数 {summary.best.final_score:.3f}"
                )

            self.status_var.set(f"{capture.message}；{summary.status}")
            self._set_log(self._format_log(capture, summary))
            LOGGER.info("\n%s", self._format_log(capture, summary))

            if bool(self.project_config.app.get("debug_save", True)):
                self.save_debug_images(silent=True)
            if summary.best is not None:
                self._recognition_loop_active = False
                self._recognition_confirm_pending = True
                self._manual_map_select_active = self._is_ambiguous_family_present(summary)
                self._confirm_key_down = False
                self._show_map_confirmation(summary)
            else:
                self._update_cheatsheet(summary)
        finally:
            self._recognition_running = False

    def _alignment_map_id(self, base_map_id: str) -> str:
        floor_suffix = str(self.project_config.app.get("alignment_known_map_suffix", "1st")).strip()
        if floor_suffix and not base_map_id.endswith(f"_{floor_suffix}"):
            return f"{base_map_id}_{floor_suffix}"
        return base_map_id

    def _floor_map_id(self, alignment_map_id: str, floor_suffix: str) -> str:
        return f"{base_map_id_from_alignment(alignment_map_id)}_{floor_suffix}"

    def _request_second_floor_location(self) -> None:
        now = time.monotonic()
        if self._second_floor_location_pending or now - self._last_second_floor_request_time < 0.35:
            return
        self._last_second_floor_request_time = now
        self.switch_to_second_floor()

    def switch_to_second_floor(self) -> None:
        if self._active_floor_suffix == "1st":
            self._second_floor_transition_constraint_active = True
        self._active_floor_suffix = "2nd"
        if self._confirmed_alignment_map_id is None:
            self.cheatsheet.show_message("请先完成 CNN 地图确认，再按 F5 切换二楼定位", title="二楼定位")
            self.status_var.set("已请求二楼定位，但尚未完成 CNN 地图确认。")
            return
        if self._realtime_overlay_controller.active:
            self._refresh_realtime_overlay_context()
            self.status_var.set("实时同比覆盖已切换到二楼并重新全局匹配。")
            return
        self._show_active_route_layout()
        if self._second_floor_location_pending:
            return
        self._second_floor_location_pending = True
        delay_ms = max(0, int(self.project_config.app.get("second_floor_location_delay_ms", 250)))
        self.status_var.set("已切换到二楼，正在准备 CV 定位玩家。")
        if delay_ms == 0:
            self._run_second_floor_location()
        else:
            self.after(delay_ms, self._run_second_floor_location)

    def _run_second_floor_location(self) -> None:
        self._second_floor_location_pending = False
        if self._confirmed_alignment_map_id is None:
            return
        if self._use_semantic_cv_location():
            self.status_var.set("已切换到二楼定位，正在使用 CV 语义匹配定位玩家。")
            try:
                self._capture_and_run_semantic_cv_location("2nd")
                self._second_floor_transition_constraint_active = False
            except Exception as exc:
                self.status_var.set(f"二楼CV定位失败：{exc}")
                self.cheatsheet.show_message(f"二楼CV定位失败\n{exc}", title="二楼定位失败")
            return
        try:
            self.status_var.set("已切换到二楼定位，正在重新定位玩家。")
            self._capture_and_run_second_floor_roi_affine_location()
        except Exception as exc:
            self.status_var.set(f"二楼定位失败：{exc}")
            self.cheatsheet.show_message(f"二楼定位失败\n{exc}", title="二楼定位失败")

    def _active_template_image(self, map_id: str, fallback: np.ndarray) -> tuple[str, np.ndarray]:
        floor_map_id = self._floor_map_id(map_id, self._active_floor_suffix)
        image = load_floor_template(self.project_config.app, map_id, self._active_floor_suffix)
        if image is None:
            return map_id, fallback
        return floor_map_id, image

    def request_side_door_alignment(self, silent: bool = False) -> None:
        if self.last_current_roi is None or self.last_summary is None or self.last_summary.best is None:
            if not silent:
                messagebox.showinfo("无法对齐", "请先按 F8 识别当前地图。")
            return
        self._recognition_loop_active = False
        self._recognition_confirm_pending = False
        self._manual_map_select_active = False
        self._set_active_route_layouts(self.last_summary.best.map_id)
        self._pending_alignment_map_id = self._alignment_map_id(self.last_summary.best.map_id)
        self._active_floor_suffix = "1st"
        if self._use_semantic_cv_location():
            self._confirmed_alignment_map_id = self._pending_alignment_map_id
            self._awaiting_unknown_anchor = False
            prompt = "已确认侧门结构，请切换到全览后按 F2 进行首次 CV 定位；F5 切换二楼路线图"
            self.status_var.set(f"{prompt}：{self._pending_alignment_map_id}")
            self.result_var.set("等待 F2 CV定位")
            self._show_active_route_layout()
            if not silent:
                messagebox.showinfo("确认定位", prompt)
            self._run_initial_side_door_cv_location()
            return
        self._awaiting_unknown_anchor = True
        self._awaiting_click_started_at = time.monotonic()
        self._anchor_key_down = self._is_global_key_down(0x71)
        if self._use_semantic_cv_location():
            prompt = "已确认，请将游戏内地图切换到全览（固定比例尺），然后按 F2 使用 CV 语义匹配定位；F5 切换楼层并定位"
        elif self._use_roi_affine_location():
            prompt = "已确认，请将游戏内地图切换到全览（固定比例尺），然后按 F2 使用全局仿射矩阵定位"
        elif self._use_structure_registration_location():
            prompt = "已确认，请将游戏内地图切换到全览（固定比例尺），然后按 F2 进行结构配准定位"
        else:
            prompt = "已确认，请将游戏内地图切换到全览（刚刚所固定的截图规范比例尺），再移动光标至侧门锚点上方，并点击 F2"
        self.status_var.set(f"{prompt}：{self._pending_alignment_map_id}")
        if self._use_semantic_cv_location():
            self.result_var.set("等待 F1 CV定位")
            title = "等待CV定位"
        elif self._use_roi_affine_location():
            self.result_var.set("等待 F1 全局仿射定位")
            title = "等待全局仿射定位"
        elif self._use_structure_registration_location():
            self.result_var.set("等待 F1 结构配准定位")
            title = "等待结构配准"
        else:
            self.result_var.set("等待 F1 确认侧门锚点")
            title = "等待侧门锚点"
        prompt = prompt.replace("F1", "F2")
        self.result_var.set("等待 F2 定位")
        title = "等待定位"
        self.cheatsheet.show_message(prompt, title=title)
        if not silent:
            messagebox.showinfo("确认定位", prompt)

    def _run_initial_side_door_cv_location(self) -> None:
        self._first_floor_side_door_constraint_active = True
        try:
            self._capture_and_run_semantic_cv_location("1st")
        except Exception as exc:
            self.status_var.set(f"initial side-door CV location failed: {exc}")
            self.cheatsheet.show_message(f"initial CV location failed\n{exc}", title="Initial location failed")
        finally:
            # Later F2 requests intentionally search the full first-floor template.
            self._first_floor_side_door_constraint_active = False

    def _run_background_alignment(self, unknown_anchor: tuple[float, float]) -> None:
        if self.last_alignment_roi is None or not self._pending_alignment_map_id:
            raise RuntimeError("缺少对齐比例尺截图或地图编号")
        app = self.project_config.app
        known_anchors_path = resolve_config_path(
            self.project_config.root_dir,
            str(app.get("alignment_known_anchors_path", "config/side_door_anchors_1st.json")),
        )
        scales_path = resolve_config_path(
            self.project_config.root_dir,
            str(app.get("alignment_scale_config_path", "config/screenshot_scale_calibration.json")),
        )
        result = align_unknown_to_known(
            root_dir=self.project_config.root_dir,
            map_id=self._pending_alignment_map_id,
            unknown_image=self.last_alignment_roi,
            unknown_anchor=unknown_anchor,
            known_anchors_path=known_anchors_path,
            scales_path=scales_path,
            preprocess_config=self.preprocess_config,
            default_scale=float(app.get("alignment_default_scale", 1.0)),
            overlay_alpha=float(app.get("alignment_overlay_alpha", 0.45)),
        )
        self.last_alignment_result = result
        debug_dir = ensure_dir(self.project_config.root_dir / "assets" / "debug" / "alignment_preview")
        ts = timestamp()
        overlay_path = debug_dir / f"{ts}_{self._pending_alignment_map_id}_overlay.png"
        diff_path = debug_dir / f"{ts}_{self._pending_alignment_map_id}_diff.png"
        heatmap_path = debug_dir / f"{ts}_{self._pending_alignment_map_id}_heatmap.png"
        imwrite_unicode(overlay_path, result.overlay)
        imwrite_unicode(diff_path, result.diff)
        imwrite_unicode(heatmap_path, result.heatmap)
        self._confirmed_alignment_map_id = self._pending_alignment_map_id
        self._active_floor_suffix = "1st"
        transform = result.transform
        self.result_var.set(
            f"已后台对齐：{self._pending_alignment_map_id} "
            f"scale={transform.scale:.4f} unknown=({unknown_anchor[0]:.1f},{unknown_anchor[1]:.1f})"
        )
        LOGGER.info(
            "alignment completed map=%s scale=%.4f known_anchor=(%.1f, %.1f) "
            "unknown_anchor=(%.1f, %.1f) extra_offset=(%.1f, %.1f) top_left=(%.1f, %.1f)",
            transform.map_id,
            transform.scale,
            transform.known_anchor[0],
            transform.known_anchor[1],
            transform.unknown_anchor[0],
            transform.unknown_anchor[1],
            transform.extra_offset[0],
            transform.extra_offset[1],
            transform.top_left[0],
            transform.top_left[1],
        )
        self._render_player_location(result, self.last_alignment_roi, debug_dir, timestamp_value=ts, fallback_image=result.diff)

    def relocate_player_marker(self) -> None:
        self.status_var.set("收到 F2，正在重新定位玩家。")
        self._active_floor_suffix = "1st"
        if self._realtime_overlay_controller.active:
            self._refresh_realtime_overlay_context()
            self.status_var.set("实时同比覆盖已切换到一楼并重新全局匹配。")
            return
        if self._awaiting_unknown_anchor:
            self.confirm_side_door_cursor()
            return
        if self._use_semantic_cv_location():
            if self._confirmed_alignment_map_id is None:
                self.cheatsheet.show_message("请先完成 CNN 地图确认\nF8 识别 -> F3 确认 -> 全览中按 F2", title="无法重新定位")
                self.status_var.set("无法重新定位玩家：缺少已确认地图。")
                return
            first_f2_side_door_constraint = self._first_floor_side_door_constraint_active
            try:
                self._capture_and_run_semantic_cv_location("1st")
            except Exception as exc:
                self.status_var.set(f"CV重新定位失败：{exc}")
                self.cheatsheet.show_message(f"CV重新定位失败\n{exc}", title="重新定位失败")
            finally:
                if first_f2_side_door_constraint:
                    self._first_floor_side_door_constraint_active = False
            return
        if self._use_roi_affine_location():
            if self._confirmed_alignment_map_id is None:
                self.cheatsheet.show_message("请先完成 CNN 地图确认\nF8 识别 -> F3 确认 -> 全览中按 F2", title="无法重新定位")
                self.status_var.set("无法重新定位玩家：缺少已确认地图。")
                return
            try:
                self._capture_and_run_roi_affine_location()
            except Exception as exc:
                self.status_var.set(f"全局仿射重新定位失败：{exc}")
                self.cheatsheet.show_message(f"全局仿射重新定位失败\n{exc}", title="重新定位失败")
            return
        if self._use_structure_registration_location():
            if self._confirmed_alignment_map_id is None:
                self.cheatsheet.show_message("请先完成 CNN 地图确认\nF8 识别 -> F3 确认 -> 全览中按 F2", title="无法重新定位")
                self.status_var.set("无法重新定位玩家：缺少已确认地图。")
                return
            try:
                self._capture_and_run_structure_registration()
            except Exception as exc:
                self.status_var.set(f"结构配准重新定位失败：{exc}")
                self.cheatsheet.show_message(f"结构配准重新定位失败\n{exc}", title="重新定位失败")
            return
        if self.last_alignment_result is None or self._confirmed_alignment_map_id is None or self._last_unknown_anchor is None:
            self.cheatsheet.show_message("请先完成一次地图确认和侧门锚点确认\nF8 识别 -> F3 确认 -> 全览中侧门上方按 F2", title="无法重新定位")
            self.status_var.set("无法重新定位玩家：缺少已确认地图或侧门锚点。")
            return
        app = self.project_config.app
        capture_key = str(app.get("alignment_screen_capture_roi_key", "alignment_screen_capture_roi"))
        map_roi_key = str(app.get("alignment_map_roi_key", "alignment_map_roi"))
        try:
            capture, alignment_roi, _scaled_map_roi = capture_location_roi(
                app,
                capture_key=capture_key,
                map_roi_key=map_roi_key,
                message="玩家重新定位截图成功",
            )
        except (CaptureError, ValueError, RuntimeError) as exc:
            self.status_var.set(f"玩家重新定位截图失败：{exc}")
            self.cheatsheet.show_message(f"玩家重新定位截图失败\n{capture_key}={app.get(capture_key)}\n{exc}", title="重新定位失败")
            return
        self.last_alignment_capture = capture
        self.last_alignment_roi = alignment_roi
        self.raw_panel.set_image(capture.image)
        self.roi_panel.set_image(alignment_roi)
        debug_dir = ensure_dir(self.project_config.root_dir / "assets" / "debug" / "alignment_preview")
        self._render_player_location(self.last_alignment_result, alignment_roi, debug_dir, fallback_image=self.last_alignment_result.diff)

    def _second_floor_map_id(self) -> str:
        map_id = self._location_layout_map_id()
        if map_id is None:
            raise RuntimeError("缺少 CNN 已确认地图编号")
        return self._floor_map_id(map_id, "2nd")

    def _capture_alignment_roi(self, message: str) -> tuple[CaptureInfo, np.ndarray]:
        app = self.project_config.app
        capture_key = str(app.get("alignment_screen_capture_roi_key", "alignment_screen_capture_roi"))
        map_roi_key = str(app.get("alignment_map_roi_key", "alignment_map_roi"))
        capture, alignment_roi, geometry = capture_location_roi_with_geometry(
            app,
            capture_key=capture_key,
            map_roi_key=map_roi_key,
            message=message,
        )
        self.last_alignment_capture = capture
        self.last_alignment_roi = alignment_roi
        self._last_alignment_geometry = geometry
        self.raw_panel.set_image(capture.image)
        self.roi_panel.set_image(alignment_roi)
        return capture, alignment_roi

    def _semantic_cv_project_root(self) -> Path:
        app = self.project_config.app
        configured = app.get("semantic_cv_project_dir")
        if configured:
            return resolve_config_path(self.project_config.root_dir, str(configured))
        return self.project_config.root_dir.parent / "game_map_localizer"

    def _create_realtime_overlay_controller(self) -> RealtimeOverlayController:
        localizer_root = self._semantic_cv_project_root()
        app = self.project_config.app
        realtime_roi = self._realtime_capture_roi()
        try:
            worker_command = self._semantic_cv_worker_command(localizer_root)
        except RuntimeError:
            # Keep startup compatible with old configurations. The actionable
            # missing-worker error is surfaced only if the new feature is used.
            worker_command = [str(localizer_root / "GameMapLocalizer.exe"), "--worker"]
        tracker = RealtimeTrackingClient(
            worker_command,
            cwd=localizer_root,
            timeout_seconds=float(
                self.project_config.app.get("realtime_overlay_worker_timeout_seconds", 4.0)
            ),
        )
        return RealtimeOverlayController(
            scheduler=_TkScheduler(self),
            tracker=tracker,
            overlay_factory=lambda route_image: TrackedMapOverlay(
                route_image,
                screen_bounds=realtime_roi,
            ),
            cheatsheet=_CheatsheetAdapter(self.cheatsheet),
            interval_ms=int(self.project_config.app.get("realtime_overlay_interval_ms", 180)),
            bad_frames_to_hide=int(
                self.project_config.app.get("realtime_overlay_bad_frames_to_hide", 3)
            ),
            good_frames_to_show=int(
                self.project_config.app.get("realtime_overlay_good_frames_to_show", 2)
            ),
            max_worker_failures=int(
                app.get("realtime_overlay_max_worker_failures", 6)
            ),
            target_fps=float(app.get("realtime_overlay_target_fps", 40.0)),
            structure_fps=float(app.get("realtime_overlay_structure_fps", 10.0)),
            fast_downscale=float(app.get("realtime_overlay_fast_downscale", 0.40)),
            freeze_timeout_seconds=float(
                app.get("realtime_overlay_freeze_timeout_ms", 500)
            )
            / 1000.0,
            wide_correction_seconds=float(
                app.get("realtime_overlay_wide_correction_seconds", 1.0)
            ),
            local_failures_to_expand=int(
                app.get("realtime_overlay_micro_failures_to_expand", 2)
            ),
            wide_failures_to_global=int(
                app.get("realtime_overlay_wide_failures_to_global", 2)
            ),
        )

    def _realtime_capture_roi(self) -> tuple[int, int, int, int]:
        value = self.project_config.app.get(
            "realtime_overlay_capture_roi",
            [800, 240, 1340, 1110],
        )
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            raise ValueError("realtime_overlay_capture_roi 必须包含 x、y、宽、高")
        roi = tuple(int(item) for item in value)
        if roi[0] < 0 or roi[1] < 0 or roi[2] <= 0 or roi[3] <= 0:
            raise ValueError(f"实时覆盖截图区域无效：{roi}")
        return roi

    def _realtime_tracker_config(self, localizer_root: Path) -> dict:
        cfg = self._load_semantic_cv_config(localizer_root)
        cfg.pop("fixed_scale", None)
        # The capture callback already returns the map ROI, so the worker must
        # not apply the standalone localizer's screenshot-level crop again.
        cfg["map_roi"] = None
        # The overlay tracks map structure, not player identity. The ONNX player
        # detector costs hundreds of milliseconds per frame; the lightweight
        # HSV mask is sufficient to exclude moving markers in this isolated mode.
        player_detector = dict(cfg.get("player_detector", {}))
        player_detector["backend"] = "hsv"
        cfg["player_detector"] = player_detector
        cfg["realtime_skip_dynamic_ignore"] = True
        app = self.project_config.app
        cfg["realtime_tracking"] = {
            "global_scale_min": float(app.get("realtime_overlay_scale_min", 1.10)),
            "global_scale_max": float(app.get("realtime_overlay_scale_max", 1.55)),
            "global_scale_step": float(app.get("realtime_overlay_global_scale_step", 0.03)),
            "position_radius": int(app.get("realtime_overlay_position_radius", 100)),
            "micro_position_radius": int(
                app.get("realtime_overlay_micro_position_radius", 50)
            ),
            "wide_position_radius": int(
                app.get("realtime_overlay_wide_position_radius", 150)
            ),
            "micro_scale_radius": float(
                app.get("realtime_overlay_micro_scale_radius", 0.03)
            ),
            "wide_scale_radius": float(
                app.get("realtime_overlay_wide_scale_radius", 0.08)
            ),
            "micro_scale_step": float(
                app.get("realtime_overlay_micro_scale_step", 0.01)
            ),
            "wide_scale_step": float(
                app.get("realtime_overlay_wide_scale_step", 0.02)
            ),
            # Backward-compatible values used by auto mode and older workers.
            "scale_radius": float(app.get("realtime_overlay_scale_radius", 0.03)),
            "scale_step": float(app.get("realtime_overlay_local_scale_step", 0.01)),
            "max_position_jump": float(app.get("realtime_overlay_max_position_jump", 180)),
            "max_scale_jump_ratio": float(
                app.get("realtime_overlay_max_scale_jump_ratio", 0.24)
            ),
            "min_visible_pixels": int(
                app.get("realtime_overlay_min_visible_pixels", 300)
            ),
            "min_score": float(app.get("realtime_overlay_min_score", 0.30)),
            "min_score_gap": float(app.get("realtime_overlay_min_score_gap", 0.01)),
        }
        return cfg

    def _build_realtime_tracking_context(self) -> TrackingContext:
        if self._manual_map_select_active or self._recognition_confirm_pending:
            raise RuntimeError("人工选图或地图确认期间不能开启实时覆盖")
        if self._confirmed_alignment_map_id is None:
            raise RuntimeError("请先完成地图识别与确认，再开启实时同比覆盖")
        map_id = self._semantic_cv_map_id(self._active_floor_suffix)
        route_path = self._resolve_route_template_path(map_id)
        if route_path is None:
            raise RuntimeError(f"缺少路线图：{map_id}")
        route_image = imread_unicode(route_path)
        if route_image is None:
            raise RuntimeError(f"无法读取路线图：{route_path}")

        localizer_root = self._semantic_cv_project_root()
        cfg = self._realtime_tracker_config(localizer_root)
        processed_dir = resolve_config_path(
            localizer_root,
            str(cfg.get("processed_template_dir", "templates_processed")),
        )
        locate_image = imread_unicode(processed_dir / map_id / "image.png")
        if locate_image is None:
            raise RuntimeError(f"缺少实时定位模板：{processed_dir / map_id / 'image.png'}")
        route_h, route_w = route_image.shape[:2]
        locate_h, locate_w = locate_image.shape[:2]
        affine = self._new_layout_route_affine_matrix(map_id, (route_w, route_h))
        template_from_route = build_template_from_route_matrix(
            locate_size=(locate_w, locate_h),
            route_size=(route_w, route_h),
            coordinate_mode=str(
                self.project_config.app.get("route_map_coordinate_mode", "scale_to_route")
            ),
            coordinate_override=self._route_map_coordinate_override(map_id),
            clean_to_route_affine=affine,
        )
        app = self.project_config.app
        realtime_roi = self._realtime_capture_roi()
        reference_value = app.get(
            "realtime_overlay_reference_screen_size",
            [2560, 1600],
        )
        if not isinstance(reference_value, (list, tuple)) or len(reference_value) != 2:
            raise ValueError("realtime_overlay_reference_screen_size 必须包含宽和高")
        reference_size = (int(reference_value[0]), int(reference_value[1]))
        capture_frame = PersistentRealtimeCapture(
            realtime_roi,
            reference_size=reference_size,
        )

        return TrackingContext(
            map_id=map_id,
            tracker_config=cfg,
            route_image=route_image,
            template_from_route=template_from_route,
            capture=capture_frame,
            initial_anchor=self._realtime_localization_anchors.get(map_id),
            locked_scale=(
                self._realtime_scale_lock[1]
                if self._realtime_scale_lock is not None
                and self._realtime_scale_lock[0] == map_id
                else None
            ),
            opacity=float(app.get("realtime_overlay_alpha", 0.62)),
            revision=f"{map_id}|{route_path}|{route_w}x{route_h}|{realtime_roi}",
        )

    def toggle_realtime_overlay(self) -> None:
        if self._realtime_overlay_controller.active:
            self._realtime_overlay_controller.stop()
            self.status_var.set("已关闭实时同比覆盖，恢复常态悬浮窗。")
            return
        try:
            context = self._build_realtime_tracking_context()
            self._realtime_overlay_controller.start(context)
            if context.locked_scale is not None:
                self.status_var.set(
                    f"实时同比覆盖已开启，固定 scale={context.locked_scale:.4f}，"
                    "只搜索地图位置。"
                )
            elif context.initial_anchor is not None:
                self.status_var.set("实时同比覆盖已开启，正在使用首次定位锚点快速校正。")
            else:
                self.status_var.set("实时同比覆盖已开启，缺少可用锚点，正在全局匹配当前地图画面。")
        except Exception as exc:
            LOGGER.exception("failed to start realtime map overlay")
            self.status_var.set(f"无法开启实时同比覆盖：{exc}")
            self.cheatsheet.show_message(
                f"无法开启实时同比覆盖\n{exc}",
                title="实时覆盖",
            )

    def toggle_realtime_scale_lock(self) -> None:
        try:
            map_id = self._semantic_cv_map_id(self._active_floor_suffix)
        except RuntimeError as exc:
            self.status_var.set(f"无法锁定实时缩放：{exc}")
            return

        current = self._realtime_scale_lock
        if current is not None and current[0] == map_id:
            self._realtime_scale_lock = None
            self._realtime_overlay_controller.set_scale_lock(None)
            self.status_var.set("已解除实时缩放锁定；恢复多尺度结构搜索。")
            return

        scale = None
        if (
            self._realtime_overlay_controller.active
            and self._realtime_overlay_controller.map_id == map_id
        ):
            scale = self._realtime_overlay_controller.current_scale
        if scale is None:
            anchor = self._realtime_localization_anchors.get(map_id)
            if anchor is not None:
                scale = anchor.scale
        if scale is None:
            self.status_var.set(
                "无法锁定实时缩放：请先完成一次 F2 定位或 F7 可信匹配。"
            )
            return

        self._realtime_scale_lock = (map_id, float(scale))
        self._realtime_overlay_controller.set_scale_lock(float(scale))
        lock_key = self._hotkeys.get("toggle_realtime_scale_lock", "F9")
        self.status_var.set(
            f"已锁定 {map_id} 实时缩放 scale={float(scale):.4f}；"
            f"结构匹配只搜索位置，{lock_key} 可解除。"
        )

    def _refresh_realtime_overlay_context(self) -> None:
        if not self._realtime_overlay_controller.active:
            return
        try:
            self._realtime_overlay_controller.update_context(
                self._build_realtime_tracking_context()
            )
        except Exception as exc:
            LOGGER.exception("failed to refresh realtime overlay context")
            self.status_var.set(f"实时覆盖上下文更新失败：{exc}")
            self.cheatsheet.show_message(
                f"实时覆盖已停止\n{exc}",
                title="实时覆盖",
            )

    def _poll_realtime_overlay_status(self) -> None:
        state = self._realtime_overlay_controller.state
        key = self._hotkeys.get("toggle_realtime_overlay", "F7")
        labels = {
            OverlayState.NORMAL: f"开启实时同比覆盖 ({key})",
            OverlayState.ACQUIRING: f"实时匹配中 ({key}关闭)",
            OverlayState.TRACKING: f"实时覆盖中 ({key}关闭)",
            OverlayState.PAUSED_NOT_VISIBLE: f"等待地图恢复 ({key}关闭)",
            OverlayState.STOPPING: "正在关闭实时覆盖",
        }
        label = labels[state]
        if state == OverlayState.TRACKING:
            performance = self._realtime_overlay_controller.performance
            if performance["fast_fps"] > 0:
                lock_text = " / 缩放已锁" if self._realtime_overlay_controller.scale_locked else ""
                label = (
                    f"实时覆盖 {performance['fast_fps']:.0f} FPS"
                    f" / 结构 {performance['structure_fps']:.1f}{lock_text} ({key}关闭)"
                )
        self.realtime_overlay_button_var.set(label)
        if state != self._last_realtime_overlay_state:
            if state == OverlayState.TRACKING:
                if self._realtime_overlay_controller.scale_locked:
                    self.status_var.set("实时同比覆盖正在固定缩放并跟踪地图平移。")
                else:
                    self.status_var.set("实时同比覆盖正在跟踪地图平移与缩放。")
            elif state == OverlayState.PAUSED_NOT_VISIBLE:
                self.status_var.set("未检测到游戏地图，覆盖已隐藏；地图重开后会自动恢复。")
            self._last_realtime_overlay_state = state
        self.after(160, self._poll_realtime_overlay_status)

    def _semantic_cv_python(self, localizer_root: Path) -> Path:
        configured = self.project_config.app.get("semantic_cv_python")
        if configured:
            return resolve_config_path(self.project_config.root_dir, str(configured))
        return self.project_config.root_dir / ".venv-cnn" / "Scripts" / "python.exe"

    def _semantic_cv_command(self, localizer_root: Path, config_path: Path, image_path: Path, map_id: str) -> list[str]:
        configured_exe = self.project_config.app.get("semantic_cv_executable")
        localizer_exe = (
            resolve_config_path(self.project_config.root_dir, str(configured_exe))
            if configured_exe
            else localizer_root / "GameMapLocalizer.exe"
        )
        args = ["--config", str(config_path), "--image", str(image_path), "--map-id", map_id]
        if localizer_exe.exists():
            return [str(localizer_exe), *args]

        python_exe = self._semantic_cv_python(localizer_root)
        if not python_exe.exists():
            raise RuntimeError(f"找不到 CV 定位程序：{localizer_exe}；也找不到 Python 解释器：{python_exe}")
        return [str(python_exe), str(localizer_root / "localize_frame.py"), *args]

    def _semantic_cv_worker_command(self, localizer_root: Path) -> list[str]:
        configured_exe = self.project_config.app.get("semantic_cv_executable")
        localizer_exe = (
            resolve_config_path(self.project_config.root_dir, str(configured_exe))
            if configured_exe
            else localizer_root / "GameMapLocalizer.exe"
        )
        if localizer_exe.exists():
            return [str(localizer_exe), "--worker"]
        python_exe = self._semantic_cv_python(localizer_root)
        if not python_exe.exists():
            raise RuntimeError(f"找不到 CV 定位工作进程：{localizer_exe}；也找不到 Python 解释器：{python_exe}")
        return [str(python_exe), str(localizer_root / "localize_frame.py"), "--worker"]

    def _stop_semantic_cv_worker(self) -> None:
        worker = self._semantic_cv_worker
        self._semantic_cv_worker = None
        self._semantic_cv_worker_warmup_pending = False
        if worker is None:
            return
        try:
            if worker.poll() is None and worker.stdin is not None:
                worker.stdin.write(json.dumps({"operation": "shutdown"}, ensure_ascii=False) + "\n")
                worker.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        try:
            worker.wait(timeout=0.8)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait(timeout=0.8)
        finally:
            for stream in (worker.stdin, worker.stdout):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass

    def _start_semantic_cv_worker(self, localizer_root: Path) -> Optional[subprocess.Popen]:
        if not bool(self.project_config.app.get("semantic_cv_persistent_worker_enabled", True)):
            return None
        worker = self._semantic_cv_worker
        if worker is not None and worker.poll() is None:
            return worker
        if worker is not None:
            self._stop_semantic_cv_worker()
        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            worker = subprocess.Popen(
                self._semantic_cv_worker_command(localizer_root),
                cwd=str(localizer_root),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
            self._semantic_cv_worker = worker
            config_name = str(self.project_config.app.get("semantic_cv_config", "config.yaml"))
            config_path = resolve_config_path(localizer_root, config_name)
            if worker.stdin is None:
                raise RuntimeError("CV定位工作进程没有标准输入通道")
            worker.stdin.write(json.dumps({"operation": "warmup", "config": str(config_path)}, ensure_ascii=False) + "\n")
            worker.stdin.flush()
            self._semantic_cv_worker_warmup_pending = True
            return worker
        except Exception:
            self._stop_semantic_cv_worker()
            LOGGER.debug("failed to start persistent OpenCV DNN localizer", exc_info=True)
            return None

    def _semantic_cv_worker_response(self, worker: subprocess.Popen) -> dict[str, Any]:
        if worker.stdout is None:
            raise RuntimeError("CV定位工作进程没有标准输出通道")
        responses: queue.Queue[tuple[Optional[str], Optional[BaseException]]] = queue.Queue(maxsize=1)

        def read_response() -> None:
            try:
                responses.put((worker.stdout.readline(), None))
            except BaseException as exc:
                responses.put((None, exc))

        threading.Thread(target=read_response, daemon=True).start()
        try:
            raw, read_error = responses.get(
                timeout=float(self.project_config.app.get("semantic_cv_timeout_seconds", 30))
            )
        except queue.Empty as exc:
            raise RuntimeError("CV定位工作进程响应超时") from exc
        if read_error is not None:
            raise RuntimeError("读取 CV定位工作进程响应失败") from read_error
        if not raw:
            raise RuntimeError("CV定位工作进程已退出且未返回结果")
        response = json.loads(raw)
        if not isinstance(response, dict):
            raise RuntimeError("CV定位工作进程返回格式无效")
        if not bool(response.get("ok", False)):
            raise RuntimeError(str(response.get("error", "CV定位工作进程失败")))
        return response

    def _run_semantic_cv_worker(self, localizer_root: Path, config_path: Path, image_path: Path, map_id: str) -> Optional[dict[str, Any]]:
        worker = self._start_semantic_cv_worker(localizer_root)
        if worker is None:
            return None
        try:
            if self._semantic_cv_worker_warmup_pending:
                self._semantic_cv_worker_response(worker)
                self._semantic_cv_worker_warmup_pending = False
            if worker.stdin is None:
                raise RuntimeError("CV定位工作进程没有标准输入通道")
            worker.stdin.write(
                json.dumps(
                    {
                        "operation": "localize",
                        "config": str(config_path),
                        "image": str(image_path),
                        "map_id": map_id,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            worker.stdin.flush()
            return self._semantic_cv_worker_response(worker)
        except Exception:
            LOGGER.warning("persistent CV localizer failed; falling back to one-shot process", exc_info=True)
            self._stop_semantic_cv_worker()
            return None

    def _prewarm_semantic_cv_worker(self) -> None:
        try:
            localizer_root = self._semantic_cv_project_root()
            if localizer_root.exists():
                self._start_semantic_cv_worker(localizer_root)
        except Exception:
            LOGGER.debug("failed to prewarm persistent CV localizer", exc_info=True)

    def _shutdown_application(self) -> None:
        self._realtime_hotkey_listener.stop()
        self._scale_lock_hotkey_listener.stop()
        self._realtime_overlay_controller.shutdown()
        self._stop_semantic_cv_worker()
        self.destroy()

    def _semantic_cv_map_id(self, floor_suffix: str) -> str:
        map_id = self._location_layout_map_id()
        if map_id is None:
            raise RuntimeError("缺少 CNN 已确认地图编号")
        return self._floor_map_id(map_id, floor_suffix)

    def _semantic_cv_base_map_id(self, map_id: str) -> str:
        return base_map_id_from_alignment(map_id)

    def _is_new_layout_map(self, map_id: str) -> bool:
        base = self._semantic_cv_base_map_id(map_id)
        configured = self.project_config.app.get("new_layout_route_only_maps")
        if isinstance(configured, list) and configured:
            return base in {str(item) for item in configured}
        return base in {"map_18", "map_19", "map_20", "map_21", "map_22"}

    def _is_semantic_cv_route_only_map(self, map_id: str) -> bool:
        if bool(self.project_config.app.get("semantic_cv_route_only_all_maps", False)):
            return True
        return self._is_new_layout_map(map_id)

    def _shared_new_layout_route_affine_matrix(
        self,
        map_id: str,
        route_size: Optional[tuple[int, int]] = None,
    ) -> Optional[np.ndarray]:
        configured = self.project_config.app.get("new_layout_route_map_affine_transform")
        if not isinstance(configured, dict):
            return None
        map_ids = configured.get("map_ids")
        base_map_id = base_map_id_from_alignment(map_id)
        if not isinstance(map_ids, list) or base_map_id not in {str(item) for item in map_ids}:
            return None
        expected_route_size = configured.get("route_size")
        if (
            not isinstance(expected_route_size, list)
            or len(expected_route_size) != 2
            or not all(isinstance(value, (int, float)) for value in expected_route_size)
        ):
            return None
        if route_size is not None and route_size != (int(expected_route_size[0]), int(expected_route_size[1])):
            return None
        try:
            matrix = np.asarray(configured.get("matrix"), dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
            return None
        return matrix

    def _new_layout_route_affine_matrix(
        self,
        map_id: str,
        route_size: Optional[tuple[int, int]] = None,
    ) -> Optional[np.ndarray]:
        configured = self.project_config.app.get("new_layout_route_map_affine_overrides")
        item = configured.get(map_id) if isinstance(configured, dict) else None
        if isinstance(item, dict):
            expected_route_size = item.get("route_size")
            if (
                isinstance(expected_route_size, list)
                and len(expected_route_size) == 2
                and all(isinstance(value, (int, float)) for value in expected_route_size)
                and (route_size is None or route_size == (int(expected_route_size[0]), int(expected_route_size[1])))
            ):
                try:
                    matrix = np.asarray(item.get("matrix"), dtype=np.float64)
                except (TypeError, ValueError):
                    matrix = None
                if matrix is not None and matrix.shape == (2, 3) and np.isfinite(matrix).all():
                    return matrix
        return self._shared_new_layout_route_affine_matrix(map_id, route_size)

    def _has_route_map_coordinate_calibration(self, map_id: str) -> bool:
        if self._route_map_coordinate_override(map_id) is not None or self._new_layout_route_affine_matrix(map_id) is not None:
            return True
        return str(self.project_config.app.get("route_map_coordinate_mode", "scale_to_route")).strip().lower() == "direct"

    def _load_semantic_cv_config(self, localizer_root: Path) -> dict:
        config_name = str(self.project_config.app.get("semantic_cv_config", "config.yaml"))
        config_path = resolve_config_path(localizer_root, config_name)
        try:
            import yaml  # type: ignore

            with config_path.open("r", encoding="utf-8-sig") as f:
                data = yaml.safe_load(f) or {}
        except ImportError:
            # The localizer accepts JSON as YAML, but its checked-in config is YAML.
            # Keep this fallback explicit so a missing PyYAML error is easy to understand.
            raise RuntimeError("缺少 PyYAML，无法读取 game_map_localizer/config.yaml")
        if not isinstance(data, dict):
            raise RuntimeError(f"CV定位配置格式无效：{config_path}")
        return data

    def _prewarm_yolo_player_server(self) -> None:
        if self._yolo_server_prewarm_started:
            return
        self._yolo_server_prewarm_started = True
        try:
            localizer_root = self._semantic_cv_project_root()
            cfg = self._load_semantic_cv_config(localizer_root)
            detector = cfg.get("player_detector", {})
            if not isinstance(detector, dict) or str(detector.get("backend", "")).lower() != "yolo":
                return
            if not bool(detector.get("yolo_server_enabled", False)):
                return
            host = str(detector.get("yolo_server_host", "127.0.0.1"))
            port = int(detector.get("yolo_server_port", 49285))
            try:
                with socket.create_connection((host, port), timeout=0.2):
                    return
            except OSError:
                pass
            model_path = resolve_config_path(localizer_root, str(detector["yolo_model_path"]))
            python_exe = self._semantic_cv_python(localizer_root)
            server_script = localizer_root / "yolo_player_server.py"
            subprocess.Popen(
                [
                    str(python_exe), str(server_script), "--model", str(model_path), "--port", str(port),
                    "--imgsz", str(detector.get("yolo_imgsz", 1280)),
                    "--confidence", str(detector.get("yolo_confidence", 0.25)),
                    "--iou", str(detector.get("yolo_iou", 0.5)),
                ],
                cwd=str(localizer_root),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
        except Exception:
            LOGGER.debug("failed to prewarm YOLO player server", exc_info=True)

    def _route_template_dir(self) -> Path:
        app = self.project_config.app
        configured = app.get("route_template_maps_dir")
        if configured:
            return resolve_config_path(self.project_config.root_dir, str(configured))
        first_floor_dir = floor_template_dir(app, "1st")
        return first_floor_dir.parent.parent / "maps"

    def _resolve_route_template_path(self, map_id: str) -> Optional[Path]:
        directory = self._route_template_dir()
        for ext in (".jpg", ".png", ".jpeg"):
            path = directory / f"{map_id}{ext}"
            if path.exists():
                return path
        floor_suffix = "2nd" if map_id.endswith("_2nd") else "1st"
        route_path = resolve_floor_template_path(self.project_config.app, map_id, floor_suffix)
        if route_path is not None:
            return route_path
        return None

    def _semantic_cv_crop_offset(self, processed_dir: Path, map_id: str) -> tuple[float, float]:
        meta_path = processed_dir / map_id / "meta.json"
        try:
            with meta_path.open("r", encoding="utf-8-sig") as f:
                data = json.load(f)
            offset = data.get("crop_offset", [0, 0]) if isinstance(data, dict) else [0, 0]
            return float(offset[0]), float(offset[1])
        except Exception:
            return 0.0, 0.0

    def _route_map_coordinate_override(self, map_id: str) -> Optional[dict]:
        configured = self.project_config.app.get("route_map_coordinate_overrides")
        if not configured:
            return None
        path = resolve_config_path(self.project_config.root_dir, str(configured))
        try:
            with path.open("r", encoding="utf-8-sig") as f:
                data = json.load(f)
        except Exception:
            return None
        maps = data.get("maps") if isinstance(data, dict) else None
        item = maps.get(map_id) if isinstance(maps, dict) else None
        return item if isinstance(item, dict) else None

    def _map_clean_template_point_to_route(
        self,
        point: tuple[float, float],
        *,
        map_id: str,
        locate_size: tuple[int, int],
        route_size: tuple[int, int],
    ) -> tuple[float, float]:
        locate_w, locate_h = locate_size
        route_w, route_h = route_size
        override = self._route_map_coordinate_override(map_id)
        affine_matrix = self._new_layout_route_affine_matrix(map_id, route_size)
        if affine_matrix is not None:
            rx = float(affine_matrix[0, 0] * point[0] + affine_matrix[0, 1] * point[1] + affine_matrix[0, 2])
            ry = float(affine_matrix[1, 0] * point[0] + affine_matrix[1, 1] * point[1] + affine_matrix[1, 2])
            return min(max(rx, 0.0), float(route_w - 1)), min(max(ry, 0.0), float(route_h - 1))
        if override is not None:
            mode = str(override.get("mode", "")).strip().lower()
            crop_box = override.get("crop_box")
            if mode == "crop_box" and isinstance(crop_box, list) and len(crop_box) >= 4:
                x0, y0, crop_w, crop_h = [float(v) for v in crop_box[:4]]
                if crop_w > 0 and crop_h > 0:
                    rx = (point[0] - x0) * route_w / crop_w
                    ry = (point[1] - y0) * route_h / crop_h
                    return min(max(rx, 0.0), float(route_w - 1)), min(max(ry, 0.0), float(route_h - 1))

        mode = str(self.project_config.app.get("route_map_coordinate_mode", "scale_to_route")).strip().lower()
        if mode == "direct":
            return point
        return point[0] * route_w / locate_w, point[1] * route_h / locate_h

    @staticmethod
    def _semantic_cv_players(result_data: dict) -> list[tuple[str, tuple[float, float], tuple[int, int, int]]]:
        players: list[tuple[str, tuple[float, float], tuple[int, int, int]]] = []
        raw_players = result_data.get("players") if isinstance(result_data, dict) else None
        if isinstance(raw_players, list):
            for item in raw_players:
                if not isinstance(item, dict):
                    continue
                point = item.get("template")
                if not isinstance(point, list) or len(point) < 2:
                    continue
                try:
                    player_id = str(item.get("player_id", "?"))
                    color_raw = item.get("color_bgr", [255, 255, 255])
                    color = tuple(int(max(0, min(255, value))) for value in color_raw[:3])
                    players.append((player_id, (float(point[0]), float(point[1])), color))
                except (TypeError, ValueError):
                    continue
        if players:
            return players
        player_full = result_data.get("player_position_in_template") if isinstance(result_data, dict) else None
        if isinstance(player_full, list) and len(player_full) >= 2:
            return [("1", (float(player_full[0]), float(player_full[1])), (0, 255, 255))]
        return []

    @staticmethod
    def _draw_semantic_cv_player(image: np.ndarray, point: tuple[float, float], player_id: str, color: tuple[int, int, int]) -> None:
        x, y = int(round(point[0])), int(round(point[1]))
        cv2.circle(image, (x, y), 10, color, -1, cv2.LINE_AA)
        cv2.circle(image, (x, y), 15, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(image, f"P{player_id}", (x + 14, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)

    def _render_semantic_cv_route_map(
        self,
        *,
        map_id: str,
        floor_suffix: str,
        result_data: dict,
        processed_dir: Path,
        filtered_players: dict[str, tuple[tuple[float, float], str, tuple[int, int, int]]],
        output_path: Path,
    ) -> Optional[tuple[np.ndarray, str]]:
        route_path = self._resolve_route_template_path(map_id)
        processed_template_path = processed_dir / map_id / "image.png"
        if route_path is None or not processed_template_path.exists():
            return None
        route_image = imread_unicode(route_path)
        locate_image = imread_unicode(processed_template_path)
        if route_image is None or locate_image is None:
            return None
        locate_h, locate_w = locate_image.shape[:2]
        route_h, route_w = route_image.shape[:2]
        if locate_w <= 0 or locate_h <= 0 or route_w <= 0 or route_h <= 0:
            return None

        def map_point(point: tuple[float, float]) -> tuple[float, float]:
            return self._map_clean_template_point_to_route(
                point,
                map_id=map_id,
                locate_size=(locate_w, locate_h),
                route_size=(route_w, route_h),
            )

        out = route_image.copy()
        label_parts = [map_id]
        players_to_render = [
            (player_id, point, color)
            for player_id, (point, estimate_floor, color) in filtered_players.items()
            if estimate_floor == floor_suffix
        ]
        if not filtered_players:
            players_to_render = self._semantic_cv_players(result_data)
        for player_id, template_point, color in players_to_render:
            rx, ry = map_point(template_point)
            self._draw_semantic_cv_player(out, (rx, ry), player_id, color)
            label_parts.append(f"P{player_id}=({rx:.1f},{ry:.1f})")
        imwrite_unicode(output_path, out)
        return out, "  ".join(label_parts)

    def _render_semantic_cv_clean_template_map(
        self,
        *,
        map_id: str,
        floor_suffix: str,
        result_data: dict,
        processed_dir: Path,
        filtered_players: dict[str, tuple[tuple[float, float], str, tuple[int, int, int]]],
        output_path: Path,
    ) -> Optional[np.ndarray]:
        locate_path = resolve_floor_template_path(self.project_config.app, map_id, floor_suffix)
        if locate_path is None:
            return None
        template_image = imread_unicode(locate_path)
        if template_image is None:
            return None
        out = template_image.copy()
        players_to_render = [
            (player_id, point, color)
            for player_id, (point, estimate_floor, color) in filtered_players.items()
            if estimate_floor == floor_suffix
        ]
        if not filtered_players:
            players_to_render = self._semantic_cv_players(result_data)
        for player_id, template_point, color in players_to_render:
            self._draw_semantic_cv_player(out, template_point, player_id, color)
        imwrite_unicode(output_path, out)
        return out

    def _make_semantic_cv_display_sheet(
        self,
        route_image: np.ndarray,
        template_image: np.ndarray,
        *,
        route_title: str,
        template_title: str,
    ) -> np.ndarray:
        def fit_panel(image: np.ndarray, title: str, size: tuple[int, int]) -> np.ndarray:
            target_w, target_h = size
            title_h = 30
            panel = np.full((target_h, target_w, 3), (5, 7, 10), dtype=np.uint8)
            cv2.rectangle(panel, (0, 0), (target_w, title_h), (10, 14, 20), -1)
            cv2.putText(panel, title[:52], (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)
            h, w = image.shape[:2]
            scale = min(target_w / max(1, w), (target_h - title_h) / max(1, h))
            resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            y = title_h + (target_h - title_h - resized.shape[0]) // 2
            x = (target_w - resized.shape[1]) // 2
            panel[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
            return panel

        route_h, route_w = route_image.shape[:2]
        template_h, template_w = template_image.shape[:2]
        panel_w = max(route_w, template_w)
        route_panel_h = max(1, int(route_h * panel_w / max(1, route_w)))
        template_panel_h = max(1, int(template_h * panel_w / max(1, template_w)))
        max_total_h = 1800
        total_h = route_panel_h + template_panel_h
        if total_h > max_total_h:
            shrink = max_total_h / total_h
            panel_w = max(320, int(panel_w * shrink))
            route_panel_h = max(1, int(route_panel_h * shrink))
            template_panel_h = max(1, int(template_panel_h * shrink))
        return np.vstack(
            [
                fit_panel(route_image, route_title, (panel_w, route_panel_h)),
                fit_panel(template_image, template_title, (panel_w, template_panel_h)),
            ]
        )

    def _semantic_cv_particle_filter_class(self, localizer_root: Path):
        module_path = localizer_root / "src" / "particle_filter.py"
        if not module_path.exists():
            raise RuntimeError(f"找不到粒子滤波模块：{module_path}")
        module_name = "_game_map_localizer_particle_filter"
        if module_name in sys.modules:
            return getattr(sys.modules[module_name], "ParticleFilterLocalizer")
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"无法加载粒子滤波模块：{module_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return getattr(module, "ParticleFilterLocalizer")

    def _semantic_cv_walkable_mask(self, processed_dir: Path, floor_map_id: str) -> Optional[np.ndarray]:
        mode = str(self.project_config.app.get("semantic_cv_pf_walkable_mask", "map_mask")).strip().lower()
        floor_dir = processed_dir / floor_map_id
        if mode in {"", "none", "off", "disabled"}:
            return None
        if mode in {"corridor_room", "corridor+room", "corridor_and_room"}:
            masks: list[np.ndarray] = []
            for name in ("corridor_mask.png", "room_mask.png"):
                image = imread_unicode(floor_dir / name)
                if image is None:
                    continue
                if image.ndim == 3:
                    image = image.max(axis=2)
                masks.append(image > 0)
            if not masks:
                return None
            combined = np.logical_or.reduce(masks)
            return combined.astype(np.uint8) * 255
        filename = mode if mode.endswith((".png", ".jpg", ".jpeg")) else f"{mode}.png"
        image = imread_unicode(floor_dir / filename)
        if image is not None:
            return image
        return imread_unicode(floor_dir / "map_mask.png")

    def _configure_semantic_cv_pf_walkable_masks(self, processed_dir: Path, map_id: str) -> None:
        if self._semantic_cv_pf is None:
            return
        enabled = bool(self.project_config.app.get("semantic_cv_pf_walkable_constraint_enabled", True))
        base = base_map_id_from_alignment(map_id)
        try:
            self._semantic_cv_pf.set_walkable_constraint_options(
                local_radius=float(self.project_config.app.get("semantic_cv_pf_walkable_local_radius", 70.0)),
                attempts=int(self.project_config.app.get("semantic_cv_pf_walkable_attempts", 12)),
                step_size=float(self.project_config.app.get("semantic_cv_pf_walkable_step_size", 3.0)),
                turn_attempts=int(self.project_config.app.get("semantic_cv_pf_walkable_turn_attempts", 18)),
                liveliness=float(self.project_config.app.get("semantic_cv_pf_walkable_liveliness", 2.4)),
                lookahead_steps=int(self.project_config.app.get("semantic_cv_pf_walkable_lookahead_steps", 6)),
                direction_jitter_degrees=float(self.project_config.app.get("semantic_cv_pf_walkable_direction_jitter_degrees", 8.0)),
                radius_tolerance=float(self.project_config.app.get("semantic_cv_pf_walkable_radius_tolerance", 12.0)),
                radius_weight=float(self.project_config.app.get("semantic_cv_pf_walkable_radius_weight", 2.5)),
            )
        except AttributeError:
            return
        for floor_suffix in ("1st", "2nd"):
            floor_map_id = self._floor_map_id(base, floor_suffix)
            mask = self._semantic_cv_walkable_mask(processed_dir, floor_map_id) if enabled else None
            try:
                self._semantic_cv_pf.set_walkable_mask(mask, floor=floor_suffix)
            except AttributeError:
                return

    def _semantic_cv_candidate_observations(
        self,
        result_data: dict,
        *,
        top_n: Optional[int] = None,
        score_power: Optional[float] = None,
    ) -> list[tuple[float, float, float, float]]:
        player_roi = result_data.get("player_roi")
        if not isinstance(player_roi, list) or len(player_roi) < 2:
            return []
        if top_n is None:
            top_n = int(self.project_config.app.get("semantic_cv_pf_top_n_observations", 1))
        if score_power is None:
            score_power = float(self.project_config.app.get("semantic_cv_pf_score_power", 10.0))
        candidates = result_data.get("top_k_candidates")
        if not isinstance(candidates, list):
            return []
        sorted_candidates = sorted(candidates, key=lambda item: float(item.get("score") or 0.0), reverse=True)
        observations: list[tuple[float, float, float, float]] = []
        for item in sorted_candidates[: max(1, top_n)]:
            top_left = item.get("top_left")
            scale = item.get("scale")
            score = item.get("score")
            if not isinstance(top_left, list) or len(top_left) < 2 or scale is None or score is None:
                continue
            x = float(top_left[0]) + float(player_roi[0]) * float(scale)
            y = float(top_left[1]) + float(player_roi[1]) * float(scale)
            observations.append((x, y, float(scale), float(score) ** score_power))
        return observations

    def _semantic_cv_first_second_floor_transition_support(self, map_id: str) -> list[dict]:
        if self._semantic_cv_pf is None or not getattr(self._semantic_cv_pf, "initialized", False):
            return []
        particles = getattr(self._semantic_cv_pf, "particles", None)
        if particles is None:
            return []
        try:
            particles_array = np.asarray(particles, dtype=np.float64)
        except Exception:
            return []
        if particles_array.ndim != 2 or particles_array.shape[1] < 5 or particles_array.shape[0] == 0:
            return []
        transitions = self._semantic_cv_floor_transitions(map_id)
        if not transitions:
            return []
        app = self.project_config.app
        radius = max(1.0, float(app.get("semantic_cv_pf_first_second_floor_particle_radius", 90.0)))
        radius2 = radius * radius
        min_weight = max(0.0, float(app.get("semantic_cv_pf_first_second_floor_min_particle_weight", 0.002)))
        supports: list[dict] = []
        second_mask = particles_array[:, 4] == 1.0
        weights = particles_array[:, 3]
        for item in transitions:
            second = item.get("2nd") or item.get("second") or item.get("to")
            if not isinstance(second, list) or len(second) < 2:
                continue
            if not isinstance(second[0], (int, float)) or not isinstance(second[1], (int, float)):
                continue
            dx = particles_array[:, 0] - float(second[0])
            dy = particles_array[:, 1] - float(second[1])
            near = second_mask & ((dx * dx + dy * dy) <= radius2)
            support_weight = float(weights[near].sum()) if bool(near.any()) else 0.0
            if support_weight < min_weight:
                continue
            supports.append(
                {
                    "point": (float(second[0]), float(second[1])),
                    "weight": support_weight,
                    "count": int(near.sum()),
                }
            )
        return supports

    def _semantic_cv_apply_first_second_floor_prior(
        self,
        observations: list[tuple[float, float, float, float]],
        *,
        map_id: str,
        result_data: dict,
    ) -> list[tuple[float, float, float, float]]:
        if not observations or not bool(self.project_config.app.get("semantic_cv_pf_first_second_floor_prior_enabled", True)):
            return observations
        supports = self._semantic_cv_first_second_floor_transition_support(map_id)
        if not supports:
            result_data["first_second_floor_transition_prior"] = {
                "enabled": True,
                "applied": False,
                "reason": "no_second_floor_transition_particle_support",
            }
            return observations
        app = self.project_config.app
        radius = max(1.0, float(app.get("semantic_cv_pf_first_second_floor_prior_radius", 180.0)))
        strength = max(0.0, float(app.get("semantic_cv_pf_first_second_floor_prior_strength", 8.0)))
        support_ref = max(1e-6, float(app.get("semantic_cv_pf_first_second_floor_particle_support_ref", 0.03)))
        adjusted: list[tuple[float, float, float, float]] = []
        debug_items: list[dict] = []
        for x, y, scale, weight in observations:
            best_prior = 0.0
            best_support: Optional[dict] = None
            for support in supports:
                sx, sy = support["point"]
                dist = float(np.hypot(float(x) - sx, float(y) - sy))
                proximity = float(np.exp(-(dist * dist) / (2.0 * radius * radius)))
                support_factor = min(1.0, float(support["weight"]) / support_ref)
                prior = proximity * support_factor
                if prior > best_prior:
                    best_prior = prior
                    best_support = support
            multiplier = 1.0 + strength * best_prior
            adjusted_weight = float(weight) * multiplier
            adjusted.append((float(x), float(y), float(scale), adjusted_weight))
            debug_items.append(
                {
                    "point": [float(x), float(y)],
                    "scale": float(scale),
                    "base_weight": float(weight),
                    "adjusted_weight": adjusted_weight,
                    "multiplier": multiplier,
                    "prior": best_prior,
                    "support": {
                        "point": list(best_support["point"]),
                        "weight": float(best_support["weight"]),
                        "count": int(best_support["count"]),
                    }
                    if best_support is not None
                    else None,
                }
            )
        result_data["first_second_floor_transition_prior"] = {
            "enabled": True,
            "applied": True,
            "radius": radius,
            "strength": strength,
            "support_ref": support_ref,
            "supports": [
                {"point": list(item["point"]), "weight": float(item["weight"]), "count": int(item["count"])}
                for item in supports
            ],
            "observations": debug_items,
        }
        return adjusted

    def _semantic_cv_side_door_entry_points(self, map_id: str) -> list[list[float]]:
        configured = self.project_config.app.get("side_door_entry_points_path", "config/side_door_entry_points.json")
        path = resolve_config_path(self.project_config.root_dir, str(configured))
        if not path.exists():
            return []
        try:
            with path.open("r", encoding="utf-8-sig") as f:
                data = json.load(f)
        except Exception:
            LOGGER.debug("failed to load side-door entry points: %s", path, exc_info=True)
            return []
        if not isinstance(data, dict):
            return []
        maps = data.get("maps")
        base = base_map_id_from_alignment(map_id)
        value = maps.get(base) if isinstance(maps, dict) else data.get(base)
        if not isinstance(value, list):
            return []
        points: list[list[float]] = []
        for item in value:
            if (
                isinstance(item, list)
                and len(item) >= 2
                and isinstance(item[0], (int, float))
                and isinstance(item[1], (int, float))
            ):
                points.append([float(item[0]), float(item[1])])
        return points

    def _semantic_cv_floor_transitions(self, map_id: str) -> list[dict]:
        configured = self.project_config.app.get("floor_transition_links_path", "config/floor_transition_links.json")
        path = resolve_config_path(self.project_config.root_dir, str(configured))
        if not path.exists():
            return []
        try:
            with path.open("r", encoding="utf-8-sig") as f:
                data = json.load(f)
        except Exception:
            LOGGER.debug("failed to load floor transition links: %s", path, exc_info=True)
            return []
        base = base_map_id_from_alignment(map_id)
        if not isinstance(data, dict):
            return []
        maps = data.get("maps")
        if isinstance(maps, dict):
            value = maps.get(base) or maps.get(map_id)
        else:
            value = data.get(base) or data.get(map_id)
        return value if isinstance(value, list) else []

    def _semantic_cv_apply_floor_transitions(self, map_id: str, *, probability: Optional[float] = None) -> None:
        if self._semantic_cv_pf is None or not bool(self.project_config.app.get("semantic_cv_pf_floor_transitions_enabled", True)):
            return
        transitions = self._semantic_cv_floor_transitions(map_id)
        if not transitions:
            return
        try:
            self._semantic_cv_pf.diffuse_via_transitions(
                transitions,
                probability=float(self.project_config.app.get("semantic_cv_pf_floor_transition_probability", 0.12) if probability is None else probability),
                radius=float(self.project_config.app.get("semantic_cv_pf_floor_transition_radius", 55.0)),
                noise=float(self.project_config.app.get("semantic_cv_pf_floor_transition_noise", 18.0)),
            )
        except AttributeError:
            return

    def _save_semantic_cv_particle_debug(
        self,
        *,
        call_dir: Path,
        map_id: str,
        floor_suffix: str,
        processed_dir: Path,
        result_data: dict,
        estimate_point: Optional[tuple[float, float]],
        phase: str = "after_observation",
    ) -> None:
        try:
            self._save_semantic_cv_particle_debug_impl(
                call_dir=call_dir,
                map_id=map_id,
                floor_suffix=floor_suffix,
                processed_dir=processed_dir,
                result_data=result_data,
                estimate_point=estimate_point,
                phase=phase,
            )
        except (OSError, cv2.error) as exc:
            LOGGER.warning("Particle-filter debug output skipped: %s", exc)

    def _save_semantic_cv_particle_debug_impl(
        self,
        *,
        call_dir: Path,
        map_id: str,
        floor_suffix: str,
        processed_dir: Path,
        result_data: dict,
        estimate_point: Optional[tuple[float, float]],
        phase: str = "after_observation",
    ) -> None:
        if self._semantic_cv_pf is None or not getattr(self._semantic_cv_pf, "initialized", False):
            return
        particles = getattr(self._semantic_cv_pf, "particles", None)
        if particles is None:
            return
        try:
            particles_array = np.asarray(particles, dtype=np.float64)
        except Exception:
            return
        if particles_array.ndim != 2 or particles_array.shape[1] < 4 or particles_array.shape[0] == 0:
            return
        debug_dir = ensure_dir(call_dir / "particle_filter_debug")
        safe_phase = re.sub(r"[^a-zA-Z0-9_]+", "_", str(phase).strip() or "after_observation")
        np.save(debug_dir / f"particles_{safe_phase}.npy", particles_array)
        if safe_phase == "after_observation":
            np.save(debug_dir / "particles.npy", particles_array)

        floor_counts: dict[str, int] = {}
        floor_weight_sums: dict[str, float] = {}
        for code, name in ((0.0, "1st"), (1.0, "2nd")):
            mask = particles_array[:, 4] == code if particles_array.shape[1] >= 5 else np.ones(len(particles_array), dtype=bool)
            floor_counts[name] = int(mask.sum())
            floor_weight_sums[name] = float(particles_array[mask, 3].sum()) if mask.any() else 0.0

        motion_accum = self._semantic_cv_pf_motion_accum
        summary = {
            "phase": safe_phase,
            "map_id": map_id,
            "active_floor": floor_suffix,
            "estimate_floor": self._semantic_cv_pf_estimate_floor,
            "estimate_point": list(estimate_point) if estimate_point is not None else None,
            "wasd_motion_accum": [float(motion_accum[0]), float(motion_accum[1])],
            "wasd_motion_radius_accum": float(self._semantic_cv_pf_motion_radius_accum),
            "wasd_motion_radius_max": float(self._semantic_cv_pf_motion_radius_max),
            "wasd_motion_seconds": float(self._semantic_cv_pf_motion_seconds),
            "wasd_last_direction": [float(self._semantic_cv_pf_motion_hint[0]), float(self._semantic_cv_pf_motion_hint[1])],
            "floor_counts": floor_counts,
            "floor_weight_sums": floor_weight_sums,
            "particle_count": int(particles_array.shape[0]),
        }
        (debug_dir / f"summary_{safe_phase}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        if safe_phase == "after_observation":
            (debug_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        cloud = self._render_semantic_cv_particle_cloud(map_id, processed_dir, particles_array, result_data, estimate_point)
        if cloud is not None:
            imwrite_unicode(debug_dir / f"particle_cloud_{safe_phase}.png", cloud)
            if safe_phase == "after_observation":
                imwrite_unicode(debug_dir / "particle_cloud.png", cloud)

    def _render_semantic_cv_particle_cloud(
        self,
        map_id: str,
        processed_dir: Path,
        particles: np.ndarray,
        result_data: dict,
        estimate_point: Optional[tuple[float, float]],
    ) -> Optional[np.ndarray]:
        base = base_map_id_from_alignment(map_id)
        panels: list[np.ndarray] = []
        max_particles = int(self.project_config.app.get("semantic_cv_pf_debug_max_particles", 500))
        for floor_suffix in ("1st", "2nd"):
            floor_map_id = self._floor_map_id(base, floor_suffix)
            image = load_floor_template(self.project_config.app, base, floor_suffix)
            if image is None:
                processed_path = processed_dir / floor_map_id / "image.png"
                image = imread_unicode(processed_path)
            if image is None:
                continue
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            out = image.copy()
            floor_code = 1.0 if floor_suffix == "2nd" else 0.0
            floor_particles = particles[particles[:, 4] == floor_code] if particles.shape[1] >= 5 else particles
            if len(floor_particles):
                weights = floor_particles[:, 3]
                keep_count = min(max_particles, len(floor_particles))
                keep = np.argsort(weights)[-keep_count:]
                max_weight = max(float(weights[keep].max()), 1e-12)
                for idx in keep:
                    x = int(round(float(floor_particles[idx, 0])))
                    y = int(round(float(floor_particles[idx, 1])))
                    if x < 0 or y < 0 or x >= out.shape[1] or y >= out.shape[0]:
                        continue
                    intensity = int(80 + 175 * min(1.0, float(floor_particles[idx, 3]) / max_weight))
                    color = (255, intensity, 40) if floor_suffix == "1st" else (40, intensity, 255)
                    cv2.circle(out, (x, y), 2, color, -1, cv2.LINE_AA)
            player_full = result_data.get("player_position_in_template") if floor_suffix == ("2nd" if map_id.endswith("_2nd") else "1st") else None
            if isinstance(player_full, list) and len(player_full) >= 2:
                cv2.circle(out, (int(round(float(player_full[0]))), int(round(float(player_full[1])))), 10, (0, 255, 255), 2, cv2.LINE_AA)
            if estimate_point is not None and floor_suffix == self._semantic_cv_pf_estimate_floor:
                cv2.circle(out, (int(round(estimate_point[0])), int(round(estimate_point[1]))), 12, (255, 255, 0), 2, cv2.LINE_AA)
                cv2.circle(out, (int(round(estimate_point[0])), int(round(estimate_point[1]))), 3, (255, 255, 0), -1, cv2.LINE_AA)
            cv2.rectangle(out, (0, 0), (min(out.shape[1] - 1, 460), 32), (0, 0, 0), -1)
            cv2.putText(
                out,
                f"{floor_map_id} particles={len(floor_particles)}",
                (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            panels.append(out)
        if not panels:
            return None
        target_h = max(panel.shape[0] for panel in panels)
        normalized = []
        for panel in panels:
            if panel.shape[0] == target_h:
                normalized.append(panel)
                continue
            w = int(round(panel.shape[1] * target_h / max(1, panel.shape[0])))
            normalized.append(cv2.resize(panel, (w, target_h), interpolation=cv2.INTER_AREA))
        return np.hstack(normalized) if len(normalized) > 1 else normalized[0]

    def _diffuse_player_filter_transitions(self, particle_filter: Any, map_id: Optional[str]) -> None:
        if not map_id or not bool(self.project_config.app.get("semantic_cv_pf_floor_transitions_enabled", True)):
            return
        transitions = self._semantic_cv_floor_transitions(map_id)
        if not transitions:
            return
        particle_filter.diffuse_via_transitions(
            transitions,
            probability=float(self.project_config.app.get("semantic_cv_pf_floor_transition_probability", 0.5)),
            radius=float(self.project_config.app.get("semantic_cv_pf_floor_transition_radius", 45.0)),
            noise=float(self.project_config.app.get("semantic_cv_pf_floor_transition_noise", 16.0)),
        )

    def _update_semantic_cv_player_filters(
        self,
        *,
        localizer_root: Path,
        map_id: str,
        floor_suffix: str,
        result_data: dict,
    ) -> dict[str, tuple[tuple[float, float], str, tuple[int, int, int]]]:
        if not bool(self.project_config.app.get("semantic_cv_enable_particle_filter", False)):
            self._semantic_cv_player_pfs.clear()
            self._semantic_cv_player_pf_updated_at.clear()
            self._semantic_cv_player_pf_key = None
            return {}
        players = self._semantic_cv_players(result_data)
        if not players:
            return {}
        app = self.project_config.app
        filter_key = base_map_id_from_alignment(map_id)
        if self._semantic_cv_player_pf_key != filter_key:
            self._semantic_cv_player_pfs.clear()
            self._semantic_cv_player_pf_updated_at.clear()
            self._semantic_cv_player_pf_key = filter_key
        particle_filter_class = self._semantic_cv_particle_filter_class(localizer_root)
        now = time.monotonic()
        estimates: dict[str, tuple[tuple[float, float], str, tuple[int, int, int]]] = {}
        debug_players: dict[str, dict[str, object]] = {}
        for player_id, point, color in players:
            particle_filter = self._semantic_cv_player_pfs.get(player_id)
            if particle_filter is None:
                particle_filter = particle_filter_class(
                    count=int(app.get("semantic_cv_pf_particle_count", 1600)),
                    motion_noise=float(app.get("semantic_cv_pf_motion_noise", 45.0)),
                    scale_noise=float(app.get("semantic_cv_pf_scale_noise", 0.0005)),
                    observation_noise=float(app.get("semantic_cv_pf_observation_noise", 10.0)),
                )
                self._semantic_cv_player_pfs[player_id] = particle_filter
            if getattr(particle_filter, "initialized", False):
                previous = self._semantic_cv_player_pf_updated_at.get(player_id, now)
                dt = max(0.1, min(float(app.get("semantic_cv_pf_max_predict_dt", 2.0)), now - previous))
                # No walkable-mask or channel-candidate restriction: this is plain circular diffusion.
                particle_filter.predict_without_observation(dt)
                self._diffuse_player_filter_transitions(particle_filter, filter_key)
                particle_filter.update_by_observation(
                    point[0], point[1], confidence=max(0.15, float(app.get("semantic_cv_pf_confidence_bias", 0.5))), floor=floor_suffix
                )
            else:
                particle_filter.reset(
                    point[0],
                    point[1],
                    spread=float(app.get("semantic_cv_pf_init_spread", 14.0)),
                    floor=floor_suffix,
                )
            self._semantic_cv_player_pf_updated_at[player_id] = now
            estimate = particle_filter.estimate()
            if estimate is None:
                continue
            estimates[player_id] = ((float(estimate.x), float(estimate.y)), str(estimate.floor), color)
            debug_players[player_id] = {
                "point": [float(estimate.x), float(estimate.y)],
                "floor": str(estimate.floor),
                "particle_count": int(getattr(particle_filter, "count", 0)),
            }
        result_data["player_particle_filters"] = {
            "enabled": True,
            "mode": "independent_circular_velocity_diffusion",
            "walkable_constraint": False,
            "transition_probability": float(app.get("semantic_cv_pf_floor_transition_probability", 0.5)),
            "players": debug_players,
        }
        return estimates

    def _update_semantic_cv_particle_filter(
        self,
        *,
        localizer_root: Path,
        map_id: str,
        floor_suffix: str,
        call_dir: Path,
        processed_dir: Path,
        result_data: dict,
    ) -> Optional[tuple[float, float]]:
        if not bool(self.project_config.app.get("semantic_cv_enable_particle_filter", True)):
            self._semantic_cv_pf = None
            self._semantic_cv_pf_key = None
            self._semantic_cv_pf_updated_at = None
            return None
        app = self.project_config.app
        first_second_floor_location = (
            floor_suffix == "2nd"
            and self._semantic_cv_pf is not None
            and getattr(self._semantic_cv_pf, "initialized", False)
            and self._semantic_cv_pf_estimate_floor != "2nd"
        )
        observation_top_n = None
        if first_second_floor_location:
            observation_top_n = int(app.get("semantic_cv_pf_first_second_floor_top_n_observations", 6))
        observations = self._semantic_cv_candidate_observations(result_data, top_n=observation_top_n)
        if not observations:
            return None
        pf_key = base_map_id_from_alignment(map_id)
        pf_class = self._semantic_cv_particle_filter_class(localizer_root)
        if self._semantic_cv_pf is None or self._semantic_cv_pf_key != pf_key:
            self._semantic_cv_pf = pf_class(
                count=int(app.get("semantic_cv_pf_particle_count", 1600)),
                motion_noise=float(app.get("semantic_cv_pf_motion_noise", 45.0)),
                scale_noise=float(app.get("semantic_cv_pf_scale_noise", 0.0005)),
                observation_noise=float(app.get("semantic_cv_pf_observation_noise", 10.0)),
            )
            self._semantic_cv_pf_key = pf_key
            self._semantic_cv_pf_updated_at = None
            self._semantic_cv_pf_last_motion_at = None
        self._configure_semantic_cv_pf_walkable_masks(processed_dir, map_id)

        now = time.monotonic()
        if getattr(self._semantic_cv_pf, "initialized", False):
            dt = 1.0 if self._semantic_cv_pf_updated_at is None else max(0.1, now - self._semantic_cv_pf_updated_at)
            relocalize_dt = float(app.get("semantic_cv_pf_relocalize_dt", 3.0))
            max_predict_dt = float(app.get("semantic_cv_pf_max_predict_dt", 2.0))
            predict_dt = dt if max_predict_dt <= 0 else min(dt, max_predict_dt)
            if relocalize_dt > 0 and dt >= relocalize_dt:
                self._semantic_cv_pf.relocalize(observations, floor=floor_suffix)
            else:
                self._semantic_cv_pf.predict_without_observation(predict_dt, floor=floor_suffix)
            transition_probability = None
            if first_second_floor_location:
                transition_probability = float(app.get("semantic_cv_pf_first_second_floor_transition_probability", 0.5))
                result_data["first_second_floor_pre_observation_transition_probability"] = transition_probability
            self._semantic_cv_apply_floor_transitions(map_id, probability=transition_probability)
        if not getattr(self._semantic_cv_pf, "initialized", False):
            x, y, scale, _score = observations[0]
            self._semantic_cv_pf.reset(x, y, scale, spread=float(app.get("semantic_cv_pf_init_spread", 14.0)), floor=floor_suffix)

        before_estimate = self._semantic_cv_pf.estimate()
        before_point: Optional[tuple[float, float]] = None
        if before_estimate is not None:
            self._semantic_cv_pf_estimate_floor = str(getattr(before_estimate, "floor", floor_suffix))
            if self._semantic_cv_pf_estimate_floor == floor_suffix:
                before_point = (float(before_estimate.x), float(before_estimate.y))
        self._save_semantic_cv_particle_debug(
            call_dir=call_dir,
            map_id=map_id,
            floor_suffix=floor_suffix,
            processed_dir=processed_dir,
            result_data=result_data,
            estimate_point=before_point,
            phase="before_observation",
        )

        if first_second_floor_location:
            observations = self._semantic_cv_apply_first_second_floor_prior(
                observations,
                map_id=map_id,
                result_data=result_data,
            )

        confidence = max(
            0.15,
            float(result_data.get("confidence") or 0.0) + float(app.get("semantic_cv_pf_confidence_bias", 2.0)),
        )
        try:
            self._semantic_cv_pf.inject_observations(
                observations,
                floor=floor_suffix,
                fraction=float(app.get("semantic_cv_pf_observation_injection_fraction", 0.04)),
                spread=float(app.get("semantic_cv_pf_observation_injection_spread", app.get("semantic_cv_pf_init_spread", 14.0))),
            )
        except AttributeError:
            pass
        self._semantic_cv_pf.update_by_observations(observations, confidence=confidence, floor=floor_suffix)
        self._semantic_cv_apply_floor_transitions(map_id)
        self._semantic_cv_pf_updated_at = now
        estimate = self._semantic_cv_pf.estimate()
        if estimate is None:
            return None
        self._semantic_cv_pf_estimate_floor = str(getattr(estimate, "floor", floor_suffix))
        if self._semantic_cv_pf_estimate_floor != floor_suffix:
            return None
        return float(estimate.x), float(estimate.y)

    def _remember_realtime_localization_anchor(
        self,
        *,
        map_id: str,
        floor_suffix: str,
        result_data: dict,
    ) -> None:
        """Keep the first confident pose for each map/floor as a soft anchor."""

        if map_id in self._realtime_localization_anchors:
            return
        if bool(result_data.get("low_confidence", False)):
            LOGGER.info("not saving low-confidence realtime anchor for %s", map_id)
            return
        geometry = self._last_alignment_geometry
        if geometry is None:
            LOGGER.warning("not saving realtime anchor for %s: capture geometry missing", map_id)
            return
        try:
            anchor = RealtimeLocalizationAnchor.from_localizer_result(
                map_id=map_id,
                floor=floor_suffix,
                result=result_data,
                geometry=geometry,
                captured_at=time.time(),
            )
        except (TypeError, ValueError) as exc:
            LOGGER.warning("not saving realtime anchor for %s: %s", map_id, exc)
            return
        self._store_realtime_localization_anchor(anchor)

    def _remember_structure_registration_anchor(
        self,
        *,
        result: StructureRegistrationResult,
        floor_suffix: str,
    ) -> None:
        map_id = self._semantic_cv_map_id(floor_suffix)
        if map_id in self._realtime_localization_anchors or result.transform.is_ambiguous:
            return
        geometry = self._last_alignment_geometry
        if geometry is None:
            return
        anchor = RealtimeLocalizationAnchor.from_structure_result(
            map_id=map_id,
            floor=floor_suffix,
            result=result,
            geometry=geometry,
            captured_at=time.time(),
        )
        self._store_realtime_localization_anchor(anchor)

    def _store_realtime_localization_anchor(
        self,
        anchor: RealtimeLocalizationAnchor,
    ) -> None:
        map_id = anchor.map_id
        self._realtime_localization_anchors[map_id] = anchor
        anchor_dir = ensure_dir(
            self.project_config.root_dir / "assets" / "debug" / "realtime_anchor"
        )
        (anchor_dir / f"{map_id}.json").write_text(
            json.dumps(anchor.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        LOGGER.info(
            "saved realtime anchor map=%s floor=%s full_position=(%.1f, %.1f) "
            "scale=%.4f confidence=%.4f",
            map_id,
            floor_suffix,
            anchor.template_position[0],
            anchor.template_position[1],
            anchor.scale,
            anchor.confidence,
        )

    def _capture_and_run_semantic_cv_location(self, floor_suffix: str) -> None:
        map_id = self._semantic_cv_map_id(floor_suffix)
        _capture, alignment_roi = self._capture_alignment_roi(f"{floor_suffix} CV定位截图成功")
        localizer_root = self._semantic_cv_project_root()
        if not localizer_root.exists():
            raise RuntimeError(f"找不到 CV 定位工程：{localizer_root}")
        processed_dir = localizer_root / str(self.project_config.app.get("semantic_cv_processed_template_dir", "templates_processed"))
        if not (processed_dir / map_id).exists():
            raise RuntimeError(f"缺少 CV 预处理模板：{processed_dir / map_id}，请先预处理该楼层模板")

        debug_root = ensure_dir(self.project_config.root_dir / "assets" / "debug" / "semantic_cv_location")
        ts = timestamp()
        call_dir = ensure_dir(debug_root / f"{ts}_{map_id}")
        image_path = call_dir / "input_roi.png"
        config_path = call_dir / "config_runtime.json"
        imwrite_unicode(image_path, alignment_roi)

        cfg = self._load_semantic_cv_config(localizer_root)
        h, w = alignment_roi.shape[:2]
        cfg["map_roi"] = [0, 0, int(w), int(h)]
        cfg["processed_template_dir"] = str(processed_dir)
        cfg["output_dir"] = str(call_dir)
        cfg["output_dir_direct"] = True
        particle_filter_enabled = bool(self.project_config.app.get("semantic_cv_enable_particle_filter", True))
        first_second_floor_location = (
            floor_suffix == "2nd"
            and self._second_floor_transition_constraint_active
        )
        first_first_floor_location = (
            floor_suffix == "1st"
            and self._first_floor_side_door_constraint_active
        )
        first_floor_side_door_allowed_points: list[list[float]] = []
        if first_first_floor_location and bool(self.project_config.app.get("semantic_cv_first_f1_match_only_side_doors", True)):
            first_floor_side_door_allowed_points = self._semantic_cv_side_door_entry_points(map_id)
            if first_floor_side_door_allowed_points:
                cfg["allowed_player_template_points"] = first_floor_side_door_allowed_points
                cfg["allowed_player_template_radius"] = float(
                    self.project_config.app.get("semantic_cv_first_f1_side_door_match_radius", 110.0)
                )
        first_second_floor_allowed_points: list[list[float]] = []
        if first_second_floor_location and bool(self.project_config.app.get("semantic_cv_first_second_floor_match_only_bound_transitions", True)):
            for item in self._semantic_cv_floor_transitions(map_id):
                second = item.get("2nd") or item.get("second") or item.get("to")
                if (
                    isinstance(second, list)
                    and len(second) >= 2
                    and isinstance(second[0], (int, float))
                    and isinstance(second[1], (int, float))
                ):
                    first_second_floor_allowed_points.append([float(second[0]), float(second[1])])
            if first_second_floor_allowed_points:
                cfg["allowed_player_template_points"] = first_second_floor_allowed_points
                cfg["allowed_player_template_radius"] = float(
                    self.project_config.app.get("semantic_cv_first_second_floor_match_radius", 220.0)
                )
        if first_second_floor_location:
            first_second_floor_top_n = int(self.project_config.app.get("semantic_cv_pf_first_second_floor_top_n_observations", 6))
            cfg["top_k"] = max(int(cfg.get("top_k", 8)), first_second_floor_top_n)
        if "semantic_cv_fixed_scale" in self.project_config.app:
            cfg["fixed_scale"] = float(self.project_config.app.get("semantic_cv_fixed_scale", 0.67))
        else:
            cfg.pop("fixed_scale", None)
            cfg["scale_min"] = float(self.project_config.app.get("semantic_cv_scale_min", 0.60))
            cfg["scale_max"] = float(self.project_config.app.get("semantic_cv_scale_max", 0.70))
            cfg["scale_step"] = float(self.project_config.app.get("semantic_cv_scale_step", 0.01))
        cfg["enable_particle_filter"] = bool(self.project_config.app.get("semantic_cv_enable_particle_filter", True))
        config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

        worker_response = self._run_semantic_cv_worker(localizer_root, config_path, image_path, map_id)
        if worker_response is not None:
            (call_dir / "stdout.txt").write_text(
                json.dumps(worker_response, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            (call_dir / "stderr.txt").write_text("", encoding="utf-8")
        else:
            cmd = self._semantic_cv_command(localizer_root, config_path, image_path, map_id)
            creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            completed = subprocess.run(
                cmd,
                cwd=str(localizer_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=float(self.project_config.app.get("semantic_cv_timeout_seconds", 30)),
                creationflags=creationflags,
            )
            (call_dir / "stdout.txt").write_text(completed.stdout, encoding="utf-8")
            (call_dir / "stderr.txt").write_text(completed.stderr, encoding="utf-8")
            if completed.returncode != 0:
                raise RuntimeError(f"CV定位进程失败，日志：{call_dir / 'stderr.txt'}")

        direct_result_path = call_dir / "result.json"
        result_files = (
            [direct_result_path]
            if direct_result_path.exists()
            else sorted((call_dir / "outputs").glob(f"*_{map_id}/result.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        )
        if not result_files:
            raise RuntimeError(f"CV定位未生成 result.json：{call_dir / 'outputs'}")
        result_path = result_files[0]
        with result_path.open("r", encoding="utf-8-sig") as f:
            result_data = json.load(f)
        self._remember_realtime_localization_anchor(
            map_id=map_id,
            floor_suffix=floor_suffix,
            result_data=result_data,
        )
        if first_first_floor_location:
            result_data["first_f1_side_door_match_constraint"] = {
                "enabled": bool(first_floor_side_door_allowed_points),
                "only_side_doors": bool(self.project_config.app.get("semantic_cv_first_f1_match_only_side_doors", True)),
                "radius": float(self.project_config.app.get("semantic_cv_first_f1_side_door_match_radius", 110.0)),
                "points": first_floor_side_door_allowed_points,
            }
        if first_second_floor_location:
            result_data["first_second_floor_match_constraint"] = {
                "enabled": bool(first_second_floor_allowed_points),
                "only_bound_transitions": bool(
                    self.project_config.app.get("semantic_cv_first_second_floor_match_only_bound_transitions", True)
                ),
                "radius": cfg.get("allowed_player_template_radius"),
                "points": first_second_floor_allowed_points,
            }
        debug_paths = result_data.get("debug_paths") if isinstance(result_data, dict) else {}
        candidate_image = None
        candidate_path = None
        if isinstance(debug_paths, dict):
            candidate_path = debug_paths.get("candidates_on_template")
            if candidate_path:
                candidate_image = imread_unicode(Path(candidate_path))
        if candidate_image is None:
            raise RuntimeError(f"CV定位完成但无法读取结果图：{candidate_path}")

        filtered_players: dict[str, tuple[tuple[float, float], str, tuple[int, int, int]]] = {}
        if particle_filter_enabled:
            filtered_players = self._update_semantic_cv_player_filters(
                localizer_root=localizer_root,
                map_id=map_id,
                floor_suffix=floor_suffix,
                result_data=result_data,
            )
        (call_dir / "result_augmented.json").write_text(json.dumps(result_data, ensure_ascii=False, indent=2), encoding="utf-8")
        self._semantic_cv_pf_motion_accum = (0.0, 0.0)
        self._semantic_cv_pf_motion_radius_accum = 0.0
        self._semantic_cv_pf_motion_radius_max = 0.0
        self._semantic_cv_pf_motion_seconds = 0.0
        route_mapping_calibrated = self._has_route_map_coordinate_calibration(map_id)
        route_render = None
        if route_mapping_calibrated:
            route_render = self._render_semantic_cv_route_map(
                map_id=map_id,
                floor_suffix=floor_suffix,
                result_data=result_data,
                processed_dir=processed_dir,
                filtered_players=filtered_players,
                output_path=call_dir / "route_player_map.png",
            )
        route_only = route_mapping_calibrated and self._is_semantic_cv_route_only_map(map_id)
        clean_template_image = None
        if not route_only:
            clean_template_image = self._render_semantic_cv_clean_template_map(
                map_id=map_id,
                floor_suffix=floor_suffix,
                result_data=result_data,
                processed_dir=processed_dir,
                filtered_players=filtered_players,
                output_path=call_dir / "clean_template_player_map.png",
            )
        display_image = candidate_image
        route_title = ""
        if route_render is not None:
            route_image, route_title = route_render
            if route_only:
                display_image = route_image
                imwrite_unicode(call_dir / "route_only_player_map.png", display_image)
            else:
                display_image = self._make_semantic_cv_display_sheet(
                    route_image,
                    clean_template_image if clean_template_image is not None else candidate_image,
                    route_title="路线图定位",
                    template_title="定位模板玩家位置",
                )
                imwrite_unicode(call_dir / "route_and_template_player_map.png", display_image)
        elif clean_template_image is not None:
            display_image = clean_template_image
            imwrite_unicode(call_dir / "clean_template_only_player_map.png", display_image)

        score = None
        top_candidates = result_data.get("top_k_candidates") if isinstance(result_data, dict) else None
        if isinstance(top_candidates, list) and top_candidates:
            score = top_candidates[0].get("score")
        player_crop = result_data.get("player_position_in_template_crop") if isinstance(result_data, dict) else None
        confidence = result_data.get("confidence") if isinstance(result_data, dict) else None
        self._confirmed_alignment_map_id = self._floor_map_id(map_id, "1st")
        self._pending_alignment_map_id = self._confirmed_alignment_map_id
        self._active_floor_suffix = floor_suffix
        position_text = ""
        if isinstance(player_crop, list) and len(player_crop) >= 2:
            position_text = f" 玩家=({float(player_crop[0]):.1f},{float(player_crop[1]):.1f})"
        if filtered_players:
            position_text += f" PF players={len(filtered_players)}"
        score_text = f" score={float(score):.3f}" if score is not None else ""
        scale_text = ""
        best_scale = result_data.get("best_scale") if isinstance(result_data, dict) else None
        if best_scale is not None:
            scale_text = f" scale={float(best_scale):.3f}"
        conf_text = f" gap={float(confidence):.3f}" if confidence is not None else ""
        self.result_var.set(f"CV定位完成：{map_id}{score_text}{scale_text}{conf_text}")
        self.status_var.set(f"CV定位完成：{map_id}{position_text}；结果：{result_path}")
        self.template_panel.set_image(display_image)
        title_position = route_title if route_title else f"{map_id}{position_text}"
        title_prefix = "路线图玩家位置" if route_mapping_calibrated else "模板图玩家位置"
        footer = self._route_layout_switch_hint() if self._has_multiple_route_layouts() else ""
        self.cheatsheet.show_image(
            display_image,
            title=f"{title_prefix}：{title_position}{score_text}{scale_text}",
            footer=footer,
            compact_footer=True,
        )

    def _capture_and_run_structure_registration(self) -> None:
        if not self._pending_alignment_map_id and self._confirmed_alignment_map_id is None:
            raise RuntimeError("缺少 CNN 已确认地图编号")
        map_id = self._pending_alignment_map_id or self._confirmed_alignment_map_id
        if map_id is None:
            raise RuntimeError("缺少 CNN 已确认地图编号")
        _capture, alignment_roi = self._capture_alignment_roi("结构配准截图成功")
        app = self.project_config.app
        templates_dir = resolve_config_path(
            self.project_config.root_dir,
            str(app.get("structure_registration_templates_dir", r"C:\Users\LD\Desktop\摸金工具\地图合集\一楼")),
        )
        template_path = resolve_template_path(templates_dir, map_id)
        scales = parse_scales(app.get("structure_registration_scales"), [0.60, 0.63, 0.65, 0.67, 0.70, 0.75])
        result = align_structure_to_known(
            map_id=map_id,
            unknown_image=alignment_roi,
            template_path=template_path,
            scales=scales,
            enable_affine_refine=bool(app.get("structure_registration_enable_affine_refine", True)),
        )
        self.last_structure_result = result
        self._remember_structure_registration_anchor(
            result=result,
            floor_suffix="1st",
        )
        self._confirmed_alignment_map_id = map_id
        self._pending_alignment_map_id = map_id
        debug_dir = ensure_dir(self.project_config.root_dir / "assets" / "debug" / "structure_registration")
        ts = timestamp()
        imwrite_unicode(debug_dir / f"{ts}_{map_id}_raw_roi.png", alignment_roi)
        imwrite_unicode(debug_dir / f"{ts}_{map_id}_overlay.png", result.overlay)
        imwrite_unicode(debug_dir / f"{ts}_{map_id}_unknown_edges.png", result.unknown_edges)
        imwrite_unicode(debug_dir / f"{ts}_{map_id}_template_edges.png", result.template_edges)
        imwrite_unicode(debug_dir / f"{ts}_{map_id}_unknown_skel.png", result.unknown_skeleton)
        imwrite_unicode(debug_dir / f"{ts}_{map_id}_template_skel.png", result.template_skeleton)
        transform = result.transform
        result_json = {
            "map_id": map_id,
            "score": transform.score,
            "is_ambiguous": transform.is_ambiguous,
            "second_score": transform.second_score,
            "scale": transform.scale,
            "top_left": list(transform.top_left),
            "template_crop_offset": list(transform.template_crop_offset),
            "unknown_crop_offset": list(transform.unknown_crop_offset),
            "affine": transform.affine,
            "alignment_screen_capture_roi": app.get(str(app.get("alignment_screen_capture_roi_key", "alignment_screen_capture_roi"))),
            "alignment_map_roi": app.get(str(app.get("alignment_map_roi_key", "alignment_map_roi"))),
            "structure_registration_scales": scales,
            "candidates": [
                {
                    "score": candidate.score,
                    "scale": candidate.scale,
                    "top_left": list(candidate.top_left),
                    "coarse_score": candidate.coarse_score,
                    "color_score": candidate.color_score,
                    "edge_score": candidate.edge_score,
                    "skeleton_score": candidate.skeleton_score,
                }
                for candidate in result.candidates[:8]
            ],
        }
        (debug_dir / f"{ts}_{map_id}_result.json").write_text(json.dumps(result_json, ensure_ascii=False, indent=2), encoding="utf-8")
        ambiguous_text = "（候选接近，建议多探索后重试）" if transform.is_ambiguous else ""
        self.result_var.set(f"结构配准完成：{map_id} score={transform.score:.3f} scale={transform.scale:.3f}{ambiguous_text}")
        LOGGER.info(
            "structure registration completed map=%s score=%.4f scale=%.4f top_left=(%.1f, %.1f)",
            map_id,
            transform.score,
            transform.scale,
            transform.top_left[0],
            transform.top_left[1],
        )
        self._render_structure_player_location(result, alignment_roi, debug_dir, timestamp_value=ts)

    def _capture_and_run_second_floor_structure_registration(self) -> None:
        map_id = self._second_floor_map_id()
        _capture, alignment_roi = self._capture_alignment_roi("二楼拓扑结构配准截图成功")
        app = self.project_config.app
        templates_dir = resolve_config_path(
            self.project_config.root_dir,
            str(
                app.get(
                    "second_floor_structure_templates_dir",
                    app.get("second_floor_template_maps_dir", r"C:\Users\LD\Desktop\摸金工具\地图合集\二楼"),
                )
            ),
        )
        template_path = resolve_template_path(templates_dir, map_id)
        scales = parse_scales(app.get("second_floor_structure_registration_scales", app.get("structure_registration_scales")), [0.60, 0.63, 0.65, 0.67, 0.70, 0.75])
        result = align_structure_to_known(
            map_id=map_id,
            unknown_image=alignment_roi,
            template_path=template_path,
            scales=scales,
            enable_affine_refine=bool(app.get("second_floor_structure_registration_enable_affine_refine", app.get("structure_registration_enable_affine_refine", True))),
        )
        self.last_structure_result = result
        self._remember_structure_registration_anchor(
            result=result,
            floor_suffix="2nd",
        )
        debug_dir = ensure_dir(self.project_config.root_dir / "assets" / "debug" / "second_floor_structure_registration")
        ts = timestamp()
        imwrite_unicode(debug_dir / f"{ts}_{map_id}_raw_roi.png", alignment_roi)
        imwrite_unicode(debug_dir / f"{ts}_{map_id}_overlay.png", result.overlay)
        imwrite_unicode(debug_dir / f"{ts}_{map_id}_unknown_edges.png", result.unknown_edges)
        imwrite_unicode(debug_dir / f"{ts}_{map_id}_template_edges.png", result.template_edges)
        imwrite_unicode(debug_dir / f"{ts}_{map_id}_unknown_skel.png", result.unknown_skeleton)
        imwrite_unicode(debug_dir / f"{ts}_{map_id}_template_skel.png", result.template_skeleton)
        result_json = {
            "map_id": map_id,
            "floor": "2nd",
            "score": result.transform.score,
            "is_ambiguous": result.transform.is_ambiguous,
            "second_score": result.transform.second_score,
            "scale": result.transform.scale,
            "top_left": list(result.transform.top_left),
            "template_crop_offset": list(result.transform.template_crop_offset),
            "unknown_crop_offset": list(result.transform.unknown_crop_offset),
            "affine": result.transform.affine,
            "template_path": str(template_path),
            "alignment_screen_capture_roi": app.get(str(app.get("alignment_screen_capture_roi_key", "alignment_screen_capture_roi"))),
            "alignment_map_roi": app.get(str(app.get("alignment_map_roi_key", "alignment_map_roi"))),
            "structure_registration_scales": scales,
            "candidates": [
                {
                    "score": candidate.score,
                    "scale": candidate.scale,
                    "top_left": list(candidate.top_left),
                    "coarse_score": candidate.coarse_score,
                    "color_score": candidate.color_score,
                    "edge_score": candidate.edge_score,
                    "skeleton_score": candidate.skeleton_score,
                }
                for candidate in result.candidates[:8]
            ],
        }
        (debug_dir / f"{ts}_{map_id}_result.json").write_text(json.dumps(result_json, ensure_ascii=False, indent=2), encoding="utf-8")
        self.result_var.set(
            f"二楼拓扑定位完成：{map_id} score={result.transform.score:.3f} "
            f"scale={result.transform.scale:.3f}"
            f"{'；候选接近，建议多探索后重试' if result.transform.is_ambiguous else ''}"
        )
        LOGGER.info(
            "second-floor structure registration completed map=%s score=%.4f scale=%.4f top_left=(%.1f, %.1f)",
            map_id,
            result.transform.score,
            result.transform.scale,
            result.transform.top_left[0],
            result.transform.top_left[1],
        )
        self._render_structure_player_location(result, alignment_roi, debug_dir, timestamp_value=ts)

    def _load_roi_affine_matrix(
        self,
        *,
        map_id: Optional[str] = None,
        config_key: str = "roi_to_template_transform_path",
        default_path: str = "config/roi_to_template_transform.json",
        fallback_map_id: Optional[str] = None,
        return_key: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, str]:
        app = self.project_config.app
        transform_path = resolve_config_path(
            self.project_config.root_dir,
            str(app.get(config_key, default_path)),
        )
        with transform_path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
        item = None
        used_key = map_id or "global"
        if isinstance(data, dict) and map_id:
            transforms = data.get("transforms")
            if isinstance(transforms, dict):
                item = transforms.get(map_id)
            if not isinstance(item, dict):
                item = data.get(map_id)
            if not isinstance(item, dict) and fallback_map_id:
                if isinstance(transforms, dict):
                    item = transforms.get(fallback_map_id)
                if not isinstance(item, dict):
                    item = data.get(fallback_map_id)
                if isinstance(item, dict):
                    used_key = fallback_map_id
        if not isinstance(item, dict):
            item = data.get("global") if isinstance(data, dict) and map_id is None else None
            if isinstance(item, dict):
                used_key = "global"
        if not isinstance(item, dict):
            key_text = map_id if map_id else "global"
            raise RuntimeError(f"仿射配置缺少 {key_text}：{transform_path}")
        matrix = np.array(item.get("matrix"), dtype=np.float32)
        if matrix.shape != (2, 3):
            raise RuntimeError(f"全局仿射矩阵格式无效：{transform_path}")
        if return_key:
            return matrix, used_key
        return matrix

    def _capture_and_run_roi_affine_location(self) -> None:
        if not self._pending_alignment_map_id and self._confirmed_alignment_map_id is None:
            raise RuntimeError("缺少 CNN 已确认地图编号")
        map_id = self._pending_alignment_map_id or self._confirmed_alignment_map_id
        if map_id is None:
            raise RuntimeError("缺少 CNN 已确认地图编号")
        _capture, alignment_roi = self._capture_alignment_roi("全局仿射定位截图成功")
        matrix = self._load_roi_affine_matrix()
        templates_dir = resolve_config_path(
            self.project_config.root_dir,
            str(self.project_config.app.get("structure_registration_templates_dir", r"C:\Users\LD\Desktop\摸金工具\地图合集\一楼")),
        )
        template_path = resolve_template_path(templates_dir, map_id)
        template_image = imread_unicode(template_path)
        if template_image is None:
            raise RuntimeError(f"无法读取模板地图：{template_path}")
        self._confirmed_alignment_map_id = map_id
        self._pending_alignment_map_id = map_id
        debug_dir = ensure_dir(self.project_config.root_dir / "assets" / "debug" / "roi_affine_location")
        ts = timestamp()
        imwrite_unicode(debug_dir / f"{ts}_{map_id}_raw_roi.png", alignment_roi)
        self._render_roi_affine_player_location(
            map_id=map_id,
            template_image=template_image,
            alignment_roi=alignment_roi,
            matrix=matrix,
            debug_dir=debug_dir,
            timestamp_value=ts,
        )

    def _capture_and_run_second_floor_roi_affine_location(self) -> None:
        map_id = self._second_floor_map_id()
        _capture, alignment_roi = self._capture_alignment_roi("二楼仿射定位截图成功")
        fallback_map_id = str(self.project_config.app.get("second_floor_roi_affine_fallback_map_id", "map_17_2nd")).strip() or None
        matrix, used_key = self._load_roi_affine_matrix(
            map_id=map_id,
            config_key="second_floor_roi_to_template_transform_path",
            default_path="config/second_floor_roi_to_template_transform.json",
            fallback_map_id=fallback_map_id,
            return_key=True,
        )
        template_path = resolve_floor_template_path(self.project_config.app, map_id, "2nd")
        if template_path is None:
            raise RuntimeError(f"无法找到二楼模板地图：{map_id}")
        template_image = imread_unicode(template_path)
        if template_image is None:
            raise RuntimeError(f"无法读取二楼模板地图：{template_path}")
        debug_dir = ensure_dir(self.project_config.root_dir / "assets" / "debug" / "second_floor_roi_affine_location")
        ts = timestamp()
        imwrite_unicode(debug_dir / f"{ts}_{map_id}_raw_roi.png", alignment_roi)
        self._render_roi_affine_player_location(
            map_id=map_id,
            template_image=template_image,
            alignment_roi=alignment_roi,
            matrix=matrix,
            debug_dir=debug_dir,
            timestamp_value=ts,
        )
        if used_key != map_id:
            self.status_var.set(f"二楼仿射定位完成：{map_id}，使用 fallback 矩阵 {used_key}")

    def _render_player_location(
        self,
        result,
        alignment_roi: np.ndarray,
        debug_dir,
        *,
        timestamp_value: Optional[str] = None,
        fallback_image: Optional[np.ndarray] = None,
    ) -> None:
        ts = timestamp_value or timestamp()
        player_point = self._locate_player_marker(alignment_roi)
        display_map_id, base_map = self._active_template_image(result.transform.map_id, result.full_map)
        player_map = base_map.copy()
        player_text = ""
        marker_debug = alignment_roi.copy()
        for idx, (area, cx, cy, rect) in enumerate(self._last_player_marker_candidates[:12], 1):
            x, y, w, h = rect
            color = (0, 255, 0) if idx == 1 else (0, 200, 255)
            cv2.rectangle(marker_debug, (x, y), (x + w, y + h), color, 2)
            cv2.circle(marker_debug, (int(round(cx)), int(round(cy))), 5, color, -1, cv2.LINE_AA)
            cv2.putText(
                marker_debug,
                f"{idx}:{area:.0f}",
                (x, max(18, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
        )
        if player_point is not None:
            px, py = player_point
            tx = result.transform.top_left[0] + px * result.transform.scale
            ty = result.transform.top_left[1] + py * result.transform.scale
            cv2.circle(player_map, (int(round(tx)), int(round(ty))), 12, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(player_map, (int(round(tx)), int(round(ty))), 18, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(player_map, "player", (int(round(tx)) + 16, int(round(ty)) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            player_text = f"玩家 {tx:.1f},{ty:.1f}；截图 {px:.1f},{py:.1f}"
        player_path = debug_dir / f"{ts}_{result.transform.map_id}_player.png"
        marker_debug_path = debug_dir / f"{ts}_{result.transform.map_id}_player_candidates.png"
        mask_path = debug_dir / f"{ts}_{result.transform.map_id}_player_mask.png"
        imwrite_unicode(player_path, player_map)
        imwrite_unicode(marker_debug_path, marker_debug)
        if self._last_player_marker_mask is not None:
            imwrite_unicode(mask_path, self._last_player_marker_mask)
        self.template_panel.set_image(player_map if player_point is not None else fallback_image)
        if player_point is not None:
            LOGGER.info(
                "player located map=%s screenshot_point=(%.1f, %.1f) template_point=(%.1f, %.1f) "
                "candidates=%d player_image=%s candidates_image=%s mask=%s",
                result.transform.map_id,
                player_point[0],
                player_point[1],
                tx,
                ty,
                len(self._last_player_marker_candidates),
                player_path,
                marker_debug_path,
                mask_path,
            )
            self.status_var.set(f"玩家定位完成：{player_path}；{player_text}")
            self.cheatsheet.show_image(player_map, title=f"玩家位置：{display_map_id}  {player_text}")
        else:
            LOGGER.info(
                "player marker not found map=%s candidates=%d candidates_image=%s mask=%s",
                result.transform.map_id,
                len(self._last_player_marker_candidates),
                marker_debug_path,
                mask_path,
            )
            self.status_var.set(f"未识别到玩家黄色标识；候选数 {len(self._last_player_marker_candidates)}；调试图：{marker_debug_path}")
            self.cheatsheet.show_image(fallback_image if fallback_image is not None else player_map, title=f"未识别到玩家：{display_map_id}")

    def _render_structure_player_location(
        self,
        result: StructureRegistrationResult,
        alignment_roi: np.ndarray,
        debug_dir,
        *,
        timestamp_value: Optional[str] = None,
    ) -> None:
        ts = timestamp_value or timestamp()
        player_point = self._locate_player_marker(alignment_roi)
        player_map = result.full_map.copy()
        marker_debug = alignment_roi.copy()
        for idx, (area, cx, cy, rect) in enumerate(self._last_player_marker_candidates[:12], 1):
            x, y, w, h = rect
            color = (0, 255, 0) if idx == 1 else (0, 200, 255)
            cv2.rectangle(marker_debug, (x, y), (x + w, y + h), color, 2)
            cv2.circle(marker_debug, (int(round(cx)), int(round(cy))), 5, color, -1, cv2.LINE_AA)
            cv2.putText(marker_debug, f"{idx}:{area:.0f}", (x, max(18, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        player_text = ""
        if player_point is not None:
            tx, ty = result.transform.map_unknown_point(player_point)
            cv2.circle(player_map, (int(round(tx)), int(round(ty))), 12, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(player_map, (int(round(tx)), int(round(ty))), 18, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(player_map, "player", (int(round(tx)) + 16, int(round(ty)) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            player_text = f"玩家 {tx:.1f},{ty:.1f}；截图 {player_point[0]:.1f},{player_point[1]:.1f}"
        player_path = debug_dir / f"{ts}_{result.transform.map_id}_player.png"
        marker_debug_path = debug_dir / f"{ts}_{result.transform.map_id}_player_candidates.png"
        mask_path = debug_dir / f"{ts}_{result.transform.map_id}_player_mask.png"
        imwrite_unicode(player_path, player_map)
        imwrite_unicode(marker_debug_path, marker_debug)
        if self._last_player_marker_mask is not None:
            imwrite_unicode(mask_path, self._last_player_marker_mask)
        self.template_panel.set_image(player_map if player_point is not None else result.overlay)
        if player_point is not None:
            self.status_var.set(
                f"结构配准玩家定位完成：score={result.transform.score:.3f} "
                f"scale={result.transform.scale:.3f}"
                f"{'；候选接近，建议多探索后重试' if result.transform.is_ambiguous else ''}；{player_text}"
            )
            self.cheatsheet.show_image(player_map, title=f"结构配准玩家位置：{result.transform.map_id}  {player_text}")
        else:
            self.status_var.set(f"结构配准完成但未识别到玩家黄色标识；候选数 {len(self._last_player_marker_candidates)}")
            self.cheatsheet.show_image(result.overlay, title=f"结构配准完成，未识别到玩家：{result.transform.map_id}")

    def _render_roi_affine_player_location(
        self,
        *,
        map_id: str,
        template_image: np.ndarray,
        alignment_roi: np.ndarray,
        matrix: np.ndarray,
        debug_dir,
        timestamp_value: Optional[str] = None,
    ) -> None:
        ts = timestamp_value or timestamp()
        player_point = self._locate_player_marker(alignment_roi)
        player_map = template_image.copy()
        marker_debug = alignment_roi.copy()
        for idx, (area, cx, cy, rect) in enumerate(self._last_player_marker_candidates[:12], 1):
            x, y, w, h = rect
            color = (0, 255, 0) if idx == 1 else (0, 200, 255)
            cv2.rectangle(marker_debug, (x, y), (x + w, y + h), color, 2)
            cv2.circle(marker_debug, (int(round(cx)), int(round(cy))), 5, color, -1, cv2.LINE_AA)
            cv2.putText(marker_debug, f"{idx}:{area:.0f}", (x, max(18, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        result_data = {
            "map_id": map_id,
            "method": "roi_affine",
            "matrix": matrix.tolist(),
            "player_roi": None,
            "player_template": None,
            "candidate_count": len(self._last_player_marker_candidates),
        }
        player_text = ""
        if player_point is not None:
            src = np.array([[player_point]], dtype=np.float32)
            mapped = cv2.transform(src, matrix)[0, 0]
            tx, ty = float(mapped[0]), float(mapped[1])
            cv2.circle(player_map, (int(round(tx)), int(round(ty))), 12, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(player_map, (int(round(tx)), int(round(ty))), 18, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(player_map, "player", (int(round(tx)) + 16, int(round(ty)) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            player_text = f"玩家 {tx:.1f},{ty:.1f}；ROI {player_point[0]:.1f},{player_point[1]:.1f}"
            result_data["player_roi"] = [float(player_point[0]), float(player_point[1])]
            result_data["player_template"] = [tx, ty]
        player_path = debug_dir / f"{ts}_{map_id}_player.png"
        marker_debug_path = debug_dir / f"{ts}_{map_id}_player_candidates.png"
        mask_path = debug_dir / f"{ts}_{map_id}_player_mask.png"
        result_path = debug_dir / f"{ts}_{map_id}_result.json"
        imwrite_unicode(player_path, player_map)
        imwrite_unicode(marker_debug_path, marker_debug)
        if self._last_player_marker_mask is not None:
            imwrite_unicode(mask_path, self._last_player_marker_mask)
        result_path.write_text(json.dumps(result_data, ensure_ascii=False, indent=2), encoding="utf-8")
        self.template_panel.set_image(player_map)
        if player_point is not None:
            self.result_var.set(f"全局仿射定位完成：{map_id}")
            self.status_var.set(f"全局仿射玩家定位完成：{player_text}")
            self.cheatsheet.show_image(player_map, title=f"全局仿射玩家位置：{map_id}  {player_text}")
        else:
            self.result_var.set("全局仿射定位完成，但未识别到玩家")
            self.status_var.set(f"未识别到玩家黄色标识；候选数 {len(self._last_player_marker_candidates)}")
            self.cheatsheet.show_image(player_map, title=f"未识别到玩家：{map_id}")

    def _locate_player_marker(self, image: np.ndarray) -> Optional[tuple[float, float]]:
        app = self.project_config.app
        hsv_min = app.get("player_marker_hsv_min", [15, 80, 80])
        hsv_max = app.get("player_marker_hsv_max", [45, 255, 255])
        min_area = float(app.get("player_marker_min_area", 40))
        max_area = float(app.get("player_marker_max_area", 400))
        morph = int(app.get("player_marker_morph", 1))
        min_saturation = float(app.get("player_marker_preferred_saturation", 125))
        min_value = float(app.get("player_marker_preferred_value", 180))
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(hsv_min, dtype=np.uint8), np.array(hsv_max, dtype=np.uint8))
        if morph > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * morph + 1, 2 * morph + 1))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        self._last_player_marker_mask = mask.copy()
        contours, _hier = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best: Optional[tuple[float, float, float, float]] = None
        candidates: list[tuple[float, float, float, tuple[int, int, int, int]]] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w <= 0 or h <= 0:
                continue
            ratio = w / h
            if ratio < 0.25 or ratio > 4.0:
                continue
            moments = cv2.moments(contour)
            if abs(moments["m00"]) < 1e-6:
                cx, cy = x + w / 2.0, y + h / 2.0
            else:
                cx = moments["m10"] / moments["m00"]
                cy = moments["m01"] / moments["m00"]
            perimeter = float(cv2.arcLength(contour, True))
            circularity = float(4.0 * np.pi * area / (perimeter * perimeter + 1e-6))
            extent = float(area / max(1, w * h))
            candidate_mask = np.zeros(mask.shape[:2], dtype=np.uint8)
            cv2.drawContours(candidate_mask, [contour], -1, 255, -1)
            hsv_values = hsv[candidate_mask > 0]
            if hsv_values.size:
                mean_saturation = float(np.mean(hsv_values[:, 1]))
                mean_value = float(np.mean(hsv_values[:, 2]))
            else:
                mean_saturation = 0.0
                mean_value = 0.0
            ratio_score = float(np.exp(-abs(np.log(max(1e-6, ratio))) * 1.7))
            circular_score = max(0.0, min(1.0, circularity / 0.72))
            extent_score = max(0.0, min(1.0, extent / 0.58))
            saturation_score = max(0.0, min(1.0, mean_saturation / max(1.0, min_saturation)))
            value_score = max(0.0, min(1.0, mean_value / max(1.0, min_value)))
            area_mid = (min_area + max_area) * 0.5
            area_score = float(np.exp(-abs(area - area_mid) / max(1.0, area_mid)))
            score = (
                0.30 * ratio_score
                + 0.25 * circular_score
                + 0.15 * extent_score
                + 0.15 * saturation_score
                + 0.10 * value_score
                + 0.05 * area_score
            )
            candidates.append((area, float(cx), float(cy), (int(x), int(y), int(w), int(h))))
            if best is None or score > best[0]:
                best = (score, area, float(cx), float(cy))
        candidates.sort(
            key=lambda item: (
                0.30 * float(np.exp(-abs(np.log(max(1e-6, item[3][2] / max(1, item[3][3])))) * 1.7))
                + 0.05 * item[0] / max(1.0, max_area),
                item[0],
            ),
            reverse=True,
        )
        self._last_player_marker_candidates = candidates
        if best is None:
            return None
        return best[2], best[3]

    def _format_log(self, capture: CaptureInfo, summary: MatchSummary) -> str:
        lines = [
            f"当前截图区域：{capture.roi}",
            f"截图模式：{capture.mode}",
            f"当前特征 ROI：{roi_from_app(self.project_config.app, 'current_map_feature_roi')}",
            f"完整地图模板 ROI 字段：{self.project_config.app.get('template_roi_key', 'door_1_roi')}",
            f"结构匹配：{'启用' if self.project_config.app.get('enable_structure_match', True) else '关闭'}；门锚点：{'启用' if self.project_config.app.get('enable_door_anchor', True) else '关闭'}",
            f"自动紧裁：{'启用' if self.project_config.app.get('enable_auto_crop_visible_structure', True) else '关闭'}；bbox={summary.current_crop_bbox}",
            f"CNN：{'启用' if self.cnn_classifier is not None else '关闭'}",
            f"权重：color={self.project_config.app.get('color_weight', 0)}, template={self.project_config.app.get('template_weight', 0)}, feature={self.project_config.app.get('feature_weight', 0)}",
            "",
        ]
        if self.last_cnn_scores:
            lines.append("CNN Top:")
            for idx, (map_id, score) in enumerate(sorted(self.last_cnn_scores.items(), key=lambda item: item[1], reverse=True)[:5], 1):
                lines.append(f"{idx}. {map_id} cnn={score:.4f}")
            lines.append("")
        for r in summary.results:
            lines.append(
                f"{r.map_id} candidate_score={r.candidate_score:.4f}, "
                f"cnn_score={r.cnn_score:.4f}, cnn_rank={r.cnn_rank}, "
                f"source={r.source}, sample_id={r.sample_id}, support={r.support_count}/{r.sample_count}, "
                f"color_score={r.color_score:.4f}, "
                f"ssim_score={r.ssim_score:.4f}, "
                f"deep_score={r.deep_score:.4f}, deep_backend={r.deep_backend}, "
                f"roi_version={r.roi_version}, "
                f"anchored_subset_score={r.anchored_subset_score:.4f}, "
                f"entrance_corridor_pair_score={r.entrance_corridor_pair_score:.4f}, "
                f"entrance_direction_score={r.entrance_direction_score:.4f}, "
                f"entrance_shape_score={r.entrance_shape_score:.4f}, "
                f"entrance_patch_score={r.entrance_patch_score:.4f}, "
                f"corridor_component_score={r.corridor_component_score:.4f}, "
                f"partial_structure_score={r.partial_structure_score:.4f}, "
                f"entry_corridor_score={r.entry_corridor_score:.4f}, "
                f"structure_score={r.structure_score:.4f}, "
                f"door_anchor_score={r.door_anchor_score:.4f}, "
                f"template_score={r.template_score:.4f}, feature_score={r.feature_score:.4f}, "
                f"final_score={r.final_score:.4f}, good={r.good_matches}, inliers={r.inliers}, "
                f"inlier_ratio={r.inlier_ratio:.3f}, scale={r.best_scale:.2f}"
            )
        lines.extend(["", "Top 5:"])
        for i, r in enumerate(summary.top3, 1):
            lines.append(f"{i}. {r.map_id} {r.map_name} final={r.final_score:.4f}")
        lines.extend(["", f"最终判断：{summary.best.map_id if summary.best else '无'}", f"是否可靠：{summary.is_reliable}", summary.status])
        return "\n".join(lines)

    def clear_recognition_cache(self) -> None:
        """Remove user-generated recognition and localization debug outputs on demand."""
        if self._debug_cleanup_running:
            self.status_var.set("识别缓存正在清理，请稍候")
            return

        debug_root = self.project_config.root_dir / "assets" / "debug"
        if not debug_root.exists() or not debug_root.is_dir():
            self.status_var.set("识别缓存为空，无需清理")
            return

        self._debug_cleanup_running = True
        deleted_files = 0
        deleted_bytes = 0
        failed_files = 0
        try:
            for path in debug_root.rglob("*"):
                if not path.is_file() or path.name == ".gitkeep":
                    continue
                try:
                    size = path.stat().st_size
                    path.unlink()
                    deleted_files += 1
                    deleted_bytes += int(size)
                except OSError:
                    failed_files += 1

            for directory in sorted(
                (path for path in debug_root.rglob("*") if path.is_dir()),
                key=lambda path: len(path.parts),
                reverse=True,
            ):
                try:
                    directory.rmdir()
                except OSError:
                    pass
        finally:
            self._debug_cleanup_running = False

        released_mb = deleted_bytes / (1024 * 1024)
        message = f"已清理 {deleted_files} 个识别缓存文件，释放 {released_mb:.2f} MB"
        if failed_files:
            message += f"；{failed_files} 个文件正在使用，未清理"
        self.status_var.set(message)
        messagebox.showinfo("识别缓存清理", message)

    def _debug_cleanup_interval_ms(self) -> int:
        minutes = float(self.project_config.app.get("debug_auto_cleanup_interval_minutes", 10.0))
        return max(60_000, int(minutes * 60_000))

    def _run_debug_auto_cleanup(self) -> None:
        try:
            if bool(self.project_config.app.get("debug_auto_cleanup_enabled", True)) and not self._debug_cleanup_running:
                self._debug_cleanup_running = True
                try:
                    deleted_files, deleted_bytes = self._cleanup_debug_outputs()
                    if deleted_files:
                        LOGGER.info("auto-cleaned debug outputs: %s files, %.2f MB", deleted_files, deleted_bytes / (1024 * 1024))
                finally:
                    self._debug_cleanup_running = False
        except Exception:
            LOGGER.exception("debug auto-cleanup failed")
        finally:
            self.after(self._debug_cleanup_interval_ms(), self._run_debug_auto_cleanup)

    def _cleanup_debug_outputs(self) -> tuple[int, int]:
        debug_root = self.project_config.root_dir / "assets" / "debug"
        if not debug_root.exists() or not debug_root.is_dir():
            return 0, 0

        now = time.time()
        max_age_hours = float(self.project_config.app.get("debug_auto_cleanup_max_age_hours", 12.0))
        max_size_mb = float(self.project_config.app.get("debug_auto_cleanup_max_size_mb", 300.0))
        min_file_age_minutes = float(self.project_config.app.get("debug_auto_cleanup_min_file_age_minutes", 10.0))
        min_file_age_seconds = max(0.0, min_file_age_minutes * 60.0)
        cutoff = now - max(0.0, max_age_hours) * 3600.0

        files = [path for path in debug_root.rglob("*") if path.is_file()]
        deleted_files = 0
        deleted_bytes = 0

        def can_delete(path: Path) -> bool:
            try:
                return now - path.stat().st_mtime >= min_file_age_seconds
            except OSError:
                return False

        def delete_file(path: Path) -> None:
            nonlocal deleted_files, deleted_bytes
            try:
                size = path.stat().st_size
                path.unlink()
            except OSError:
                return
            deleted_files += 1
            deleted_bytes += int(size)

        if max_age_hours > 0:
            for path in files:
                try:
                    mtime = path.stat().st_mtime
                except OSError:
                    continue
                if mtime < cutoff and can_delete(path):
                    delete_file(path)

        files = [path for path in debug_root.rglob("*") if path.is_file()]
        if max_size_mb > 0:
            max_bytes = int(max_size_mb * 1024 * 1024)
            file_infos: list[tuple[float, int, Path]] = []
            total_bytes = 0
            for path in files:
                try:
                    stat = path.stat()
                except OSError:
                    continue
                total_bytes += int(stat.st_size)
                file_infos.append((float(stat.st_mtime), int(stat.st_size), path))
            for _mtime, size, path in sorted(file_infos):
                if total_bytes <= max_bytes:
                    break
                if not path.exists() or not can_delete(path):
                    continue
                delete_file(path)
                total_bytes -= size

        for directory in sorted((path for path in debug_root.rglob("*") if path.is_dir()), key=lambda p: len(p.parts), reverse=True):
            try:
                directory.rmdir()
            except OSError:
                pass
        return deleted_files, deleted_bytes

    def save_debug_images(self, silent: bool = False) -> None:
        if self.last_capture is None or self.last_current_roi is None or self.last_summary is None:
            if not silent:
                messagebox.showinfo("没有调试图像", "请先执行一次识别。")
            return
        ts = timestamp()
        debug_dir = ensure_dir(self.project_config.root_dir / "assets" / "debug")
        summary = self.last_summary
        best_template = None
        if summary.best is not None and summary.best.source in {"sample", "sample_map"}:
            best_template = self.sample_db.image_by_sample_id(summary.best.sample_id)
        elif summary.best is not None and summary.best.map_id in self.map_db.templates:
            best_template = self.map_db.templates[summary.best.map_id].template

        files = {
            f"{ts}_raw_capture.png": self.last_capture.image,
            f"{ts}_current_roi.png": self.last_current_roi,
            f"{ts}_current_preprocessed.png": summary.current_preprocessed,
        }
        if summary.current_cropped_roi is not None:
            files[f"{ts}_current_auto_cropped_roi.png"] = summary.current_cropped_roi
        if best_template is not None:
            files[f"{ts}_best_template.png"] = best_template
        if summary.best_template_preprocessed is not None:
            files[f"{ts}_best_template_preprocessed.png"] = summary.best_template_preprocessed
            files[f"{ts}_match_overlay.png"] = make_side_by_side(summary.current_preprocessed, summary.best_template_preprocessed)
        files[f"{ts}_top5_color_contact_sheet.png"] = make_top_candidate_contact_sheet(self.last_current_roi, summary, self.map_db, self.sample_db)

        for name, image in files.items():
            imwrite_unicode(debug_dir / name, image)
        if not silent:
            self.status_var.set(f"调试图像已保存：{debug_dir}")
            messagebox.showinfo("保存成功", f"调试图像已保存到：\n{debug_dir}")


