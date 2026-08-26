from __future__ import annotations

import argparse
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from calibrate_route_map_transform import available_map_ids, resolve_route_template_path
from src.config import load_project_config
from src.gui import GameMapIdentifierGUI, resolve_floor_template_path
from src.utils import imread_unicode


class _RouteAffineHarness:
    _shared_new_layout_route_affine_matrix = GameMapIdentifierGUI._shared_new_layout_route_affine_matrix
    _new_layout_route_affine_matrix = GameMapIdentifierGUI._new_layout_route_affine_matrix
    _route_map_coordinate_override = GameMapIdentifierGUI._route_map_coordinate_override
    _template_to_route_affine = GameMapIdentifierGUI._template_to_route_affine

    def __init__(self, project) -> None:
        self.project_config = project
        self._semantic_cv_affine_cache: dict = {}


class AlignmentEvaluator(tk.Tk):
    def __init__(self, config_path: Path, initial_map_id: str) -> None:
        super().__init__()
        self.title("干净模板底图 → 路线图仿射关系评估")
        self.geometry("1380x980")
        self.minsize(900, 680)
        self.project = load_project_config(app_config_path=config_path)
        self.map_ids = available_map_ids(self.project.app)
        if not self.map_ids:
            raise RuntimeError("没有同时具备干净模板和路线图的布局")
        self.index = self.map_ids.index(initial_map_id) if initial_map_id in self.map_ids else 0
        self.alpha_var = tk.DoubleVar(value=0.50)
        self.map_var = tk.StringVar(value=self.map_ids[self.index])
        self.overlay_enabled_var = tk.BooleanVar(value=True)
        self.blink_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar()
        self._photo: ImageTk.PhotoImage | None = None
        self._template: np.ndarray | None = None
        self._warped_route: np.ndarray | None = None
        self._blink_overlay_visible = True
        self._build_ui()
        self.bind("<Left>", lambda _event: self._step(-1))
        self.bind("<Right>", lambda _event: self._step(1))
        self.bind("<Escape>", lambda _event: self.destroy())
        self.after(300, self._blink_tick)
        self._load_current()

    def _build_ui(self) -> None:
        toolbar = ttk.Frame(self, padding=8)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="上一布局", command=lambda: self._step(-1)).pack(side="left")
        ttk.Button(toolbar, text="下一布局", command=lambda: self._step(1)).pack(side="left", padx=(6, 12))
        combo = ttk.Combobox(
            toolbar,
            textvariable=self.map_var,
            values=self.map_ids,
            state="readonly",
            width=18,
        )
        combo.pack(side="left")
        combo.bind("<<ComboboxSelected>>", self._select_map)
        ttk.Label(toolbar, text="路线图透明度").pack(side="left", padx=(18, 4))
        ttk.Scale(
            toolbar,
            from_=0.0,
            to=1.0,
            variable=self.alpha_var,
            command=lambda _value: self._render(),
            length=260,
        ).pack(side="left")
        ttk.Checkbutton(
            toolbar,
            text="显示路线图",
            variable=self.overlay_enabled_var,
            command=self._render,
        ).pack(side="left", padx=(14, 4))
        ttk.Checkbutton(toolbar, text="闪烁对比", variable=self.blink_var).pack(side="left", padx=4)
        ttk.Button(toolbar, text="退出", command=self.destroy).pack(side="right")

        self.image_label = ttk.Label(self, anchor="center")
        self.image_label.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        ttk.Label(self, textvariable=self.status_var, anchor="w", padding=(8, 4)).pack(fill="x")
        self.bind("<Configure>", lambda _event: self.after_idle(self._render))

    def _matrix_harness(self):
        return _RouteAffineHarness(self.project)

    def _load_current(self) -> None:
        map_id = self.map_ids[self.index]
        self.map_var.set(map_id)
        floor = "2nd" if map_id.endswith("_2nd") else "1st"
        template_path = resolve_floor_template_path(self.project.app, map_id, floor)
        route_path = resolve_route_template_path(self.project.app, map_id)
        if template_path is None:
            raise FileNotFoundError(f"找不到干净模板：{map_id}")
        template = imread_unicode(template_path)
        route = imread_unicode(route_path)
        if template is None or route is None:
            raise RuntimeError(f"读取布局素材失败：{map_id}")
        template_h, template_w = template.shape[:2]
        route_h, route_w = route.shape[:2]
        matrix = GameMapIdentifierGUI._template_to_route_affine(
            self._matrix_harness(),
            map_id=map_id,
            locate_size=(template_w, template_h),
            route_size=(route_w, route_h),
        )
        route_to_template = cv2.invertAffineTransform(matrix)
        warped_route = cv2.warpAffine(
            route,
            route_to_template,
            (template_w, template_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        self._template = template
        self._warped_route = warped_route
        determinant = float(np.linalg.det(matrix[:, :2]))
        source = "逐布局仿射" if self.project.app.get("new_layout_route_map_affine_overrides", {}).get(map_id) else "逐布局 crop_box/回退关系"
        self.status_var.set(
            f"{map_id}  {self.index + 1}/{len(self.map_ids)}  {source}  "
            f"模板 {template_w}×{template_h}  路线图 {route_w}×{route_h}  det={determinant:.6f}"
        )
        self._render()

    def _render(self) -> None:
        if self._template is None or self._warped_route is None or not self.winfo_exists():
            return
        image = self._template.copy()
        show_overlay = self.overlay_enabled_var.get() and (not self.blink_var.get() or self._blink_overlay_visible)
        if show_overlay:
            alpha = max(0.0, min(1.0, float(self.alpha_var.get())))
            threshold = max(0, min(64, int(self.project.app.get("route_overlay_black_transparent_threshold", 16))))
            mask = np.max(self._warped_route, axis=2) > threshold
            mixed = cv2.addWeighted(image, 1.0 - alpha, self._warped_route, alpha, 0.0)
            image[mask] = mixed[mask]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        max_width = max(200, self.image_label.winfo_width() - 8)
        max_height = max(200, self.image_label.winfo_height() - 8)
        pil.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
        self._photo = ImageTk.PhotoImage(pil)
        self.image_label.configure(image=self._photo)

    def _step(self, delta: int) -> None:
        self.index = (self.index + delta) % len(self.map_ids)
        self._load_current()

    def _select_map(self, _event=None) -> None:
        selected = self.map_var.get()
        if selected in self.map_ids:
            self.index = self.map_ids.index(selected)
            self._load_current()

    def _blink_tick(self) -> None:
        self._blink_overlay_visible = not self._blink_overlay_visible
        if self.blink_var.get():
            self._render()
        self.after(300, self._blink_tick)


def main() -> int:
    parser = argparse.ArgumentParser(description="评估逐布局干净模板到路线图的仿射对齐精度")
    parser.add_argument("--config", default=str(ROOT / "config" / "config.json"))
    parser.add_argument("--map-id", default="map_01_1st")
    args = parser.parse_args()
    try:
        app = AlignmentEvaluator(Path(args.config), args.map_id)
        app.mainloop()
    except Exception as exc:
        try:
            messagebox.showerror("评估工具启动失败", str(exc))
        except tk.TclError:
            pass
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
