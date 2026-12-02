from __future__ import annotations

import argparse
import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageDraw, ImageTk

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.alignment import resolve_config_path
from src.config import load_project_config
from src.gui import resolve_floor_template_path
from src.utils import imread_unicode


class FloorTransitionLinkEditor(tk.Tk):
    def __init__(self, config_path: Path | None = None) -> None:
        super().__init__()
        self.title("Map transition and side-door editor")
        self.geometry("1320x840")
        self.minsize(980, 640)
        self.project_config = load_project_config(app_config_path=config_path)
        self.link_path = resolve_config_path(
            self.project_config.root_dir,
            str(self.project_config.app.get("floor_transition_links_path", "config/floor_transition_links.json")),
        )
        self.side_door_path = resolve_config_path(
            self.project_config.root_dir,
            str(self.project_config.app.get("side_door_entry_points_path", "config/side_door_entry_points.json")),
        )
        self.data = self._load_json(self.link_path, default={"version": 1, "maps": {}})
        self.side_door_data = self._load_json(self.side_door_path, default={"version": 1, "maps": {}})
        self.map_ids = [f"map_{idx:02d}" for idx in range(1, 29)]
        self.map_var = tk.StringVar(value=self.map_ids[0])
        self.mode_var = tk.StringVar(value="transitions")
        self.scale_var = tk.DoubleVar(value=0.72)
        self.pending_first: tuple[float, float] | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.display_meta: dict[str, tuple[int, int, float]] = {}
        self.image_sizes: dict[str, tuple[int, int]] = {}

        self._build_widgets()
        self._redraw()

    def _build_widgets(self) -> None:
        toolbar = ttk.Frame(self, padding=8)
        toolbar.pack(fill="x")
        ttk.Label(toolbar, text="Map").pack(side="left")
        combo = ttk.Combobox(toolbar, textvariable=self.map_var, values=self.map_ids, state="readonly", width=10)
        combo.pack(side="left", padx=(4, 12))
        combo.bind("<<ComboboxSelected>>", lambda _event: self._reset_pending_and_redraw())

        ttk.Label(toolbar, text="Zoom").pack(side="left")
        ttk.Scale(toolbar, variable=self.scale_var, from_=0.35, to=1.2, length=180, command=lambda _value: self._redraw()).pack(side="left", padx=4)

        ttk.Radiobutton(toolbar, text="Stairs 1F->2F", variable=self.mode_var, value="transitions", command=self._reset_pending_and_redraw).pack(side="left", padx=(12, 2))
        ttk.Radiobutton(toolbar, text="Side doors 1F", variable=self.mode_var, value="side_doors", command=self._reset_pending_and_redraw).pack(side="left", padx=2)
        ttk.Button(toolbar, text="Delete last", command=self._delete_last).pack(side="left", padx=(12, 4))
        ttk.Button(toolbar, text="Clear current", command=self._clear_current).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Save", command=self._save).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Close", command=self.destroy).pack(side="right")

        self.status_var = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.status_var, anchor="w", padding=(8, 0)).pack(fill="x")

        frame = ttk.Frame(self)
        frame.pack(fill="both", expand=True, padx=8, pady=8)
        self.canvas = tk.Canvas(frame, bg="#111827", highlightthickness=0)
        xscroll = ttk.Scrollbar(frame, orient="horizontal", command=self.canvas.xview)
        yscroll = ttk.Scrollbar(frame, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=xscroll.set, yscrollcommand=yscroll.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        self.canvas.bind("<Button-1>", self._handle_click)

        hint = (
            "Stairs mode: click a point on the left first-floor map, then click its paired point on the right second-floor map. "
            "Side doors mode: click side-door entry points on the left first-floor map. Red D markers are side doors."
        )
        ttk.Label(self, text=hint, anchor="w", padding=(8, 0)).pack(fill="x", pady=(0, 8))

    def _load_json(self, path: Path, *, default: dict) -> dict:
        if not path.exists():
            return json.loads(json.dumps(default))
        try:
            with path.open("r", encoding="utf-8-sig") as f:
                data = json.load(f)
        except Exception:
            return json.loads(json.dumps(default))
        if not isinstance(data, dict):
            return json.loads(json.dumps(default))
        if not isinstance(data.get("maps"), dict):
            data["maps"] = {}
        data.setdefault("version", 1)
        return data

    def _links_for_current(self) -> list[dict]:
        maps = self.data.setdefault("maps", {})
        value = maps.setdefault(self.map_var.get(), [])
        if not isinstance(value, list):
            maps[self.map_var.get()] = []
            value = maps[self.map_var.get()]
        return value

    def _side_doors_for_current(self) -> list[list[float]]:
        maps = self.side_door_data.setdefault("maps", {})
        value = maps.setdefault(self.map_var.get(), [])
        if not isinstance(value, list):
            maps[self.map_var.get()] = []
            value = maps[self.map_var.get()]
        return value

    def _reset_pending_and_redraw(self) -> None:
        self.pending_first = None
        self._redraw()

    def _load_pair_images(self) -> tuple[Image.Image | None, Image.Image | None]:
        map_id = self.map_var.get()
        first_path = resolve_floor_template_path(self.project_config.app, map_id, "1st")
        second_path = resolve_floor_template_path(self.project_config.app, map_id, "2nd")
        return self._load_image(first_path), self._load_image(second_path)

    def _load_image(self, path: Path | None) -> Image.Image | None:
        if path is None:
            return None
        image = imread_unicode(path)
        if image is None:
            return None
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(image)

    def _redraw(self) -> None:
        first, second = self._load_pair_images()
        scale = max(0.2, float(self.scale_var.get()))
        panel_w = 520
        panel_h = 520
        gap = 32
        margin = 24
        title_h = 34
        self.display_meta = {}
        self.image_sizes = {}

        def fit(image: Image.Image | None, key: str) -> tuple[Image.Image, tuple[int, int, float]]:
            panel = Image.new("RGB", (panel_w, panel_h + title_h), (17, 24, 39))
            draw = ImageDraw.Draw(panel)
            title = "First floor" if key == "1st" else "Second floor"
            draw.rectangle((0, 0, panel_w, title_h), fill=(31, 41, 55))
            draw.text((12, 9), f"{self.map_var.get()} {title}", fill=(243, 244, 246))
            if image is None:
                draw.text((24, title_h + 48), "Image not found", fill=(248, 113, 113))
                return panel, (0, title_h, 1.0)
            iw, ih = image.size
            self.image_sizes[key] = (iw, ih)
            local_scale = min(panel_w / max(iw, 1), panel_h / max(ih, 1)) * scale
            rw = max(1, int(iw * local_scale))
            rh = max(1, int(ih * local_scale))
            resized = image.resize((rw, rh), Image.Resampling.LANCZOS)
            x = (panel_w - rw) // 2
            y = title_h + (panel_h - rh) // 2
            panel.paste(resized, (x, y))
            return panel, (x, y, local_scale)

        first_panel, first_meta = fit(first, "1st")
        second_panel, second_meta = fit(second, "2nd")
        canvas_w = margin * 2 + panel_w * 2 + gap
        canvas_h = margin * 2 + panel_h + title_h
        canvas = Image.new("RGB", (canvas_w, canvas_h), (3, 7, 18))
        canvas.paste(first_panel, (margin, margin))
        canvas.paste(second_panel, (margin + panel_w + gap, margin))
        self.display_meta["1st"] = (margin + first_meta[0], margin + first_meta[1], first_meta[2])
        self.display_meta["2nd"] = (margin + panel_w + gap + second_meta[0], margin + second_meta[1], second_meta[2])

        draw = ImageDraw.Draw(canvas)
        for idx, link in enumerate(self._links_for_current(), 1):
            first_point = link.get("1st")
            second_point = link.get("2nd")
            if not self._valid_point(first_point) or not self._valid_point(second_point):
                continue
            p1 = self._image_to_canvas("1st", first_point)
            p2 = self._image_to_canvas("2nd", second_point)
            draw.line((p1, p2), fill=(34, 211, 238), width=2)
            self._draw_marker(draw, p1, (250, 204, 21), str(idx))
            self._draw_marker(draw, p2, (34, 211, 238), str(idx))
        for idx, point in enumerate(self._side_doors_for_current(), 1):
            if self._valid_point(point):
                self._draw_marker(draw, self._image_to_canvas("1st", point), (248, 113, 113), f"D{idx}")
        if self.pending_first is not None:
            self._draw_marker(draw, self._image_to_canvas("1st", self.pending_first), (250, 204, 21), "P")

        self.photo = ImageTk.PhotoImage(canvas)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.canvas.configure(scrollregion=(0, 0, canvas_w, canvas_h))
        self.status_var.set(
            f"{self.map_var.get()} mode={self.mode_var.get()} stairs={len(self._links_for_current())} "
            f"side_doors={len(self._side_doors_for_current())} | save: {self.link_path} / {self.side_door_path}"
        )

    def _handle_click(self, event: tk.Event) -> None:
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        hit = self._canvas_to_image(x, y)
        if hit is None:
            return
        floor, point = hit
        if self.mode_var.get() == "side_doors":
            if floor != "1st":
                messagebox.showinfo("Side doors", "Side-door points are marked on the first-floor template.")
                return
            self._side_doors_for_current().append([round(float(point[0]), 2), round(float(point[1]), 2)])
            self.pending_first = None
            self._redraw()
            return
        if floor == "1st":
            self.pending_first = point
            self._redraw()
            return
        if self.pending_first is None:
            messagebox.showinfo("Stairs", "Click a first-floor transition point first.")
            return
        self._links_for_current().append(
            {
                "1st": [round(float(self.pending_first[0]), 2), round(float(self.pending_first[1]), 2)],
                "2nd": [round(float(point[0]), 2), round(float(point[1]), 2)],
            }
        )
        self.pending_first = None
        self._redraw()

    def _canvas_to_image(self, x: float, y: float) -> tuple[str, tuple[float, float]] | None:
        for floor, (ox, oy, scale) in self.display_meta.items():
            if scale <= 0:
                continue
            size = self.image_sizes.get(floor)
            if size is None:
                continue
            iw, ih = size
            px = (x - ox) / scale
            py = (y - oy) / scale
            if 0 <= px < iw and 0 <= py < ih:
                return floor, (px, py)
        return None

    def _image_to_canvas(self, floor: str, point: list[float] | tuple[float, float]) -> tuple[float, float]:
        ox, oy, scale = self.display_meta[floor]
        return ox + float(point[0]) * scale, oy + float(point[1]) * scale

    def _draw_marker(self, draw: ImageDraw.ImageDraw, point: tuple[float, float], color: tuple[int, int, int], text: str) -> None:
        x, y = point
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=color, width=3)
        draw.text((x + 9, y - 12), text, fill=color)

    def _delete_last(self) -> None:
        if self.mode_var.get() == "side_doors":
            points = self._side_doors_for_current()
            if points:
                points.pop()
        else:
            links = self._links_for_current()
            if links:
                links.pop()
        self.pending_first = None
        self._redraw()

    def _clear_current(self) -> None:
        if self.mode_var.get() == "side_doors":
            label = "side-door points"
            values = self._side_doors_for_current()
        else:
            label = "floor-transition links"
            values = self._links_for_current()
        if not values:
            return
        if not messagebox.askyesno("Clear current", f"Clear all {label} for {self.map_var.get()}?"):
            return
        values.clear()
        self.pending_first = None
        self._redraw()

    def _save(self) -> None:
        self.link_path.parent.mkdir(parents=True, exist_ok=True)
        with self.link_path.open("w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        self.side_door_path.parent.mkdir(parents=True, exist_ok=True)
        with self.side_door_path.open("w", encoding="utf-8") as f:
            json.dump(self.side_door_data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        self.status_var.set(f"Saved: {self.link_path} / {self.side_door_path}")

    @staticmethod
    def _valid_point(value: object) -> bool:
        return (
            isinstance(value, list)
            and len(value) >= 2
            and isinstance(value[0], (int, float))
            and isinstance(value[1], (int, float))
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Edit first-floor / second-floor transition links and first-floor side-door points.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config/config.json.")
    args = parser.parse_args()
    app = FloorTransitionLinkEditor(args.config)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
