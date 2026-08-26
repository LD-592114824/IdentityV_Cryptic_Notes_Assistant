from __future__ import annotations

import argparse
import json
import re
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageDraw, ImageTk


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE_ROOT = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\clean_template")
DEFAULT_TRANSITION_OUTPUT = ROOT / "config" / "nightmare_floor_transition_links.json"
DEFAULT_SIDE_DOOR_OUTPUT = ROOT / "config" / "nightmare_second_floor_side_door_entry_points.json"
DEFAULT_BASEMENT_TP_OUTPUT = ROOT / "config" / "nightmare_basement_tp_points.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
FLOOR_LABELS = {"b1": "地下室", "1st": "一楼", "2nd": "二楼"}


def load_json(path: Path, default: dict) -> dict:
    if not path.exists():
        return json.loads(json.dumps(default))
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return json.loads(json.dumps(default))
    return data if isinstance(data, dict) else json.loads(json.dumps(default))


def floor_rank(stem: str, floor: str) -> int | None:
    normalized = stem.strip().lower().replace(" ", "")
    patterns = {
        "b1": ((r"^负一楼$", 0), (r"^f-?1$", 1), (r"^b1$", 2)),
        "1st": ((r"^1楼$", 0), (r"^f1$", 1), (r".*1楼$", 2)),
        "2nd": ((r"^2楼$", 0), (r"^f2$", 1), (r".*2楼$", 2)),
    }
    for pattern, rank in patterns[floor]:
        if re.fullmatch(pattern, normalized):
            return rank
    return None


class NightmareFloorBindingEditor(tk.Tk):
    def __init__(
        self,
        template_root: Path,
        transition_output: Path,
        side_door_output: Path,
        basement_tp_output: Path,
    ) -> None:
        super().__init__()
        self.title("噩梦地图通道、侧门与地下室 TP 点标定工具")
        self.geometry("1360x900")
        self.minsize(1040, 680)
        self.template_root = template_root.resolve()
        self.transition_output = transition_output.resolve()
        self.side_door_output = side_door_output.resolve()
        self.basement_tp_output = basement_tp_output.resolve()
        self.map_directories = self._discover_maps()
        if not self.map_directories:
            raise RuntimeError(f"未找到地图模板目录：{self.template_root}")

        self.transitions = load_json(
            self.transition_output,
            {"version": 2, "profile": "nightmare", "maps": {}},
        )
        self.side_doors = load_json(
            self.side_door_output,
            {"version": 1, "profile": "nightmare", "floor": "2nd", "maps": {}},
        )
        self.basement_tp_points = load_json(
            self.basement_tp_output,
            {"version": 1, "profile": "nightmare", "floor": "b1", "maps": {}},
        )
        self.transitions.setdefault("maps", {})
        self.side_doors.setdefault("maps", {})
        self.basement_tp_points.setdefault("maps", {})

        self.map_var = tk.StringVar(value=next(iter(self.map_directories)))
        self.mode_var = tk.StringVar(value="1st_2nd")
        self.scale_var = tk.DoubleVar(value=0.86)
        self.pending_point: tuple[float, float] | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.display_meta: dict[str, tuple[int, int, float]] = {}
        self.image_sizes: dict[str, tuple[int, int]] = {}

        self._build_widgets()
        self._redraw()

    def _discover_maps(self) -> dict[str, Path]:
        result: list[tuple[int, Path]] = []
        if not self.template_root.exists():
            return {}
        for directory in self.template_root.iterdir():
            if not directory.is_dir():
                continue
            match = re.fullmatch(r"(\d+)(?:_TBD)?", directory.name, flags=re.IGNORECASE)
            if match and int(match.group(1)) != 14:
                result.append((int(match.group(1)), directory))
        maps = {f"nightmare_{number:02d}": path for number, path in sorted(result)}
        replacement = self.template_root / "14_TBD"
        if replacement.exists():
            maps["nightmare_13"] = replacement
        return maps

    def _build_widgets(self) -> None:
        toolbar = ttk.Frame(self, padding=8)
        toolbar.pack(fill="x")
        ttk.Label(toolbar, text="地图编号").pack(side="left")
        combo = ttk.Combobox(
            toolbar,
            textvariable=self.map_var,
            values=list(self.map_directories),
            state="readonly",
            width=15,
        )
        combo.pack(side="left", padx=(5, 14))
        combo.bind("<<ComboboxSelected>>", lambda _event: self._reset_and_redraw())

        ttk.Radiobutton(
            toolbar,
            text="地下室 ↔ 一楼",
            variable=self.mode_var,
            value="b1_1st",
            command=self._reset_and_redraw,
        ).pack(side="left", padx=3)
        ttk.Radiobutton(
            toolbar,
            text="一楼 ↔ 二楼",
            variable=self.mode_var,
            value="1st_2nd",
            command=self._reset_and_redraw,
        ).pack(side="left", padx=3)
        ttk.Radiobutton(
            toolbar,
            text="二楼侧门约束",
            variable=self.mode_var,
            value="side_doors_2nd",
            command=self._reset_and_redraw,
        ).pack(side="left", padx=3)
        ttk.Radiobutton(
            toolbar,
            text="地下室 TP 点约束",
            variable=self.mode_var,
            value="basement_tp",
            command=self._reset_and_redraw,
        ).pack(side="left", padx=3)

        ttk.Label(toolbar, text="缩放").pack(side="left", padx=(16, 3))
        ttk.Scale(
            toolbar,
            variable=self.scale_var,
            from_=0.45,
            to=1.2,
            length=150,
            command=lambda _value: self._redraw(),
        ).pack(side="left")
        ttk.Button(toolbar, text="删除最后一个", command=self._delete_last).pack(side="left", padx=(14, 4))
        ttk.Button(toolbar, text="清空当前模式", command=self._clear_current).pack(side="left", padx=4)
        ttk.Button(toolbar, text="保存", command=self._save).pack(side="left", padx=4)
        ttk.Button(toolbar, text="关闭", command=self.destroy).pack(side="right")

        self.status_var = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.status_var, anchor="w", padding=(8, 0)).pack(fill="x")

        frame = ttk.Frame(self)
        frame.pack(fill="both", expand=True, padx=8, pady=8)
        self.canvas = tk.Canvas(frame, bg="#070b12", highlightthickness=0)
        xscroll = ttk.Scrollbar(frame, orient="horizontal", command=self.canvas.xview)
        yscroll = ttk.Scrollbar(frame, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=xscroll.set, yscrollcommand=yscroll.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        self.canvas.bind("<Button-1>", self._handle_click)

        ttk.Label(
            self,
            text=(
                "通道绑定：先点击左侧楼层的通道点，再点击右侧对应通道点。"
                "二楼侧门约束：直接点击二楼侧门入口中心，可标注多个候选点。"
                "地下室 TP 点约束：直接点击地下室 TP 落点中心，每张图只保留一个点，标注后自动切换下一张。"
            ),
            padding=(8, 0, 8, 8),
        ).pack(fill="x")

    def _mode_floors(self) -> tuple[str, str | None]:
        if self.mode_var.get() == "b1_1st":
            return "b1", "1st"
        if self.mode_var.get() == "1st_2nd":
            return "1st", "2nd"
        if self.mode_var.get() == "basement_tp":
            return "b1", None
        return "2nd", None

    def _template_path(self, floor: str) -> Path | None:
        directory = self.map_directories[self.map_var.get()]
        candidates: list[tuple[int, str, Path]] = []
        for path in directory.iterdir():
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            rank = floor_rank(path.stem, floor)
            if rank is not None:
                candidates.append((rank, path.name.lower(), path))
        return min(candidates)[2] if candidates else None

    def _load_image(self, floor: str) -> Image.Image | None:
        path = self._template_path(floor)
        if path is None:
            return None
        try:
            with Image.open(path) as image:
                return image.convert("RGB")
        except OSError:
            return None

    def _map_transition_data(self) -> dict:
        maps = self.transitions.setdefault("maps", {})
        value = maps.setdefault(self.map_var.get(), {"b1_1st": [], "1st_2nd": []})
        if not isinstance(value, dict):
            value = {"b1_1st": [], "1st_2nd": []}
            maps[self.map_var.get()] = value
        value.setdefault("b1_1st", [])
        value.setdefault("1st_2nd", [])
        return value

    def _current_links(self) -> list[dict]:
        return self._map_transition_data()[self.mode_var.get()]

    def _current_side_doors(self) -> list[list[float]]:
        maps = self.side_doors.setdefault("maps", {})
        value = maps.setdefault(self.map_var.get(), [])
        if not isinstance(value, list):
            value = []
            maps[self.map_var.get()] = value
        return value

    def _current_basement_tp_point(self) -> list[float] | None:
        maps = self.basement_tp_points.setdefault("maps", {})
        value = maps.get(self.map_var.get())
        if self._valid_point(value):
            return [float(value[0]), float(value[1])]
        return None

    def _set_current_basement_tp_point(self, point: tuple[float, float]) -> None:
        maps = self.basement_tp_points.setdefault("maps", {})
        maps[self.map_var.get()] = [round(point[0], 2), round(point[1], 2)]

    def _advance_map(self) -> None:
        map_ids = list(self.map_directories)
        try:
            index = map_ids.index(self.map_var.get())
        except ValueError:
            return
        if index + 1 < len(map_ids):
            self.map_var.set(map_ids[index + 1])

    def _reset_and_redraw(self) -> None:
        self.pending_point = None
        self._redraw()

    def _redraw(self) -> None:
        left_floor, right_floor = self._mode_floors()
        left_image = self._load_image(left_floor)
        right_image = self._load_image(right_floor) if right_floor else None
        panel_width, panel_height, title_height = 610, 650, 38
        gap, margin = 30, 20
        scale = max(0.2, float(self.scale_var.get()))
        self.display_meta = {}
        self.image_sizes = {}

        def make_panel(image: Image.Image | None, floor: str, origin_x: int) -> Image.Image:
            panel = Image.new("RGB", (panel_width, panel_height + title_height), (17, 24, 39))
            draw = ImageDraw.Draw(panel)
            draw.rectangle((0, 0, panel_width, title_height), fill=(31, 41, 55))
            draw.text((12, 11), f"{self.map_var.get()}  {FLOOR_LABELS[floor]}", fill=(245, 245, 245))
            if image is None:
                draw.text((24, title_height + 50), "未找到该楼层模板", fill=(248, 113, 113))
                return panel
            width, height = image.size
            local_scale = min(panel_width / width, panel_height / height) * scale
            resized_width = max(1, int(width * local_scale))
            resized_height = max(1, int(height * local_scale))
            resized = image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
            x = (panel_width - resized_width) // 2
            y = title_height + (panel_height - resized_height) // 2
            panel.paste(resized, (x, y))
            self.display_meta[floor] = (origin_x + x, margin + y, local_scale)
            self.image_sizes[floor] = (width, height)
            return panel

        if right_floor is None:
            canvas_width = margin * 2 + panel_width
            left_origin = margin
        else:
            canvas_width = margin * 2 + panel_width * 2 + gap
            left_origin = margin
        canvas_height = margin * 2 + panel_height + title_height
        canvas_image = Image.new("RGB", (canvas_width, canvas_height), (3, 7, 18))
        canvas_image.paste(make_panel(left_image, left_floor, left_origin), (left_origin, margin))
        if right_floor is not None:
            right_origin = margin + panel_width + gap
            canvas_image.paste(make_panel(right_image, right_floor, right_origin), (right_origin, margin))

        draw = ImageDraw.Draw(canvas_image)
        if self.mode_var.get() == "side_doors_2nd":
            for index, point in enumerate(self._current_side_doors(), 1):
                if self._valid_point(point):
                    self._draw_marker(draw, self._image_to_canvas("2nd", point), (248, 113, 113), f"D{index}")
        elif self.mode_var.get() == "basement_tp":
            point = self._current_basement_tp_point()
            if point is not None:
                self._draw_marker(draw, self._image_to_canvas("b1", point), (167, 139, 250), "TP")
        else:
            for index, link in enumerate(self._current_links(), 1):
                first = link.get(left_floor)
                second = link.get(right_floor)
                if not self._valid_point(first) or not self._valid_point(second):
                    continue
                p1 = self._image_to_canvas(left_floor, first)
                p2 = self._image_to_canvas(right_floor, second)
                draw.line((p1, p2), fill=(34, 211, 238), width=2)
                self._draw_marker(draw, p1, (250, 204, 21), str(index))
                self._draw_marker(draw, p2, (34, 211, 238), str(index))
            if self.pending_point is not None:
                self._draw_marker(
                    draw,
                    self._image_to_canvas(left_floor, self.pending_point),
                    (250, 204, 21),
                    "P",
                )

        self.photo = ImageTk.PhotoImage(canvas_image)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.canvas.configure(scrollregion=(0, 0, canvas_width, canvas_height))
        transition_count = 0 if self.mode_var.get() in {"side_doors_2nd", "basement_tp"} else len(self._current_links())
        side_door_count = len(self._current_side_doors())
        tp_point = self._current_basement_tp_point()
        self.status_var.set(
            f"{self.map_var.get()} | 当前通道绑定 {transition_count} 组 | 二楼侧门点 {side_door_count} 个 | 地下室 TP 点 {'已标定' if tp_point else '未标定'}"
        )

    def _handle_click(self, event: tk.Event) -> None:
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        hit = self._canvas_to_image(x, y)
        if hit is None:
            return
        floor, point = hit
        left_floor, right_floor = self._mode_floors()
        if self.mode_var.get() == "side_doors_2nd":
            if floor != "2nd":
                return
            self._current_side_doors().append([round(point[0], 2), round(point[1], 2)])
            self._redraw()
            return
        if self.mode_var.get() == "basement_tp":
            if floor != "b1":
                return
            self._set_current_basement_tp_point(point)
            self._advance_map()
            self._redraw()
            return
        if floor == left_floor:
            self.pending_point = point
            self._redraw()
            return
        if floor != right_floor:
            return
        if self.pending_point is None:
            messagebox.showinfo("通道绑定", f"请先点击左侧{FLOOR_LABELS[left_floor]}的通道点。")
            return
        self._current_links().append(
            {
                left_floor: [round(self.pending_point[0], 2), round(self.pending_point[1], 2)],
                right_floor: [round(point[0], 2), round(point[1], 2)],
            }
        )
        self.pending_point = None
        self._redraw()

    def _canvas_to_image(self, x: float, y: float) -> tuple[str, tuple[float, float]] | None:
        for floor, (origin_x, origin_y, scale) in self.display_meta.items():
            width, height = self.image_sizes[floor]
            px = (x - origin_x) / scale
            py = (y - origin_y) / scale
            if 0 <= px < width and 0 <= py < height:
                return floor, (float(px), float(py))
        return None

    def _image_to_canvas(self, floor: str, point: list[float] | tuple[float, float]) -> tuple[float, float]:
        origin_x, origin_y, scale = self.display_meta[floor]
        return origin_x + float(point[0]) * scale, origin_y + float(point[1]) * scale

    @staticmethod
    def _draw_marker(
        draw: ImageDraw.ImageDraw,
        point: tuple[float, float],
        color: tuple[int, int, int],
        label: str,
    ) -> None:
        x, y = point
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline=color, width=3)
        draw.text((x + 10, y - 13), label, fill=color)

    @staticmethod
    def _valid_point(value: object) -> bool:
        return (
            isinstance(value, list)
            and len(value) >= 2
            and isinstance(value[0], (int, float))
            and isinstance(value[1], (int, float))
        )

    def _delete_last(self) -> None:
        if self.mode_var.get() == "basement_tp":
            self.basement_tp_points.setdefault("maps", {}).pop(self.map_var.get(), None)
            self.pending_point = None
            self._redraw()
            return
        values = self._current_side_doors() if self.mode_var.get() == "side_doors_2nd" else self._current_links()
        if values:
            values.pop()
        self.pending_point = None
        self._redraw()

    def _clear_current(self) -> None:
        if self.mode_var.get() == "basement_tp":
            if self._current_basement_tp_point() is None:
                return
            if messagebox.askyesno("清空确认", "确定清空当前地图的地下室 TP 点吗？"):
                self.basement_tp_points.setdefault("maps", {}).pop(self.map_var.get(), None)
                self._redraw()
            return
        values = self._current_side_doors() if self.mode_var.get() == "side_doors_2nd" else self._current_links()
        if not values:
            return
        if messagebox.askyesno("清空确认", "确定清空当前地图在当前模式下的全部标注吗？"):
            values.clear()
            self.pending_point = None
            self._redraw()

    def _save(self) -> None:
        self.transition_output.parent.mkdir(parents=True, exist_ok=True)
        self.side_door_output.parent.mkdir(parents=True, exist_ok=True)
        self.basement_tp_output.parent.mkdir(parents=True, exist_ok=True)
        with self.transition_output.open("w", encoding="utf-8") as handle:
            json.dump(self.transitions, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        with self.side_door_output.open("w", encoding="utf-8") as handle:
            json.dump(self.side_doors, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        with self.basement_tp_output.open("w", encoding="utf-8") as handle:
            json.dump(self.basement_tp_points, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        self.status_var.set(
            f"已保存：{self.transition_output.name} / {self.side_door_output.name} / {self.basement_tp_output.name}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Edit nightmare B1/1F/2F links and second-floor side-door points.")
    parser.add_argument("--template-root", type=Path, default=DEFAULT_TEMPLATE_ROOT)
    parser.add_argument("--transition-output", type=Path, default=DEFAULT_TRANSITION_OUTPUT)
    parser.add_argument("--side-door-output", type=Path, default=DEFAULT_SIDE_DOOR_OUTPUT)
    parser.add_argument("--basement-tp-output", type=Path, default=DEFAULT_BASEMENT_TP_OUTPUT)
    parser.add_argument(
        "--mode",
        choices=("b1_1st", "1st_2nd", "side_doors_2nd", "basement_tp"),
        help="Binding mode to select when the editor opens.",
    )
    parser.add_argument("--map-id", help="Map to select when the editor opens, for example nightmare_09.")
    args = parser.parse_args()
    app = NightmareFloorBindingEditor(
        args.template_root,
        args.transition_output,
        args.side_door_output,
        args.basement_tp_output,
    )
    if args.map_id and args.map_id in app.map_directories:
        app.map_var.set(args.map_id)
    if args.mode:
        app.mode_var.set(args.mode)
    app._reset_and_redraw()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
