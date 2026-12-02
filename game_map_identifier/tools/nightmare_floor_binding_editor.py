from __future__ import annotations

import argparse
import copy
import json
import re
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageTk


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE_ROOT = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\clean_template")
DEFAULT_TRANSITION_OUTPUT = ROOT / "config" / "nightmare_floor_transition_links.json"
DEFAULT_SIDE_DOOR_OUTPUT = ROOT / "config" / "nightmare_second_floor_side_door_entry_points.json"
DEFAULT_FRONT_DOOR_OUTPUT = ROOT / "config" / "nightmare_first_floor_front_door_entry_points.json"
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
        front_door_output: Path,
        basement_tp_output: Path,
    ) -> None:
        super().__init__()
        self.title("噩梦地图通道、侧门、正门与地下室 TP 点标定工具")
        self.geometry("1360x900")
        self.minsize(1040, 680)
        self.template_root = template_root.resolve()
        self.transition_output = transition_output.resolve()
        self.side_door_output = side_door_output.resolve()
        self.front_door_output = front_door_output.resolve()
        self.basement_tp_output = basement_tp_output.resolve()
        self.runtime_config = load_json(ROOT / "config" / "config.json", {})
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
        self.front_doors = load_json(
            self.front_door_output,
            {"version": 1, "profile": "nightmare", "floor": "1st", "kind": "front_door", "maps": {}},
        )
        self.basement_tp_points = load_json(
            self.basement_tp_output,
            {"version": 1, "profile": "nightmare", "floor": "b1", "maps": {}},
        )
        self.transitions.setdefault("maps", {})
        self.side_doors.setdefault("maps", {})
        self.front_doors.setdefault("maps", {})
        self.basement_tp_points.setdefault("maps", {})

        self.map_var = tk.StringVar(value=next(iter(self.map_directories)))
        self.mode_var = tk.StringVar(value="1st_2nd")
        self.scale_var = tk.DoubleVar(value=0.86)
        self.pending_point: tuple[float, float] | None = None
        self.selected_marker: dict | None = None
        self.selected_region: dict | None = None
        self.marker_hits: list[dict] = []
        self.region_hits: list[dict] = []
        self.drag_region: dict | None = None
        self.drag_start_canvas: tuple[float, float] | None = None
        self.drag_start_center: tuple[float, float] | None = None
        self.drag_start_bounds: tuple[float, float, float, float] | None = None
        self.drag_action: str | None = None
        self.drag_handle: str | None = None
        self.drag_undo_pushed = False
        self.radius_step = 5.0
        self.undo_stack: list[dict] = []
        self.undo_limit = 80
        default_size = self._default_region_size()
        self.region_width_var = tk.DoubleVar(value=default_size[0])
        self.region_height_var = tk.DoubleVar(value=default_size[1])
        self.snap_enabled_var = tk.BooleanVar(value=True)
        self.snap_threshold_var = tk.DoubleVar(value=10.0)
        self.photo: ImageTk.PhotoImage | None = None
        self.display_meta: dict[str, tuple[int, int, float]] = {}
        self.image_sizes: dict[str, tuple[int, int]] = {}
        self.edge_cache: dict[tuple[str, int], np.ndarray] = {}

        self._normalize_storage()

        self._build_widgets()
        self._redraw()

    def _discover_maps(self) -> dict[str, Path]:
        result: dict[int, Path] = {}
        if not self.template_root.exists():
            return {}
        # The main program's current clean templates use flat per-floor files.
        # Keep legacy numbered directories available for explicit custom roots.
        for directory in self.template_root.iterdir():
            if directory.is_file() and directory.suffix.lower() in IMAGE_EXTENSIONS:
                match = re.fullmatch(r"nightmare_(\d+)_(b1|1st|2nd)", directory.stem, flags=re.IGNORECASE)
                if match:
                    result[int(match.group(1))] = self.template_root
                continue
            if not directory.is_dir():
                continue
            match = re.fullmatch(r"(\d+)(?:_TBD)?", directory.name, flags=re.IGNORECASE)
            if match:
                number = int(match.group(1))
                current = result.get(number)
                if current is None or current.name.upper().endswith("_TBD"):
                    result[number] = directory
        return {f"nightmare_{number:02d}": path for number, path in sorted(result.items())}

    def _default_radius(self) -> float:
        mode = self.mode_var.get()
        if mode == "1st_2nd":
            return float(self.runtime_config.get("semantic_cv_first_second_floor_match_radius", 75.0))
        if mode in {"b1_1st", "basement_tp"}:
            return float(self.runtime_config.get("semantic_cv_first_b1_match_radius", 110.0))
        if mode == "front_door_1st":
            return float(self.runtime_config.get("semantic_cv_first_f1_front_door_match_radius", 110.0))
        return float(self.runtime_config.get("semantic_cv_first_f1_side_door_match_radius", 110.0))

    def _default_region_size(self) -> tuple[float, float]:
        size = max(2.0, self._default_radius() * 2.0)
        return size, size

    @staticmethod
    def _region_from_point_radius(point: list[float], radius: float) -> dict:
        size = max(2.0, float(radius) * 2.0)
        return {
            "center": [round(float(point[0]), 2), round(float(point[1]), 2)],
            "width": round(size, 2),
            "height": round(size, 2),
        }

    @staticmethod
    def _normalize_region(value: object, fallback_center: list[float] | None = None) -> dict | None:
        center: object = None
        width: object = None
        height: object = None
        if isinstance(value, dict):
            center = value.get("center") or value.get("point") or value.get("xy")
            width = value.get("width", value.get("w"))
            height = value.get("height", value.get("h"))
            if center is None and all(key in value for key in ("x", "y", "width", "height")):
                try:
                    width_f = float(value["width"])
                    height_f = float(value["height"])
                    center = [float(value["x"]) + width_f / 2.0, float(value["y"]) + height_f / 2.0]
                    width = width_f
                    height = height_f
                except (TypeError, ValueError):
                    center = None
        elif isinstance(value, list) and len(value) >= 4:
            center = [value[0], value[1]]
            width = value[2]
            height = value[3]
        if center is None:
            center = fallback_center
        if (
            not isinstance(center, list)
            or len(center) < 2
            or not isinstance(center[0], (int, float))
            or not isinstance(center[1], (int, float))
            or not isinstance(width, (int, float))
            or not isinstance(height, (int, float))
        ):
            return None
        width_f = max(2.0, float(width))
        height_f = max(2.0, float(height))
        return {
            "center": [round(float(center[0]), 2), round(float(center[1]), 2)],
            "width": round(width_f, 2),
            "height": round(height_f, 2),
        }

    def _normalize_regions(
        self,
        value: object,
        *,
        fallback_center: list[float],
        fallback_radius: float,
    ) -> list[dict]:
        raw_regions = value.get("regions") if isinstance(value, dict) else None
        if isinstance(value, list):
            raw_regions = value
        regions: list[dict] = []
        if isinstance(raw_regions, list):
            for item in raw_regions:
                region = self._normalize_region(item, fallback_center=fallback_center)
                if region is not None:
                    regions.append(region)
        return regions or [self._region_from_point_radius(fallback_center, fallback_radius)]

    @staticmethod
    def _point_and_radius(value: object) -> tuple[list[float] | None, float | None]:
        if (
            isinstance(value, list)
            and len(value) >= 2
            and isinstance(value[0], (int, float))
            and isinstance(value[1], (int, float))
        ):
            radius = float(value[2]) if len(value) >= 3 and isinstance(value[2], (int, float)) else None
            return [float(value[0]), float(value[1])], radius
        if isinstance(value, dict):
            point_value = value.get("point") or value.get("center") or value.get("xy")
            if (
                isinstance(point_value, list)
                and len(point_value) >= 2
                and isinstance(point_value[0], (int, float))
                and isinstance(point_value[1], (int, float))
            ):
                radius_value = value.get("radius")
                radius = float(radius_value) if isinstance(radius_value, (int, float)) else None
                return [float(point_value[0]), float(point_value[1])], radius
        return None, None

    def _normalize_point_entry(self, value: object, *, default_radius: float | None = None) -> dict | None:
        point, radius = self._point_and_radius(value)
        if point is None:
            return None
        resolved_radius = float(radius if radius is not None else (default_radius if default_radius is not None else self._default_radius()))
        return {
            "point": [round(point[0], 2), round(point[1], 2)],
            "radius": resolved_radius,
            "regions": self._normalize_regions(
                value,
                fallback_center=point,
                fallback_radius=resolved_radius,
            ),
        }

    def _normalize_transition_entry(self, item: object, *, default_radius: float | None = None) -> dict | None:
        if not isinstance(item, dict):
            return None
        normalized: dict[str, object] = {}
        radii: dict[str, float] = {}
        regions: dict[str, list[dict]] = {}
        for floor in ("b1", "1st", "2nd"):
            point, radius = self._point_and_radius(item.get(floor))
            if point is None:
                continue
            normalized[floor] = [round(point[0], 2), round(point[1], 2)]
            resolved_radius = float(radius if radius is not None else (default_radius if default_radius is not None else self._default_radius()))
            radii[floor] = resolved_radius
            regions[floor] = self._normalize_regions(
                item.get("regions", {}).get(floor) if isinstance(item.get("regions"), dict) else None,
                fallback_center=point,
                fallback_radius=resolved_radius,
            )
        if not normalized:
            return None
        normalized["radius"] = radii
        normalized["regions"] = regions
        return normalized

    def _normalize_storage(self) -> None:
        for key, default_radius in (
            ("b1_1st", float(self.runtime_config.get("semantic_cv_first_b1_match_radius", 110.0))),
            ("1st_2nd", float(self.runtime_config.get("semantic_cv_first_second_floor_match_radius", 75.0))),
        ):
            maps = self.transitions.setdefault("maps", {})
            for map_id, value in list(maps.items()):
                if not isinstance(value, dict):
                    continue
                links = value.get(key)
                if not isinstance(links, list):
                    continue
                normalized_links: list[dict] = []
                for item in links:
                    normalized = self._normalize_transition_entry(item, default_radius=default_radius)
                    if normalized is not None:
                        normalized_links.append(normalized)
                value[key] = normalized_links
        side_maps = self.side_doors.setdefault("maps", {})
        for map_id, value in list(side_maps.items()):
            if not isinstance(value, list):
                side_maps[map_id] = []
                continue
            normalized_points: list[dict] = []
            for item in value:
                normalized = self._normalize_point_entry(
                    item,
                    default_radius=float(self.runtime_config.get("semantic_cv_first_f1_side_door_match_radius", 110.0)),
                )
                if normalized is not None:
                    normalized_points.append(normalized)
            side_maps[map_id] = normalized_points
        front_maps = self.front_doors.setdefault("maps", {})
        for map_id, value in list(front_maps.items()):
            if not isinstance(value, list):
                front_maps[map_id] = []
                continue
            normalized_points: list[dict] = []
            for item in value:
                normalized = self._normalize_point_entry(
                    item,
                    default_radius=float(self.runtime_config.get("semantic_cv_first_f1_front_door_match_radius", 110.0)),
                )
                if normalized is not None:
                    normalized_points.append(normalized)
            front_maps[map_id] = normalized_points
        tp_maps = self.basement_tp_points.setdefault("maps", {})
        for map_id, value in list(tp_maps.items()):
            normalized = self._normalize_point_entry(
                value,
                default_radius=float(self.runtime_config.get("semantic_cv_first_b1_match_radius", 110.0)),
            )
            if normalized is None:
                tp_maps.pop(map_id, None)
            else:
                tp_maps[map_id] = normalized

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
            text="一楼正门约束",
            variable=self.mode_var,
            value="front_door_1st",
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
        ttk.Label(toolbar, text="W").pack(side="left", padx=(14, 3))
        ttk.Spinbox(toolbar, from_=2, to=2000, increment=2, textvariable=self.region_width_var, width=8).pack(side="left")
        ttk.Label(toolbar, text="H").pack(side="left", padx=(8, 3))
        ttk.Spinbox(toolbar, from_=2, to=2000, increment=2, textvariable=self.region_height_var, width=8).pack(side="left")
        ttk.Button(toolbar, text="应用范围尺寸", command=self._apply_selected_region_size).pack(side="left", padx=(8, 4))
        ttk.Button(toolbar, text="添加范围", command=self._add_region_to_selected_point).pack(side="left", padx=4)
        ttk.Checkbutton(toolbar, text="吸附边缘", variable=self.snap_enabled_var).pack(side="left", padx=(10, 3))
        ttk.Label(toolbar, text="阈值").pack(side="left", padx=(3, 2))
        ttk.Spinbox(toolbar, from_=0, to=80, increment=1, textvariable=self.snap_threshold_var, width=5).pack(side="left")
        ttk.Button(toolbar, text="删除最后一个", command=self._delete_last).pack(side="left", padx=(14, 4))
        ttk.Button(toolbar, text="删除选中范围", command=self._delete_selected_region).pack(side="left", padx=4)
        ttk.Button(toolbar, text="删除选中标定点", command=self._delete_selected_marker).pack(side="left", padx=4)
        ttk.Button(toolbar, text="撤回 Ctrl+Z", command=self._undo_last).pack(side="left", padx=4)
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
        self.canvas.bind("<ButtonPress-1>", self._handle_click)
        self.canvas.bind("<B1-Motion>", self._handle_drag)
        self.canvas.bind("<ButtonRelease-1>", self._handle_release)
        self.canvas.bind("<Motion>", self._handle_motion)
        self.canvas.bind("<MouseWheel>", self._handle_mouse_wheel)
        self.canvas.bind("<Button-4>", self._handle_mouse_wheel)
        self.canvas.bind("<Button-5>", self._handle_mouse_wheel)
        self.bind("<KeyPress-bracketleft>", lambda _event: self._adjust_selected_radius(-self.radius_step))
        self.bind("<KeyPress-bracketright>", lambda _event: self._adjust_selected_radius(self.radius_step))
        self.bind("<KeyPress-minus>", lambda _event: self._adjust_selected_radius(-self.radius_step))
        self.bind("<KeyPress-equal>", lambda _event: self._adjust_selected_radius(self.radius_step))
        self.bind_all("<Control-z>", self._undo_last)
        self.bind_all("<Control-Z>", self._undo_last)

        ttk.Label(
            self,
            text=(
                "通道绑定：先点击左侧楼层的通道点，再点击右侧对应通道点。"
                "二楼侧门约束：直接点击二楼侧门入口中心，可标注多个候选点。"
                "一楼正门约束：直接点击一楼正门入口中心，可标注多个候选点。"
                "地下室 TP 点约束：直接点击地下室 TP 落点中心，每张图只保留一个点，标注后自动切换下一张。"
                "点击小圆点选中标定点后可添加范围或删除该点；点击矩形选中范围后可移动、拖边角调大小，或删除该范围。Ctrl+Z 撤回上一步修改。"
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
        if self.mode_var.get() == "front_door_1st":
            return "1st", None
        return "2nd", None

    def _template_path(self, floor: str) -> Path | None:
        directory = self.map_directories[self.map_var.get()]
        number = int(self.map_var.get().rsplit("_", 1)[1])
        for stem in (f"nightmare_{number:02d}_{floor}", f"nightmare_{number}_{floor}"):
            for extension in (".png", ".jpg", ".jpeg"):
                path = self.template_root / f"{stem}{extension}"
                if path.is_file():
                    return path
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

    def _current_front_doors(self) -> list[list[float]]:
        maps = self.front_doors.setdefault("maps", {})
        value = maps.setdefault(self.map_var.get(), [])
        if not isinstance(value, list):
            value = []
            maps[self.map_var.get()] = value
        return value

    def _current_basement_tp_entry(self) -> dict | None:
        maps = self.basement_tp_points.setdefault("maps", {})
        value = maps.get(self.map_var.get())
        if isinstance(value, dict) and self._valid_point(value.get("point")):
            return value
        normalized = self._normalize_point_entry(value)
        if normalized is None:
            return None
        maps[self.map_var.get()] = normalized
        return normalized

    def _current_basement_tp_point(self) -> list[float] | None:
        entry = self._current_basement_tp_entry()
        if entry is None:
            return None
        point = entry.get("point")
        return [float(point[0]), float(point[1])] if self._valid_point(point) else None

    def _set_current_basement_tp_point(self, point: tuple[float, float]) -> None:
        maps = self.basement_tp_points.setdefault("maps", {})
        maps[self.map_var.get()] = {
            "point": [round(point[0], 2), round(point[1], 2)],
            "radius": self._default_radius(),
            "regions": [self._region_from_point_radius([float(point[0]), float(point[1])], self._default_radius())],
        }

    def _set_current_basement_tp_radius(self, radius: float) -> None:
        entry = self._current_basement_tp_entry()
        if entry is None:
            return
        entry["radius"] = max(1.0, float(radius))
        point = entry.get("point")
        if self._valid_point(point):
            entry["regions"] = [self._region_from_point_radius([float(point[0]), float(point[1])], float(entry["radius"]))]

    def _point_radius_from_entry(self, entry: object, default_radius: float | None = None) -> tuple[list[float] | None, float]:
        point, radius = self._point_and_radius(entry)
        if point is None:
            return None, float(default_radius if default_radius is not None else self._default_radius())
        return point, float(radius if radius is not None else (default_radius if default_radius is not None else self._default_radius()))

    @classmethod
    def _transition_endpoint_point_and_radius(cls, item: object, floor: str) -> tuple[list[float] | None, float | None]:
        if not isinstance(item, dict):
            return None, None
        point, radius = cls._point_and_radius(item.get(floor))
        if point is None:
            return None, None
        if radius is None:
            raw_radius = item.get("radius")
            if isinstance(raw_radius, (int, float)):
                radius = float(raw_radius)
            elif isinstance(raw_radius, dict):
                candidate = raw_radius.get(floor)
                if isinstance(candidate, (int, float)):
                    radius = float(candidate)
        return point, radius

    def _point_regions_from_entry(self, entry: object, default_radius: float | None = None) -> tuple[list[float] | None, float, list[dict]]:
        point, radius = self._point_radius_from_entry(entry, default_radius)
        if point is None:
            return None, float(default_radius if default_radius is not None else self._default_radius()), []
        resolved_radius = float(radius if radius is not None else (default_radius if default_radius is not None else self._default_radius()))
        raw_regions = entry.get("regions") if isinstance(entry, dict) else None
        regions: list[dict] = []
        if isinstance(raw_regions, list):
            for item in raw_regions:
                region = self._normalize_region(item, fallback_center=point)
                if region is not None:
                    regions.append(region)
        if not regions:
            regions = [self._region_from_point_radius(point, resolved_radius)]
            if isinstance(entry, dict):
                entry["regions"] = regions
        return point, resolved_radius, regions

    def _transition_point_regions_from_entry(self, link: object, floor: str) -> tuple[list[float] | None, float, list[dict]]:
        if not isinstance(link, dict):
            return None, self._default_radius(), []
        point, radius = self._transition_endpoint_point_and_radius(link, floor)
        if point is None:
            return None, float(self._default_radius()), []
        resolved_radius = float(radius if radius is not None else self._default_radius())
        raw_regions = link.get("regions")
        regions: list[dict] = []
        if isinstance(raw_regions, dict):
            floor_regions = raw_regions.get(floor)
            if isinstance(floor_regions, list):
                for item in floor_regions:
                    region = self._normalize_region(item, fallback_center=point)
                    if region is not None:
                        regions.append(region)
        if not regions:
            regions = [self._region_from_point_radius(point, resolved_radius)]
            raw_regions = link.setdefault("regions", {})
            if isinstance(raw_regions, dict):
                raw_regions[floor] = regions
        return point, resolved_radius, regions

    @staticmethod
    def _region_bounds(region: dict) -> tuple[float, float, float, float] | None:
        center = region.get("center")
        width = region.get("width")
        height = region.get("height")
        if (
            isinstance(center, list)
            and len(center) >= 2
            and isinstance(center[0], (int, float))
            and isinstance(center[1], (int, float))
            and isinstance(width, (int, float))
            and isinstance(height, (int, float))
        ):
            half_w = max(1.0, float(width)) / 2.0
            half_h = max(1.0, float(height)) / 2.0
            return (
                float(center[0]) - half_w,
                float(center[1]) - half_h,
                float(center[0]) + half_w,
                float(center[1]) + half_h,
            )
        return None

    def _set_selected_region(self, marker: dict | None, region: dict | None) -> None:
        self.selected_marker = marker
        self.selected_region = region
        if region is not None:
            width = region.get("width")
            height = region.get("height")
            if isinstance(width, (int, float)):
                self.region_width_var.set(float(width))
            if isinstance(height, (int, float)):
                self.region_height_var.set(float(height))

    def _selected_marker_entry(self) -> tuple[str, object, object] | None:
        if not self.selected_marker:
            return None
        kind = self.selected_marker.get("kind")
        index = self.selected_marker.get("index")
        floor = self.selected_marker.get("floor")
        if kind == "side_door":
            entries = self._current_side_doors()
            if isinstance(index, int) and 0 <= index < len(entries):
                return kind, entries[index], index
        elif kind == "front_door":
            entries = self._current_front_doors()
            if isinstance(index, int) and 0 <= index < len(entries):
                return kind, entries[index], index
        elif kind == "basement_tp":
            entry = self._current_basement_tp_entry()
            if entry is not None:
                return kind, entry, 0
        elif kind == "transition":
            links = self._current_links()
            if isinstance(index, int) and 0 <= index < len(links):
                link = links[index]
                return kind, link, floor
        return None

    def _region_entry_by_ref(self, region_ref: tuple[object, ...]) -> tuple[object | None, list[dict] | None, int | None]:
        if not region_ref:
            return None, None, None
        kind = region_ref[0]
        if kind in {"side_door", "front_door"} and len(region_ref) >= 3:
            index = region_ref[1]
            region_index = region_ref[2]
            entries = self._current_front_doors() if kind == "front_door" else self._current_side_doors()
            if isinstance(index, int) and isinstance(region_index, int) and 0 <= index < len(entries):
                entry = entries[index]
                regions = entry.get("regions") if isinstance(entry, dict) else None
                if isinstance(regions, list) and 0 <= region_index < len(regions):
                    return entry, regions, region_index
        elif kind == "basement_tp" and len(region_ref) >= 2:
            region_index = region_ref[1]
            entry = self._current_basement_tp_entry()
            if entry is not None:
                regions = entry.get("regions") if isinstance(entry, dict) else None
                if isinstance(regions, list) and isinstance(region_index, int) and 0 <= region_index < len(regions):
                    return entry, regions, region_index
        elif kind == "transition" and len(region_ref) >= 4:
            index = region_ref[1]
            floor = region_ref[2]
            region_index = region_ref[3]
            links = self._current_links()
            if isinstance(index, int) and isinstance(region_index, int) and 0 <= index < len(links):
                link = links[index]
                regions = link.get("regions") if isinstance(link, dict) else None
                if isinstance(regions, dict):
                    floor_regions = regions.get(floor)
                    if isinstance(floor_regions, list) and 0 <= region_index < len(floor_regions):
                        return link, floor_regions, region_index
        return None, None, None

    def _update_region_entry(self, region_ref: tuple[object, ...], *, center: tuple[float, float] | None = None, width: float | None = None, height: float | None = None) -> None:
        entry, regions, region_index = self._region_entry_by_ref(region_ref)
        if entry is None or regions is None or region_index is None:
            return
        region = regions[region_index]
        if not isinstance(region, dict):
            return
        if center is not None:
            region["center"] = [round(float(center[0]), 2), round(float(center[1]), 2)]
        if width is not None:
            region["width"] = round(max(2.0, float(width)), 2)
        if height is not None:
            region["height"] = round(max(2.0, float(height)), 2)

    def _first_region_ref_for_marker(self, marker: dict | None) -> tuple[object, ...] | None:
        if marker is None:
            return None
        kind = marker.get("kind")
        index = marker.get("index")
        floor = marker.get("floor")
        if kind in {"side_door", "front_door"} and isinstance(index, int):
            return (kind, index, 0)
        if kind == "basement_tp":
            return ("basement_tp", 0)
        if kind == "transition" and isinstance(index, int) and isinstance(floor, str):
            return ("transition", index, floor, 0)
        return None

    def _delete_region_entry(self, region_ref: tuple[object, ...]) -> bool:
        entry, regions, region_index = self._region_entry_by_ref(region_ref)
        if entry is None or regions is None or region_index is None:
            return False
        if len(regions) <= 1:
            return False
        del regions[region_index]
        if region_ref[0] == "transition" and isinstance(entry, dict):
            floor = region_ref[2]
            if not regions:
                raw_regions = entry.get("regions")
                if isinstance(raw_regions, dict):
                    raw_regions.pop(floor, None)
            if isinstance(entry.get("regions"), dict) and not entry.get("regions"):
                entry.pop("regions", None)
        return True

    def _snapshot_state(self) -> dict:
        return {
            "transitions": copy.deepcopy(self.transitions),
            "side_doors": copy.deepcopy(self.side_doors),
            "front_doors": copy.deepcopy(self.front_doors),
            "basement_tp_points": copy.deepcopy(self.basement_tp_points),
            "map": self.map_var.get(),
            "mode": self.mode_var.get(),
            "pending_point": copy.deepcopy(self.pending_point),
        }

    def _push_undo(self) -> None:
        self.undo_stack.append(self._snapshot_state())
        if len(self.undo_stack) > self.undo_limit:
            del self.undo_stack[0 : len(self.undo_stack) - self.undo_limit]

    def _undo_last(self, _event: tk.Event | None = None) -> str:
        if not self.undo_stack:
            self.status_var.set("没有可撤回的操作")
            return "break"
        state = self.undo_stack.pop()
        self.transitions = copy.deepcopy(state["transitions"])
        self.side_doors = copy.deepcopy(state["side_doors"])
        self.front_doors = copy.deepcopy(state.get("front_doors", {"version": 1, "profile": "nightmare", "floor": "1st", "kind": "front_door", "maps": {}}))
        self.basement_tp_points = copy.deepcopy(state["basement_tp_points"])
        if state.get("map") in self.map_directories:
            self.map_var.set(state["map"])
        if state.get("mode") in {"b1_1st", "1st_2nd", "side_doors_2nd", "front_door_1st", "basement_tp"}:
            self.mode_var.set(state["mode"])
        self.pending_point = copy.deepcopy(state.get("pending_point"))
        self.selected_marker = None
        self.selected_region = None
        self.drag_region = None
        self.drag_start_canvas = None
        self.drag_start_center = None
        self.drag_start_bounds = None
        self.drag_action = None
        self.drag_handle = None
        self.drag_undo_pushed = False
        self._redraw()
        self.status_var.set(f"已撤回上一步操作 | 剩余可撤回 {len(self.undo_stack)} 步")
        return "break"

    def _add_region_to_selected_point(self) -> None:
        marker_entry = self._selected_marker_entry()
        if marker_entry is None:
            messagebox.showinfo("范围", "请先选中一个标定点，再添加矩形范围。")
            return
        self._push_undo()
        kind, entry, extra = marker_entry
        width = max(2.0, float(self.region_width_var.get()))
        height = max(2.0, float(self.region_height_var.get()))
        if kind in {"side_door", "front_door", "basement_tp"}:
            point = entry.get("point") if isinstance(entry, dict) else None
            if not self._valid_point(point):
                return
            regions = entry.setdefault("regions", [])
            if not isinstance(regions, list):
                regions = []
                entry["regions"] = regions
            regions.append(
                {
                    "center": [round(float(point[0]), 2), round(float(point[1]), 2)],
                    "width": round(width, 2),
                    "height": round(height, 2),
                }
            )
        elif kind == "transition":
            floor = extra
            point = entry.get(floor) if isinstance(entry, dict) else None
            if not self._valid_point(point):
                return
            regions = entry.setdefault("regions", {})
            if not isinstance(regions, dict):
                regions = {}
                entry["regions"] = regions
            floor_regions = regions.setdefault(floor, [])
            if not isinstance(floor_regions, list):
                floor_regions = []
                regions[floor] = floor_regions
            floor_regions.append(
                {
                    "center": [round(float(point[0]), 2), round(float(point[1]), 2)],
                    "width": round(width, 2),
                    "height": round(height, 2),
                }
            )
        self._redraw()

    def _apply_selected_region_size(self) -> None:
        if self.selected_region is None:
            region_ref = self._first_region_ref_for_marker(self.selected_marker)
            if region_ref is None:
                return
            self.selected_region = dict(self.selected_marker)
            self.selected_region["region_index"] = 0
            self.selected_region["region_ref"] = region_ref
        if self.selected_region is None:
            return
        width = max(2.0, float(self.region_width_var.get()))
        height = max(2.0, float(self.region_height_var.get()))
        region_ref = self.selected_region.get("region_ref")
        if isinstance(region_ref, tuple):
            self._push_undo()
            self._update_region_entry(region_ref, width=width, height=height)
        self._redraw()

    def _delete_selected_region(self) -> None:
        if self.selected_region is not None:
            region_ref = self.selected_region.get("region_ref")
            _entry, regions, _region_index = self._region_entry_by_ref(region_ref) if isinstance(region_ref, tuple) else (None, None, None)
            if isinstance(region_ref, tuple) and regions is not None and len(regions) > 1:
                self._push_undo()
            if isinstance(region_ref, tuple) and self._delete_region_entry(region_ref):
                self.selected_region = None
                self._redraw()
                self.status_var.set("已删除选中范围")
            elif isinstance(region_ref, tuple) and regions is not None and len(regions) <= 1:
                self.status_var.set("该标定点只剩一个范围；如需删除点请点“删除选中标定点”")
            return

    def _delete_selected_marker(self) -> None:
        if self.selected_marker is None:
            return
        self._push_undo()
        kind = self.selected_marker.get("kind")
        index = self.selected_marker.get("index")
        if kind == "side_door":
            entries = self._current_side_doors()
            if isinstance(index, int) and 0 <= index < len(entries):
                entries.pop(index)
        elif kind == "front_door":
            entries = self._current_front_doors()
            if isinstance(index, int) and 0 <= index < len(entries):
                entries.pop(index)
        elif kind == "basement_tp":
            self.basement_tp_points.setdefault("maps", {}).pop(self.map_var.get(), None)
        elif kind == "transition":
            links = self._current_links()
            if isinstance(index, int) and 0 <= index < len(links):
                links.pop(index)
        self.pending_point = None
        self.selected_marker = None
        self.selected_region = None
        self._redraw()

    def _delete_selected(self) -> None:
        had_region = self.selected_region is not None
        self._delete_selected_region()
        if not had_region:
            self._delete_selected_marker()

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
        self.selected_marker = None
        self.selected_region = None
        self.drag_region = None
        self.drag_start_canvas = None
        self.drag_start_center = None
        self.drag_start_bounds = None
        self.drag_action = None
        self.drag_handle = None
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
        self.marker_hits = []
        self.region_hits = []
        if self.mode_var.get() == "side_doors_2nd":
            for index, entry in enumerate(self._current_side_doors()):
                point, radius, regions = self._point_regions_from_entry(entry, self._default_radius())
                if point is None:
                    continue
                p = self._image_to_canvas("2nd", point)
                selected = bool(
                    self.selected_marker
                    and self.selected_marker.get("kind") == "side_door"
                    and self.selected_marker.get("index") == index
                )
                for region_index, region in enumerate(regions):
                    canvas_bounds = self._region_to_canvas_bounds("2nd", region)
                    if canvas_bounds is not None:
                        self._register_region(
                            kind="side_door",
                            map_id=self.map_var.get(),
                            floor="2nd",
                            index=index,
                            region_index=region_index,
                            canvas_bounds=canvas_bounds,
                            point_ref=("side_door", index),
                            region_ref=("side_door", index, region_index),
                        )
                    self._draw_region_rect(
                        draw,
                        "2nd",
                        region,
                        color=(248, 113, 113),
                        selected=selected and self.selected_region is not None and self.selected_region.get("kind") == "side_door" and self.selected_region.get("index") == index and self.selected_region.get("region_index") == region_index,
                    )
                self._draw_marker(draw, p, (248, 113, 113), f"D{index + 1} r={int(round(radius))}", selected=selected)
                self._register_marker(
                    kind="side_door",
                    map_id=self.map_var.get(),
                    floor="2nd",
                    index=index,
                    canvas_point=p,
                    radius=radius,
                    point_ref=("side_door", index),
                )
        elif self.mode_var.get() == "front_door_1st":
            for index, entry in enumerate(self._current_front_doors()):
                point, radius, regions = self._point_regions_from_entry(entry, self._default_radius())
                if point is None:
                    continue
                p = self._image_to_canvas("1st", point)
                selected = bool(
                    self.selected_marker
                    and self.selected_marker.get("kind") == "front_door"
                    and self.selected_marker.get("index") == index
                )
                for region_index, region in enumerate(regions):
                    canvas_bounds = self._region_to_canvas_bounds("1st", region)
                    if canvas_bounds is not None:
                        self._register_region(
                            kind="front_door",
                            map_id=self.map_var.get(),
                            floor="1st",
                            index=index,
                            region_index=region_index,
                            canvas_bounds=canvas_bounds,
                            point_ref=("front_door", index),
                            region_ref=("front_door", index, region_index),
                        )
                    self._draw_region_rect(
                        draw,
                        "1st",
                        region,
                        color=(74, 222, 128),
                        selected=selected and self.selected_region is not None and self.selected_region.get("kind") == "front_door" and self.selected_region.get("index") == index and self.selected_region.get("region_index") == region_index,
                    )
                self._draw_marker(draw, p, (74, 222, 128), f"F{index + 1} r={int(round(radius))}", selected=selected)
                self._register_marker(
                    kind="front_door",
                    map_id=self.map_var.get(),
                    floor="1st",
                    index=index,
                    canvas_point=p,
                    radius=radius,
                    point_ref=("front_door", index),
                )
        elif self.mode_var.get() == "basement_tp":
            entry = self._current_basement_tp_entry()
            if entry is not None:
                point = entry.get("point")
                radius = float(entry.get("radius", self._default_radius()))
                if self._valid_point(point):
                    p = self._image_to_canvas("b1", point)
                    selected = bool(self.selected_marker and self.selected_marker.get("kind") == "basement_tp")
                    _point, _radius, regions = self._point_regions_from_entry(entry, self._default_radius())
                    for region_index, region in enumerate(regions):
                        canvas_bounds = self._region_to_canvas_bounds("b1", region)
                        if canvas_bounds is not None:
                            self._register_region(
                                kind="basement_tp",
                                map_id=self.map_var.get(),
                                floor="b1",
                                index=0,
                                region_index=region_index,
                                canvas_bounds=canvas_bounds,
                                point_ref=("basement_tp", 0),
                                region_ref=("basement_tp", region_index),
                            )
                        self._draw_region_rect(
                            draw,
                            "b1",
                            region,
                            color=(167, 139, 250),
                            selected=selected and self.selected_region is not None and self.selected_region.get("kind") == "basement_tp" and self.selected_region.get("region_index") == region_index,
                        )
                    self._draw_marker(draw, p, (167, 139, 250), f"TP r={int(round(radius))}", selected=selected)
                    self._register_marker(
                        kind="basement_tp",
                        map_id=self.map_var.get(),
                        floor="b1",
                        index=0,
                        canvas_point=p,
                        radius=radius,
                        point_ref=("basement_tp", 0),
                    )
        else:
            for index, link in enumerate(self._current_links()):
                first = link.get(left_floor)
                second = link.get(right_floor)
                radii = link.get("radius", {})
                if not self._valid_point(first) or not self._valid_point(second):
                    continue
                p1 = self._image_to_canvas(left_floor, first)
                p2 = self._image_to_canvas(right_floor, second)
                draw.line((p1, p2), fill=(34, 211, 238), width=2)
                r1 = float(radii.get(left_floor, self._default_radius())) if isinstance(radii, dict) else self._default_radius()
                r2 = float(radii.get(right_floor, self._default_radius())) if isinstance(radii, dict) else self._default_radius()
                selected_left = bool(
                    self.selected_marker
                    and self.selected_marker.get("kind") == "transition"
                    and self.selected_marker.get("index") == index
                    and self.selected_marker.get("floor") == left_floor
                )
                selected_right = bool(
                    self.selected_marker
                    and self.selected_marker.get("kind") == "transition"
                    and self.selected_marker.get("index") == index
                    and self.selected_marker.get("floor") == right_floor
                )
                _left_point, _left_radius, left_regions = self._transition_point_regions_from_entry(link, left_floor)
                _right_point, _right_radius, right_regions = self._transition_point_regions_from_entry(link, right_floor)
                for region_index, region in enumerate(left_regions):
                    canvas_bounds = self._region_to_canvas_bounds(left_floor, region)
                    if canvas_bounds is not None:
                        self._register_region(
                            kind="transition",
                            map_id=self.map_var.get(),
                            floor=left_floor,
                            index=index,
                            region_index=region_index,
                            canvas_bounds=canvas_bounds,
                            point_ref=("transition", index, left_floor),
                            region_ref=("transition", index, left_floor, region_index),
                        )
                    self._draw_region_rect(
                        draw,
                        left_floor,
                        region,
                        color=(250, 204, 21),
                        selected=selected_left and self.selected_region is not None and self.selected_region.get("kind") == "transition" and self.selected_region.get("index") == index and self.selected_region.get("floor") == left_floor and self.selected_region.get("region_index") == region_index,
                    )
                for region_index, region in enumerate(right_regions):
                    canvas_bounds = self._region_to_canvas_bounds(right_floor, region)
                    if canvas_bounds is not None:
                        self._register_region(
                            kind="transition",
                            map_id=self.map_var.get(),
                            floor=right_floor,
                            index=index,
                            region_index=region_index,
                            canvas_bounds=canvas_bounds,
                            point_ref=("transition", index, right_floor),
                            region_ref=("transition", index, right_floor, region_index),
                        )
                    self._draw_region_rect(
                        draw,
                        right_floor,
                        region,
                        color=(34, 211, 238),
                        selected=selected_right and self.selected_region is not None and self.selected_region.get("kind") == "transition" and self.selected_region.get("index") == index and self.selected_region.get("floor") == right_floor and self.selected_region.get("region_index") == region_index,
                    )
                self._draw_marker(draw, p1, (250, 204, 21), f"{index + 1}:{left_floor} r={int(round(r1))}", selected=selected_left)
                self._draw_marker(draw, p2, (34, 211, 238), f"{index + 1}:{right_floor} r={int(round(r2))}", selected=selected_right)
                self._register_marker(
                    kind="transition",
                    map_id=self.map_var.get(),
                    floor=left_floor,
                    index=index,
                    canvas_point=p1,
                    radius=r1,
                    point_ref=("transition", index, left_floor),
                )
                self._register_marker(
                    kind="transition",
                    map_id=self.map_var.get(),
                    floor=right_floor,
                    index=index,
                    canvas_point=p2,
                    radius=r2,
                    point_ref=("transition", index, right_floor),
                )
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
        transition_count = 0 if self.mode_var.get() in {"side_doors_2nd", "front_door_1st", "basement_tp"} else len(self._current_links())
        side_door_count = len(self._current_side_doors())
        front_door_count = len(self._current_front_doors())
        tp_point = self._current_basement_tp_point()
        selected_text = ""
        if self.selected_marker is not None:
            selected_text = (
                f" | 已选 {self.selected_marker.get('kind')} "
                f"{self.selected_marker.get('floor')} #{self.selected_marker.get('index', 0) + 1}"
            )
        if self.selected_region is not None:
            selected_text += f" 范围#{self.selected_region.get('region_index', 0) + 1}"
        self.status_var.set(
            f"{self.map_var.get()} | 当前通道绑定 {transition_count} 组 | 二楼侧门点 {side_door_count} 个 | 一楼正门点 {front_door_count} 个 | 地下室 TP 点 {'已标定' if tp_point else '未标定'}{selected_text}"
        )

    def _handle_click(self, event: tk.Event) -> None:
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        marker = self._find_marker_at(x, y)
        if marker is not None:
            self._set_selected_region(marker, None)
            self._redraw()
            return
        region_hit = self._find_region_at(x, y)
        if region_hit is not None:
            self._set_selected_region(
                {
                    "kind": region_hit["kind"],
                    "map_id": region_hit["map_id"],
                    "floor": region_hit["floor"],
                    "index": region_hit["index"],
                },
                {
                    "kind": region_hit["kind"],
                    "index": region_hit["index"],
                    "floor": region_hit["floor"],
                    "region_index": region_hit["region_index"],
                    "region_ref": region_hit["region_ref"],
                },
            )
            self.drag_region = region_hit
            self.drag_start_canvas = (x, y)
            self.drag_action = region_hit.get("drag_action")
            self.drag_handle = region_hit.get("drag_handle")
            self.drag_undo_pushed = False
            _entry, regions, region_index = self._region_entry_by_ref(region_hit["region_ref"])
            self.drag_start_center = None
            self.drag_start_bounds = None
            if regions is not None and region_index is not None:
                bounds = self._region_bounds(regions[region_index])
                if bounds is not None:
                    self.drag_start_center = ((bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0)
                    self.drag_start_bounds = bounds
            self._redraw()
            return
        hit = self._canvas_to_image(x, y)
        if hit is None:
            return
        floor, point = hit
        left_floor, right_floor = self._mode_floors()
        if self.mode_var.get() == "side_doors_2nd":
            if floor != "2nd":
                return
            self._push_undo()
            new_index = len(self._current_side_doors())
            self._current_side_doors().append(
                {
                    "point": [round(point[0], 2), round(point[1], 2)],
                    "radius": self._default_radius(),
                    "regions": [self._region_from_point_radius([float(point[0]), float(point[1])], self._default_radius())],
                }
            )
            self.selected_marker = {
                "kind": "side_door",
                "map_id": self.map_var.get(),
                "floor": "2nd",
                "index": new_index,
            }
            self.selected_region = None
            self._redraw()
            return
        if self.mode_var.get() == "front_door_1st":
            if floor != "1st":
                return
            self._push_undo()
            new_index = len(self._current_front_doors())
            self._current_front_doors().append(
                {
                    "point": [round(point[0], 2), round(point[1], 2)],
                    "radius": self._default_radius(),
                    "regions": [self._region_from_point_radius([float(point[0]), float(point[1])], self._default_radius())],
                }
            )
            self.selected_marker = {
                "kind": "front_door",
                "map_id": self.map_var.get(),
                "floor": "1st",
                "index": new_index,
            }
            self.selected_region = None
            self._redraw()
            return
        if self.mode_var.get() == "basement_tp":
            if floor != "b1":
                return
            self._push_undo()
            self._set_current_basement_tp_point(point)
            self._advance_map()
            self.selected_marker = None
            self.selected_region = None
            self._redraw()
            return
        if floor == left_floor:
            self._push_undo()
            self.pending_point = point
            self.selected_marker = None
            self.selected_region = None
            self._redraw()
            return
        if floor != right_floor:
            return
        if self.pending_point is None:
            messagebox.showinfo("通道绑定", f"请先点击左侧{FLOOR_LABELS[left_floor]}的通道点。")
            return
        new_index = len(self._current_links())
        self._push_undo()
        self._current_links().append(
            {
                left_floor: [round(self.pending_point[0], 2), round(self.pending_point[1], 2)],
                right_floor: [round(point[0], 2), round(point[1], 2)],
                "radius": {
                    left_floor: self._default_radius(),
                    right_floor: self._default_radius(),
                },
                "regions": {
                    left_floor: [self._region_from_point_radius([float(self.pending_point[0]), float(self.pending_point[1])], self._default_radius())],
                    right_floor: [self._region_from_point_radius([float(point[0]), float(point[1])], self._default_radius())],
                },
            }
        )
        self.pending_point = None
        self.selected_marker = {
            "kind": "transition",
            "map_id": self.map_var.get(),
            "floor": right_floor,
            "index": new_index,
        }
        self.selected_region = None
        self._redraw()

    def _handle_drag(self, event: tk.Event) -> None:
        if self.drag_region is None or self.drag_start_canvas is None or self.drag_start_bounds is None:
            return
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        dx = x - self.drag_start_canvas[0]
        dy = y - self.drag_start_canvas[1]
        region_ref = self.drag_region.get("region_ref")
        if not isinstance(region_ref, tuple):
            return
        entry, regions, region_index = self._region_entry_by_ref(region_ref)
        if entry is None or regions is None or region_index is None:
            return
        floor = self.drag_region["floor"]
        _origin_x, _origin_y, scale = self.display_meta[floor]
        if not self.drag_undo_pushed:
            self._push_undo()
            self.drag_undo_pushed = True
        image_dx = dx / scale
        image_dy = dy / scale
        x0, y0, x1, y1 = self.drag_start_bounds
        if self.drag_action == "resize":
            handle = self.drag_handle or ""
            if "w" in handle:
                x0 += image_dx
            if "e" in handle:
                x1 += image_dx
            if "n" in handle:
                y0 += image_dy
            if "s" in handle:
                y1 += image_dy
            min_size = 2.0
            if x1 - x0 < min_size:
                if "w" in handle:
                    x0 = x1 - min_size
                else:
                    x1 = x0 + min_size
            if y1 - y0 < min_size:
                if "n" in handle:
                    y0 = y1 - min_size
                else:
                    y1 = y0 + min_size
            new_bounds = (x0, y0, x1, y1)
        else:
            new_bounds = (x0 + image_dx, y0 + image_dy, x1 + image_dx, y1 + image_dy)
        new_bounds = self._clamp_bounds_to_image(floor, new_bounds)
        new_bounds = self._snap_bounds(floor, new_bounds, handle=self.drag_handle if self.drag_action == "resize" else None)
        new_bounds = self._clamp_bounds_to_image(floor, new_bounds)
        self._update_region_from_bounds(region_ref, new_bounds)
        self._redraw()

    def _handle_release(self, _event: tk.Event) -> None:
        self.drag_region = None
        self.drag_start_canvas = None
        self.drag_start_center = None
        self.drag_start_bounds = None
        self.drag_action = None
        self.drag_handle = None
        self.drag_undo_pushed = False

    def _handle_motion(self, event: tk.Event) -> None:
        if self.drag_region is not None:
            return
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        cursor = ""
        marker = self._find_marker_at(x, y)
        if marker is not None:
            cursor = "hand2"
        hit = None if marker is not None else self._find_region_at(x, y)
        if hit is not None:
            handle = hit.get("drag_handle")
            if handle in {"nw", "se"}:
                cursor = "size_nw_se"
            elif handle in {"ne", "sw"}:
                cursor = "size_ne_sw"
            elif handle in {"n", "s"}:
                cursor = "size_ns"
            elif handle in {"e", "w"}:
                cursor = "size_we"
            elif hit.get("drag_action") == "move":
                cursor = "fleur"
        try:
            self.canvas.configure(cursor=cursor)
        except tk.TclError:
            self.canvas.configure(cursor="")

    def _handle_mouse_wheel(self, event: tk.Event) -> None:
        if getattr(event, "delta", 0) > 0 or getattr(event, "num", None) == 4:
            self._adjust_selected_radius(self.radius_step)
        elif getattr(event, "delta", 0) < 0 or getattr(event, "num", None) == 5:
            self._adjust_selected_radius(-self.radius_step)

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

    def _draw_radius_circle(
        self,
        draw: ImageDraw.ImageDraw,
        point: tuple[float, float],
        radius: float,
        color: tuple[int, int, int],
        *,
        selected: bool = False,
    ) -> None:
        x, y = point
        r = max(1.0, float(radius))
        outline = color if not selected else (255, 255, 255)
        width = 2 if not selected else 3
        draw.ellipse((x - r, y - r, x + r, y + r), outline=outline, width=width)

    def _draw_region_rect(
        self,
        draw: ImageDraw.ImageDraw,
        floor: str,
        region: dict,
        *,
        color: tuple[int, int, int],
        selected: bool = False,
    ) -> None:
        bounds = self._region_to_canvas_bounds(floor, region)
        if bounds is None:
            return
        x0, y0, x1, y1 = bounds
        outline = (255, 255, 255) if selected else color
        width = 3 if selected else 2
        draw.rectangle((x0, y0, x1, y1), outline=outline, width=width)
        if selected:
            handle_size = 5
            for hx, hy in (
                (x0, y0),
                ((x0 + x1) / 2.0, y0),
                (x1, y0),
                (x1, (y0 + y1) / 2.0),
                (x1, y1),
                ((x0 + x1) / 2.0, y1),
                (x0, y1),
                (x0, (y0 + y1) / 2.0),
            ):
                draw.rectangle(
                    (hx - handle_size, hy - handle_size, hx + handle_size, hy + handle_size),
                    fill=(255, 255, 255),
                    outline=(15, 23, 42),
                    width=1,
                )

    def _region_to_canvas_bounds(self, floor: str, region: dict) -> tuple[float, float, float, float] | None:
        bounds = self._region_bounds(region)
        if bounds is None or floor not in self.display_meta:
            return None
        origin_x, origin_y, scale = self.display_meta[floor]
        x0, y0, x1, y1 = bounds
        return (
            origin_x + x0 * scale,
            origin_y + y0 * scale,
            origin_x + x1 * scale,
            origin_y + y1 * scale,
        )

    def _template_edge_array(self, floor: str) -> np.ndarray | None:
        path = self._template_path(floor)
        if path is None:
            return None
        try:
            key = (str(path.resolve()), int(path.stat().st_mtime_ns))
        except OSError:
            return None
        cached = self.edge_cache.get(key)
        if cached is not None:
            return cached
        try:
            with Image.open(path) as image:
                gray = image.convert("L")
        except OSError:
            return None
        edges = gray.filter(ImageFilter.FIND_EDGES)
        arr = np.asarray(edges, dtype=np.uint8)
        if arr.size == 0:
            return None
        threshold = max(12.0, float(np.percentile(arr, 88)))
        mask = arr >= threshold
        self.edge_cache[key] = mask
        return mask

    @staticmethod
    def _bounds_to_region(bounds: tuple[float, float, float, float]) -> dict:
        x0, y0, x1, y1 = bounds
        return {
            "center": [round((x0 + x1) / 2.0, 2), round((y0 + y1) / 2.0, 2)],
            "width": round(max(2.0, x1 - x0), 2),
            "height": round(max(2.0, y1 - y0), 2),
        }

    def _nearest_edge_value(
        self,
        floor: str,
        *,
        value: float,
        span0: float,
        span1: float,
        axis: str,
    ) -> tuple[float, bool]:
        if not bool(self.snap_enabled_var.get()):
            return value, False
        try:
            threshold = max(0.0, float(self.snap_threshold_var.get()))
        except (tk.TclError, ValueError):
            threshold = 0.0
        if threshold <= 0.0:
            return value, False
        edge_array = self._template_edge_array(floor)
        if edge_array is None:
            return value, False
        height, width = edge_array.shape[:2]
        if axis == "x":
            x0 = max(0, int(np.floor(value - threshold)))
            x1 = min(width - 1, int(np.ceil(value + threshold)))
            y0 = max(0, int(np.floor(min(span0, span1))))
            y1 = min(height - 1, int(np.ceil(max(span0, span1))))
            if x0 > x1 or y0 > y1:
                return value, False
            ys, xs = np.nonzero(edge_array[y0 : y1 + 1, x0 : x1 + 1])
            if xs.size == 0:
                return value, False
            counts = np.bincount(xs, minlength=x1 - x0 + 1)
            min_votes = max(2, int(round((y1 - y0 + 1) * 0.03)))
            local_candidates = np.flatnonzero(counts >= min_votes)
            if local_candidates.size == 0:
                return value, False
            candidates = local_candidates.astype(np.float32) + float(x0)
        else:
            y0 = max(0, int(np.floor(value - threshold)))
            y1 = min(height - 1, int(np.ceil(value + threshold)))
            x0 = max(0, int(np.floor(min(span0, span1))))
            x1 = min(width - 1, int(np.ceil(max(span0, span1))))
            if x0 > x1 or y0 > y1:
                return value, False
            ys, xs = np.nonzero(edge_array[y0 : y1 + 1, x0 : x1 + 1])
            if ys.size == 0:
                return value, False
            counts = np.bincount(ys, minlength=y1 - y0 + 1)
            min_votes = max(2, int(round((x1 - x0 + 1) * 0.03)))
            local_candidates = np.flatnonzero(counts >= min_votes)
            if local_candidates.size == 0:
                return value, False
            candidates = local_candidates.astype(np.float32) + float(y0)
        distances = np.abs(candidates - float(value))
        best_index = int(np.argmin(distances))
        if float(distances[best_index]) <= threshold:
            return float(candidates[best_index]), True
        return value, False

    def _snap_edge_value(
        self,
        floor: str,
        *,
        value: float,
        span0: float,
        span1: float,
        axis: str,
    ) -> float:
        snapped, _hit = self._nearest_edge_value(floor, value=value, span0=span0, span1=span1, axis=axis)
        return snapped

    def _snap_bounds(
        self,
        floor: str,
        bounds: tuple[float, float, float, float],
        *,
        handle: str | None,
    ) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = bounds
        if handle is None:
            width = x1 - x0
            height = y1 - y0
            snapped_x0, hit_x0 = self._nearest_edge_value(floor, value=x0, span0=y0, span1=y1, axis="x")
            snapped_x1, hit_x1 = self._nearest_edge_value(floor, value=x1, span0=y0, span1=y1, axis="x")
            if hit_x0 or hit_x1:
                if hit_x0 and (not hit_x1 or abs(snapped_x0 - x0) <= abs(snapped_x1 - x1)):
                    x0, x1 = snapped_x0, snapped_x0 + width
                else:
                    x0, x1 = snapped_x1 - width, snapped_x1
            snapped_y0, hit_y0 = self._nearest_edge_value(floor, value=y0, span0=x0, span1=x1, axis="y")
            snapped_y1, hit_y1 = self._nearest_edge_value(floor, value=y1, span0=x0, span1=x1, axis="y")
            if hit_y0 or hit_y1:
                if hit_y0 and (not hit_y1 or abs(snapped_y0 - y0) <= abs(snapped_y1 - y1)):
                    y0, y1 = snapped_y0, snapped_y0 + height
                else:
                    y0, y1 = snapped_y1 - height, snapped_y1
            return x0, y0, x1, y1
        if "w" in handle:
            x0 = self._snap_edge_value(floor, value=x0, span0=y0, span1=y1, axis="x")
        if "e" in handle:
            x1 = self._snap_edge_value(floor, value=x1, span0=y0, span1=y1, axis="x")
        if "n" in handle:
            y0 = self._snap_edge_value(floor, value=y0, span0=x0, span1=x1, axis="y")
        if "s" in handle:
            y1 = self._snap_edge_value(floor, value=y1, span0=x0, span1=x1, axis="y")
        return x0, y0, x1, y1

    def _clamp_bounds_to_image(
        self,
        floor: str,
        bounds: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = bounds
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        width, height = self.image_sizes.get(floor, (0, 0))
        if width <= 0 or height <= 0:
            return x0, y0, x1, y1
        rect_w = max(2.0, x1 - x0)
        rect_h = max(2.0, y1 - y0)
        if rect_w >= width:
            x0, x1 = 0.0, float(width)
        else:
            x0 = min(max(0.0, x0), float(width) - rect_w)
            x1 = x0 + rect_w
        if rect_h >= height:
            y0, y1 = 0.0, float(height)
        else:
            y0 = min(max(0.0, y0), float(height) - rect_h)
            y1 = y0 + rect_h
        return x0, y0, x1, y1

    def _update_region_from_bounds(self, region_ref: tuple[object, ...], bounds: tuple[float, float, float, float]) -> None:
        region = self._bounds_to_region(bounds)
        self._update_region_entry(
            region_ref,
            center=(float(region["center"][0]), float(region["center"][1])),
            width=float(region["width"]),
            height=float(region["height"]),
        )
        self.region_width_var.set(float(region["width"]))
        self.region_height_var.set(float(region["height"]))

    def _register_marker(
        self,
        *,
        kind: str,
        map_id: str,
        floor: str,
        index: int,
        canvas_point: tuple[float, float],
        radius: float,
        point_ref: tuple[object, ...],
    ) -> None:
        self.marker_hits.append(
            {
                "kind": kind,
                "map_id": map_id,
                "floor": floor,
                "index": index,
                "canvas_point": canvas_point,
                "radius": float(radius),
                "point_ref": point_ref,
            }
        )

    def _register_region(
        self,
        *,
        kind: str,
        map_id: str,
        floor: str,
        index: int,
        region_index: int,
        canvas_bounds: tuple[float, float, float, float],
        point_ref: tuple[object, ...],
        region_ref: tuple[object, ...],
    ) -> None:
        x0, y0, x1, y1 = canvas_bounds
        self.region_hits.append(
            {
                "kind": kind,
                "map_id": map_id,
                "floor": floor,
                "index": index,
                "region_index": region_index,
                "canvas_bounds": canvas_bounds,
                "canvas_center": ((x0 + x1) / 2.0, (y0 + y1) / 2.0),
                "point_ref": point_ref,
                "region_ref": region_ref,
            }
        )

    def _find_marker_at(self, x: float, y: float, *, max_distance: float = 26.0) -> dict | None:
        best: dict | None = None
        best_distance = max_distance
        for marker in self.marker_hits:
            mx, my = marker["canvas_point"]
            distance = ((x - mx) ** 2 + (y - my) ** 2) ** 0.5
            if distance <= best_distance:
                best = marker
                best_distance = distance
        return best

    def _find_region_at(self, x: float, y: float, *, margin: float = 8.0) -> dict | None:
        best: dict | None = None
        best_area: float | None = None
        best_priority = 99
        for region in self.region_hits:
            x0, y0, x1, y1 = region["canvas_bounds"]
            near_left = abs(x - x0) <= margin and y0 - margin <= y <= y1 + margin
            near_right = abs(x - x1) <= margin and y0 - margin <= y <= y1 + margin
            near_top = abs(y - y0) <= margin and x0 - margin <= x <= x1 + margin
            near_bottom = abs(y - y1) <= margin and x0 - margin <= x <= x1 + margin
            inside = x0 <= x <= x1 and y0 <= y <= y1
            handle = ""
            priority = 99
            if near_top and near_left:
                handle = "nw"
                priority = 0
            elif near_top and near_right:
                handle = "ne"
                priority = 0
            elif near_bottom and near_right:
                handle = "se"
                priority = 0
            elif near_bottom and near_left:
                handle = "sw"
                priority = 0
            elif near_left:
                handle = "w"
                priority = 1
            elif near_right:
                handle = "e"
                priority = 1
            elif near_top:
                handle = "n"
                priority = 1
            elif near_bottom:
                handle = "s"
                priority = 1
            elif inside:
                handle = "move"
                priority = 2
            if priority == 99:
                continue
            area = max(1.0, (x1 - x0) * (y1 - y0))
            if best is None or priority < best_priority or (
                priority == best_priority and area < (best_area if best_area is not None else area + 1.0)
            ):
                best = dict(region)
                best["drag_action"] = "move" if handle == "move" else "resize"
                best["drag_handle"] = handle if handle != "move" else None
                best_area = area
                best_priority = priority
        return best

    def _adjust_selected_radius(self, delta: float) -> None:
        if self.selected_region is not None:
            region_ref = self.selected_region.get("region_ref")
            if isinstance(region_ref, tuple):
                entry, regions, region_index = self._region_entry_by_ref(region_ref)
                if entry is not None and regions is not None and region_index is not None:
                    region = regions[region_index]
                    width = float(region.get("width", self.region_width_var.get())) + float(delta) * 2.0
                    height = float(region.get("height", self.region_height_var.get())) + float(delta) * 2.0
                    self._push_undo()
                    self.region_width_var.set(max(2.0, width))
                    self.region_height_var.set(max(2.0, height))
                    self._update_region_entry(region_ref, width=width, height=height)
                    self._redraw()
            return
        if not self.selected_marker:
            return
        kind = self.selected_marker["kind"]
        if kind in {"side_door", "front_door"}:
            entries = self._current_front_doors() if kind == "front_door" else self._current_side_doors()
            index = self.selected_marker["index"]
            if 0 <= index < len(entries):
                entry = self._normalize_point_entry(entries[index], default_radius=self._default_radius())
                if entry is None:
                    return
                self._push_undo()
                entry["radius"] = max(1.0, float(entry["radius"]) + float(delta))
                entries[index] = entry
        elif kind == "basement_tp":
            entry = self._current_basement_tp_entry()
            if entry is None:
                return
            self._push_undo()
            entry["radius"] = max(1.0, float(entry.get("radius", self._default_radius())) + float(delta))
        elif kind == "transition":
            links = self._current_links()
            index = self.selected_marker["index"]
            floor = self.selected_marker["floor"]
            if 0 <= index < len(links):
                link = links[index]
                radii = link.setdefault("radius", {})
                if not isinstance(radii, dict):
                    radii = {}
                    link["radius"] = radii
                current = radii.get(floor, self._default_radius())
                self._push_undo()
                if isinstance(current, (int, float)):
                    radii[floor] = max(1.0, float(current) + float(delta))
                else:
                    radii[floor] = max(1.0, self._default_radius() + float(delta))
        self._redraw()

    @staticmethod
    def _draw_marker(
        draw: ImageDraw.ImageDraw,
        point: tuple[float, float],
        color: tuple[int, int, int],
        label: str,
        *,
        selected: bool = False,
    ) -> None:
        x, y = point
        if selected:
            draw.ellipse((x - 13, y - 13, x + 13, y + 13), outline=(255, 255, 255), width=4)
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(255, 255, 255))
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline=color, width=3)
        draw.text((x + 12, y - 15), label, fill=(255, 255, 255) if selected else color)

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
            if self._current_basement_tp_point() is None:
                return
            self._push_undo()
            self.basement_tp_points.setdefault("maps", {}).pop(self.map_var.get(), None)
            self.pending_point = None
            self.selected_marker = None
            self.selected_region = None
            self._redraw()
            return
        if self.mode_var.get() == "front_door_1st":
            values = self._current_front_doors()
        else:
            values = self._current_side_doors() if self.mode_var.get() == "side_doors_2nd" else self._current_links()
        if values:
            self._push_undo()
            values.pop()
        self.pending_point = None
        self.selected_marker = None
        self.selected_region = None
        self._redraw()

    def _clear_current(self) -> None:
        if self.mode_var.get() == "basement_tp":
            if self._current_basement_tp_point() is None:
                return
            if messagebox.askyesno("清空确认", "确定清空当前地图的地下室 TP 点吗？"):
                self._push_undo()
                self.basement_tp_points.setdefault("maps", {}).pop(self.map_var.get(), None)
                self.selected_marker = None
                self.selected_region = None
                self._redraw()
            return
        if self.mode_var.get() == "front_door_1st":
            values = self._current_front_doors()
        else:
            values = self._current_side_doors() if self.mode_var.get() == "side_doors_2nd" else self._current_links()
        if not values:
            return
        if messagebox.askyesno("清空确认", "确定清空当前地图在当前模式下的全部标注吗？"):
            self._push_undo()
            values.clear()
            self.pending_point = None
            self.selected_marker = None
            self.selected_region = None
            self._redraw()

    def _save(self) -> None:
        self.transition_output.parent.mkdir(parents=True, exist_ok=True)
        self.side_door_output.parent.mkdir(parents=True, exist_ok=True)
        self.front_door_output.parent.mkdir(parents=True, exist_ok=True)
        self.basement_tp_output.parent.mkdir(parents=True, exist_ok=True)
        with self.transition_output.open("w", encoding="utf-8") as handle:
            json.dump(self.transitions, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        with self.side_door_output.open("w", encoding="utf-8") as handle:
            json.dump(self.side_doors, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        with self.front_door_output.open("w", encoding="utf-8") as handle:
            json.dump(self.front_doors, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        with self.basement_tp_output.open("w", encoding="utf-8") as handle:
            json.dump(self.basement_tp_points, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        self.status_var.set(
            f"已保存：{self.transition_output.name} / {self.side_door_output.name} / {self.front_door_output.name} / {self.basement_tp_output.name}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Edit nightmare B1/1F/2F links, side-door, front-door, and basement TP points.")
    parser.add_argument("--template-root", type=Path, help="Clean-template root; defaults to the main program's configured root.")
    parser.add_argument("--transition-output", type=Path, default=DEFAULT_TRANSITION_OUTPUT)
    parser.add_argument("--side-door-output", type=Path, default=DEFAULT_SIDE_DOOR_OUTPUT)
    parser.add_argument("--front-door-output", type=Path, default=DEFAULT_FRONT_DOOR_OUTPUT)
    parser.add_argument("--basement-tp-output", type=Path, default=DEFAULT_BASEMENT_TP_OUTPUT)
    parser.add_argument(
        "--mode",
        choices=("b1_1st", "1st_2nd", "side_doors_2nd", "front_door_1st", "basement_tp"),
        help="Binding mode to select when the editor opens.",
    )
    parser.add_argument("--map-id", help="Map to select when the editor opens, for example nightmare_09.")
    args = parser.parse_args()
    template_root = args.template_root
    if template_root is None:
        runtime_config = load_json(ROOT / "config" / "config.json", {})
        template_root = Path(runtime_config.get("nightmare_clean_template_dir") or DEFAULT_TEMPLATE_ROOT)
        if not template_root.is_absolute():
            template_root = ROOT / template_root
    app = NightmareFloorBindingEditor(
        template_root,
        args.transition_output,
        args.side_door_output,
        args.front_door_output,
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
