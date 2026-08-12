from __future__ import annotations

import json
import shutil
import sys
import tkinter as tk
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
IDENTIFIER_ROOT = ROOT.parent / "game_map_identifier"
WORKSPACE_ROOT = ROOT / "player_marker_yolo_workspace"
DATASET_ROOT = ROOT / "player_marker_yolo_dataset"

CLASS_NAMES = ("player_1", "player_2", "player_3", "player_4")
CLASS_COLORS = ("#f4d03f", "#40a9ff", "#4cd964", "#ff8c42")
MIN_BOX_SIZE = 4


@dataclass
class Box:
    class_id: int
    x: int
    y: int
    width: int
    height: int

    def normalized(self, image_width: int, image_height: int) -> tuple[float, float, float, float]:
        return (
            (self.x + self.width / 2) / image_width,
            (self.y + self.height / 2) / image_height,
            self.width / image_width,
            self.height / image_height,
        )


def all_original_rois() -> list[Path]:
    root = IDENTIFIER_ROOT / "assets" / "debug" / "semantic_cv_location"
    paths = sorted(root.glob("*/original_roi.png"), key=lambda path: path.parent.name, reverse=True)
    if not paths:
        raise FileNotFoundError(f"No localization ROI images found under: {root}")
    return paths


class PlayerMarkerYoloAnnotator(tk.Tk):
    def __init__(self, sources: list[Path]) -> None:
        super().__init__()
        self.title("YOLO 玩家色标标注")
        self.geometry("1460x920")
        self.minsize(1120, 720)
        self.sources = sources
        self.source_index = 0
        self.image: Image.Image | None = None
        self.image_photo: ImageTk.PhotoImage | None = None
        self.zoom = 0.6
        self.origin = (12, 12)
        self.boxes: list[Box] = []
        self.selected_index: int | None = None
        self.completed = False
        self.drag_mode: str | None = None
        self.drag_start: tuple[int, int] | None = None
        self.drag_original: Box | None = None
        self.preview_box: Box | None = None
        self.class_var = tk.IntVar(value=0)
        self.status_var = tk.StringVar()
        self.source_var = tk.StringVar()
        self._build_ui()
        self._bind_keys()
        self.after_idle(self._load_source)

    @property
    def source_path(self) -> Path:
        return self.sources[self.source_index]

    @property
    def source_id(self) -> str:
        return self.source_path.parent.name

    @property
    def image_size(self) -> tuple[int, int]:
        if self.image is None:
            return 1, 1
        return self.image.size

    @property
    def draft_path(self) -> Path:
        return WORKSPACE_ROOT / "drafts" / f"{self.source_id}.json"

    def _build_ui(self) -> None:
        toolbar = ttk.Frame(self, padding=(10, 8))
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="上一张", command=lambda: self._change_source(-1)).pack(side="left")
        ttk.Button(toolbar, text="下一张", command=lambda: self._change_source(1)).pack(side="left", padx=(6, 12))
        self.source_combo = ttk.Combobox(toolbar, textvariable=self.source_var, state="readonly", width=38)
        self.source_combo["values"] = [path.parent.name for path in self.sources]
        self.source_combo.bind("<<ComboboxSelected>>", self._select_source_from_combo)
        self.source_combo.pack(side="left")
        ttk.Button(toolbar, text="适合窗口", command=self._fit_to_canvas).pack(side="left", padx=(12, 0))
        ttk.Button(toolbar, text="放大", command=lambda: self._change_zoom(0.1)).pack(side="left", padx=(6, 0))
        ttk.Button(toolbar, text="缩小", command=lambda: self._change_zoom(-0.1)).pack(side="left", padx=(6, 0))
        ttk.Button(toolbar, text="保存草稿", command=self._save_draft).pack(side="left", padx=(12, 0))
        ttk.Button(toolbar, text="完成当前 ROI", command=self._complete_current).pack(side="left", padx=(6, 0))

        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        canvas_frame = ttk.Frame(body)
        side = ttk.Frame(body, width=280, padding=10)
        body.add(canvas_frame, weight=4)
        body.add(side, weight=1)

        self.canvas = tk.Canvas(canvas_frame, background="#1c1f24", highlightthickness=0)
        scroll_x = ttk.Scrollbar(canvas_frame, orient="horizontal", command=self.canvas.xview)
        scroll_y = ttk.Scrollbar(canvas_frame, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=scroll_x.set, yscrollcommand=scroll_y.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        scroll_y.grid(row=0, column=1, sticky="ns")
        scroll_x.grid(row=1, column=0, sticky="ew")
        canvas_frame.columnconfigure(0, weight=1)
        canvas_frame.rowconfigure(0, weight=1)
        self.canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)

        ttk.Label(side, text="玩家号数", font=("Microsoft YaHei UI", 12, "bold")).pack(anchor="w")
        for index, name in enumerate(CLASS_NAMES):
            ttk.Radiobutton(side, text=name, variable=self.class_var, value=index, command=self._apply_class_to_selected).pack(anchor="w", pady=2)
        ttk.Separator(side).pack(fill="x", pady=10)
        ttk.Label(side, text="当前标注框", font=("Microsoft YaHei UI", 12, "bold")).pack(anchor="w")
        self.box_list = tk.Listbox(side, height=16, exportselection=False)
        self.box_list.pack(fill="both", expand=True, pady=(5, 8))
        self.box_list.bind("<<ListboxSelect>>", self._select_box_from_list)
        buttons = ttk.Frame(side)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="删除选中框", command=self._delete_selected).pack(side="left")
        ttk.Button(buttons, text="清空当前框", command=self._clear_boxes).pack(side="left", padx=(6, 0))
        ttk.Separator(side).pack(fill="x", pady=10)
        ttk.Label(side, textvariable=self.status_var, justify="left", wraplength=250).pack(anchor="w")

    def _bind_keys(self) -> None:
        self.bind("<Control-s>", lambda _event: self._save_draft())
        self.bind("<Delete>", lambda _event: self._delete_selected())
        self.bind("<BackSpace>", lambda _event: self._delete_selected())
        self.bind("<Left>", lambda _event: self._move_selected(-1, 0))
        self.bind("<Right>", lambda _event: self._move_selected(1, 0))
        self.bind("<Up>", lambda _event: self._move_selected(0, -1))
        self.bind("<Down>", lambda _event: self._move_selected(0, 1))
        self.bind("<Shift-Left>", lambda _event: self._resize_selected(-1, 0))
        self.bind("<Shift-Right>", lambda _event: self._resize_selected(1, 0))
        self.bind("<Shift-Up>", lambda _event: self._resize_selected(0, -1))
        self.bind("<Shift-Down>", lambda _event: self._resize_selected(0, 1))
        self.bind("<Control-Return>", lambda _event: self._complete_current())

    def _load_source(self) -> None:
        self.image = Image.open(self.source_path).convert("RGB")
        self.boxes = []
        self.selected_index = None
        self.preview_box = None
        self.completed = False
        if self.draft_path.exists():
            data = json.loads(self.draft_path.read_text(encoding="utf-8"))
            self.boxes = [Box(**item) for item in data.get("boxes", [])]
            self.completed = bool(data.get("completed", False))
        self.source_var.set(self.source_id)
        self.after_idle(self._fit_to_canvas)

    def _fit_to_canvas(self) -> None:
        if self.image is None:
            return
        self.update_idletasks()
        width, height = self.image.size
        available_w = max(320, self.canvas.winfo_width() - 36)
        available_h = max(320, self.canvas.winfo_height() - 36)
        self.zoom = max(0.25, min(1.0, min(available_w / width, available_h / height)))
        self._render()

    def _change_zoom(self, delta: float) -> None:
        self.zoom = max(0.2, min(1.5, self.zoom + delta))
        self._render()

    def _render(self) -> None:
        if self.image is None:
            return
        image_w, image_h = self.image.size
        draw_w = max(1, round(image_w * self.zoom))
        draw_h = max(1, round(image_h * self.zoom))
        rendered = self.image.resize((draw_w, draw_h), Image.Resampling.LANCZOS)
        self.image_photo = ImageTk.PhotoImage(rendered)
        self.canvas.delete("all")
        ox, oy = self.origin
        self.canvas.create_image(ox, oy, image=self.image_photo, anchor="nw")
        for index, box in enumerate(self.boxes):
            self._draw_box(box, index == self.selected_index, f"P{box.class_id + 1}")
        if self.preview_box is not None:
            self._draw_box(self.preview_box, False, "new", dashed=True)
        self.canvas.configure(scrollregion=(0, 0, draw_w + ox * 2, draw_h + oy * 2))
        state = "已完成，可用于训练" if self.completed else "草稿，尚未导出训练集"
        self.status_var.set(
            f"ROI {self.source_index + 1}/{len(self.sources)}\n"
            f"原图：{image_w} x {image_h}\n"
            f"标注框：{len(self.boxes)}\n"
            f"状态：{state}\n\n"
            "拖拽空白区域新建框。\n"
            "拖动已有框移动；拖右下角调整大小。\n"
            "方向键移动 1 px；Shift+方向键改宽高。"
        )
        self._refresh_box_list()

    def _draw_box(self, box: Box, selected: bool, label: str, dashed: bool = False) -> None:
        ox, oy = self.origin
        x1 = ox + box.x * self.zoom
        y1 = oy + box.y * self.zoom
        x2 = ox + (box.x + box.width) * self.zoom
        y2 = oy + (box.y + box.height) * self.zoom
        color = CLASS_COLORS[box.class_id] if 0 <= box.class_id < len(CLASS_COLORS) else "#ffffff"
        self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=3 if selected else 2, dash=(4, 2) if dashed else ())
        self.canvas.create_text(x1 + 3, max(8, y1 - 8), text=label, anchor="sw", fill=color, font=("Segoe UI", 9, "bold"))
        if selected:
            self.canvas.create_rectangle(x2 - 5, y2 - 5, x2 + 5, y2 + 5, fill=color, outline="white")

    def _event_to_image(self, event: tk.Event) -> tuple[int, int] | None:
        if self.image is None:
            return None
        ox, oy = self.origin
        x = (self.canvas.canvasx(event.x) - ox) / self.zoom
        y = (self.canvas.canvasy(event.y) - oy) / self.zoom
        image_w, image_h = self.image.size
        if not (0 <= x < image_w and 0 <= y < image_h):
            return None
        return int(round(x)), int(round(y))

    @staticmethod
    def _contains(box: Box, x: int, y: int) -> bool:
        return box.x <= x <= box.x + box.width and box.y <= y <= box.y + box.height

    def _hit_box(self, x: int, y: int) -> int | None:
        for index in range(len(self.boxes) - 1, -1, -1):
            if self._contains(self.boxes[index], x, y):
                return index
        return None

    def _on_mouse_down(self, event: tk.Event) -> None:
        point = self._event_to_image(event)
        if point is None:
            return
        x, y = point
        hit = self._hit_box(x, y)
        self.drag_start = point
        if hit is None:
            self.selected_index = None
            self.drag_mode = "draw"
            self.preview_box = Box(self.class_var.get(), x, y, 1, 1)
        else:
            self.selected_index = hit
            box = self.boxes[hit]
            self.drag_original = Box(**asdict(box))
            near_corner = abs((box.x + box.width) - x) <= max(5, round(8 / self.zoom)) and abs((box.y + box.height) - y) <= max(5, round(8 / self.zoom))
            self.drag_mode = "resize" if near_corner else "move"
        self._render()

    def _on_mouse_move(self, event: tk.Event) -> None:
        if self.drag_mode is None or self.drag_start is None:
            return
        point = self._event_to_image(event)
        if point is None:
            return
        x, y = point
        start_x, start_y = self.drag_start
        if self.drag_mode == "draw":
            left, top = min(start_x, x), min(start_y, y)
            self.preview_box = Box(self.class_var.get(), left, top, max(1, abs(x - start_x)), max(1, abs(y - start_y)))
        elif self.selected_index is not None and self.drag_original is not None:
            original = self.drag_original
            image_w, image_h = self.image_size
            if self.drag_mode == "move":
                dx, dy = x - start_x, y - start_y
                self.boxes[self.selected_index] = Box(original.class_id, max(0, min(image_w - original.width, original.x + dx)), max(0, min(image_h - original.height, original.y + dy)), original.width, original.height)
            elif self.drag_mode == "resize":
                self.boxes[self.selected_index] = Box(original.class_id, original.x, original.y, max(MIN_BOX_SIZE, min(image_w - original.x, x - original.x)), max(MIN_BOX_SIZE, min(image_h - original.y, y - original.y)))
        self._render()

    def _on_mouse_up(self, _event: tk.Event) -> None:
        if self.drag_mode == "draw" and self.preview_box is not None:
            if self.preview_box.width >= MIN_BOX_SIZE and self.preview_box.height >= MIN_BOX_SIZE:
                self.boxes.append(self.preview_box)
                self.selected_index = len(self.boxes) - 1
                self._changed()
        elif self.drag_mode in {"move", "resize"}:
            self._changed()
        self.drag_mode = None
        self.drag_start = None
        self.drag_original = None
        self.preview_box = None
        self._render()

    def _refresh_box_list(self) -> None:
        self.box_list.delete(0, "end")
        for index, box in enumerate(self.boxes):
            self.box_list.insert("end", f"{index + 1}. P{box.class_id + 1}  {box.width}x{box.height}  ({box.x}, {box.y})")
        if self.selected_index is not None and self.selected_index < len(self.boxes):
            self.box_list.selection_set(self.selected_index)
            self.box_list.activate(self.selected_index)

    def _select_box_from_list(self, _event: tk.Event) -> None:
        selected = self.box_list.curselection()
        if selected:
            self.selected_index = int(selected[0])
            self.class_var.set(self.boxes[self.selected_index].class_id)
            self._render()

    def _apply_class_to_selected(self) -> None:
        if self.selected_index is not None and self.selected_index < len(self.boxes):
            box = self.boxes[self.selected_index]
            self.boxes[self.selected_index] = Box(self.class_var.get(), box.x, box.y, box.width, box.height)
            self._changed()
            self._render()

    def _move_selected(self, dx: int, dy: int) -> None:
        if self.selected_index is None:
            return
        box = self.boxes[self.selected_index]
        image_w, image_h = self.image_size
        self.boxes[self.selected_index] = Box(box.class_id, max(0, min(image_w - box.width, box.x + dx)), max(0, min(image_h - box.height, box.y + dy)), box.width, box.height)
        self._changed()
        self._render()

    def _resize_selected(self, dw: int, dh: int) -> None:
        if self.selected_index is None:
            return
        box = self.boxes[self.selected_index]
        image_w, image_h = self.image_size
        self.boxes[self.selected_index] = Box(box.class_id, box.x, box.y, max(MIN_BOX_SIZE, min(image_w - box.x, box.width + dw)), max(MIN_BOX_SIZE, min(image_h - box.y, box.height + dh)))
        self._changed()
        self._render()

    def _delete_selected(self) -> None:
        if self.selected_index is None:
            return
        self.boxes.pop(self.selected_index)
        self.selected_index = min(self.selected_index, len(self.boxes) - 1) if self.boxes else None
        self._changed()
        self._render()

    def _clear_boxes(self) -> None:
        if not self.boxes:
            return
        if messagebox.askyesno("清空当前框", "删除当前 ROI 的全部标注框？", parent=self):
            self.boxes = []
            self.selected_index = None
            self._changed()
            self._render()

    def _draft_data(self) -> dict:
        return {"source_image": str(self.source_path), "source_id": self.source_id, "updated_at": datetime.now().isoformat(timespec="seconds"), "completed": self.completed, "boxes": [asdict(box) for box in self.boxes]}

    def _save_draft(self) -> None:
        self.draft_path.parent.mkdir(parents=True, exist_ok=True)
        self.draft_path.write_text(json.dumps(self._draft_data(), ensure_ascii=False, indent=2), encoding="utf-8")

    def _invalidate_export(self) -> None:
        if not self.completed:
            return
        image_path = DATASET_ROOT / "images" / f"{self.source_id}.png"
        label_path = DATASET_ROOT / "labels" / f"{self.source_id}.txt"
        image_path.unlink(missing_ok=True)
        label_path.unlink(missing_ok=True)
        manifest_path = DATASET_ROOT / "completed_images.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest.pop(self.source_id, None)
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        self.completed = False

    def _changed(self) -> None:
        self._invalidate_export()
        self._save_draft()

    def _complete_current(self) -> None:
        if self.image is None:
            return
        if not messagebox.askyesno("完成当前 ROI", "确认当前 ROI 内所有可见玩家都已标注？\n未标注的可见玩家会降低 YOLO 训练效果。", parent=self):
            return
        images_dir = DATASET_ROOT / "images"
        labels_dir = DATASET_ROOT / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.source_path, images_dir / f"{self.source_id}.png")
        image_w, image_h = self.image.size
        label_lines = []
        for box in self.boxes:
            x, y, w, h = box.normalized(image_w, image_h)
            label_lines.append(f"{box.class_id} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n")
        (labels_dir / f"{self.source_id}.txt").write_text("".join(label_lines), encoding="utf-8")
        manifest_path = DATASET_ROOT / "completed_images.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        manifest[self.source_id] = {"source_image": str(self.source_path), "completed_at": datetime.now().isoformat(timespec="seconds"), "boxes": [asdict(box) for box in self.boxes]}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        self.completed = True
        self._save_draft()
        self._render()

    def _change_source(self, delta: int) -> None:
        target = max(0, min(len(self.sources) - 1, self.source_index + delta))
        if target != self.source_index:
            self.source_index = target
            self._load_source()

    def _select_source_from_combo(self, _event: tk.Event) -> None:
        index = self.source_combo.current()
        if index >= 0 and index != self.source_index:
            self.source_index = index
            self._load_source()


def main() -> int:
    sources = all_original_rois()
    PlayerMarkerYoloAnnotator(sources).mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
