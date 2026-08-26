from __future__ import annotations

import argparse
import json
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parents[1]
LOCALIZER_ROOT = ROOT.parent / "game_map_localizer"
DEFAULT_REVIEW_ROOT = ROOT / "assets" / "debug" / "b1_visual_review"
MASK_FILES = {
    "ROI": "roi.png",
    "玩家候选": "player_candidates.png",
    "走廊": "corridor_mask.png",
    "房间": "room_mask.png",
    "边缘": "edge_mask.png",
    "地图": "map_mask.png",
    "可见区": "visible_mask.png",
    "有效区": "valid_mask.png",
    "未知区": "unknown_mask.png",
    "已知背景": "known_background_mask.png",
    "忽略区": "ignore_mask.png",
    "楼梯": "stair_mask.png",
}


def read_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"无法读取图像：{path}")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def fit_image(image: np.ndarray, width: int, height: int) -> Image.Image:
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(
        image,
        (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.full((height, width, 3), (15, 20, 29), dtype=np.uint8)
    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


def add_mask_overlay(target: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
    if mask.size == 0:
        return
    pixels = mask > 0
    target[pixels] = (
        target[pixels].astype(np.float32) * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha
    ).astype(np.uint8)


class BasementDiagnosticInspector(tk.Tk):
    def __init__(self, review_root: Path) -> None:
        super().__init__()
        self.title("噩梦地下室定位诊断检查")
        self.geometry("1640x1040")
        self.minsize(1180, 760)
        self.review_root = review_root.resolve()
        manifest_path = self.review_root / "recent_nightmare_b1_diagnostic.json"
        self.items: list[dict] = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if not self.items:
            raise RuntimeError("诊断清单为空")
        self.item_var = tk.StringVar()
        self.mask_var = tk.StringVar(value="ROI")
        self.status_var = tk.StringVar()
        self.roi_photo: ImageTk.PhotoImage | None = None
        self.full_photo: ImageTk.PhotoImage | None = None
        self.focus_photo: ImageTk.PhotoImage | None = None
        self._build()
        self._select(0)

    def _build(self) -> None:
        toolbar = ttk.Frame(self, padding=8)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="上一条", command=lambda: self._move(-1)).pack(side="left")
        ttk.Button(toolbar, text="下一条", command=lambda: self._move(1)).pack(side="left", padx=(4, 12))
        self.item_combo = ttk.Combobox(toolbar, textvariable=self.item_var, state="readonly", width=62)
        self.item_combo["values"] = [self._item_label(item) for item in self.items]
        self.item_combo.pack(side="left", fill="x", expand=True)
        self.item_combo.bind("<<ComboboxSelected>>", lambda _event: self._select(self.item_combo.current()))
        ttk.Label(self, textvariable=self.status_var, padding=(8, 0, 8, 6), anchor="w").pack(fill="x")

        content = ttk.Panedwindow(self, orient="horizontal")
        content.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        left = ttk.Frame(content, padding=4)
        right = ttk.Frame(content, padding=4)
        content.add(left, weight=1)
        content.add(right, weight=2)

        masks = ttk.LabelFrame(left, text="ROI 与分割掩膜", padding=6)
        masks.pack(fill="x")
        for index, name in enumerate(MASK_FILES):
            ttk.Radiobutton(
                masks,
                text=name,
                value=name,
                variable=self.mask_var,
                command=self._refresh_mask,
            ).grid(row=index // 3, column=index % 3, sticky="w", padx=4, pady=3)
        self.roi_label = ttk.Label(left, anchor="center")
        self.roi_label.pack(fill="both", expand=True, pady=(8, 0))

        details = ttk.LabelFrame(right, text="匹配评分", padding=6)
        details.pack(fill="x")
        self.summary = ttk.Label(details, justify="left", anchor="w")
        self.summary.pack(fill="x")
        self.candidates = ttk.Treeview(
            details,
            columns=("rank", "score", "corridor", "room", "edge", "x", "y"),
            show="headings",
            height=5,
        )
        for key, title, width in (
            ("rank", "候选", 55), ("score", "总分", 78), ("corridor", "走廊", 78),
            ("room", "房间", 78), ("edge", "边缘", 78), ("x", "X", 70), ("y", "Y", 70),
        ):
            self.candidates.heading(key, text=title)
            self.candidates.column(key, width=width, anchor="center", stretch=False)
        self.candidates.pack(fill="x", pady=(6, 0))

        visual = ttk.Frame(right)
        visual.pack(fill="both", expand=True, pady=(8, 0))
        visual.columnconfigure(0, weight=1)
        visual.columnconfigure(1, weight=1)
        visual.rowconfigure(1, weight=1)
        ttk.Label(visual, text="全图叠加：ROI 掩膜回投至最佳候选", anchor="center").grid(row=0, column=0, sticky="ew")
        ttk.Label(visual, text="最佳候选局部放大", anchor="center").grid(row=0, column=1, sticky="ew")
        self.full_label = ttk.Label(visual, anchor="center")
        self.full_label.grid(row=1, column=0, sticky="nsew", padx=(0, 5))
        self.focus_label = ttk.Label(visual, anchor="center")
        self.focus_label.grid(row=1, column=1, sticky="nsew", padx=(5, 0))

    @staticmethod
    def _item_label(item: dict) -> str:
        result = item["result"]
        candidate = (result.get("top_k_candidates") or [{}])[0]
        return (
            f"#{int(item['serial']):02d}  {result.get('map_id')}  "
            f"总分 {float(candidate.get('score') or 0):.3f}  置信度 {float(result.get('confidence') or 0):.3f}"
        )

    def _current_index(self) -> int:
        index = self.item_combo.current()
        return 0 if index < 0 else index

    def _move(self, delta: int) -> None:
        self._select((self._current_index() + delta) % len(self.items))

    def _select(self, index: int) -> None:
        index = max(0, min(index, len(self.items) - 1))
        self.item_combo.current(index)
        item = self.items[index]
        result = item["result"]
        best = (result.get("top_k_candidates") or [{}])[0]
        review = result.get("semantic_component_review") or {}
        self.status_var.set(
            f"#{item['serial']:02d} | {result.get('map_id')} | 来源：{Path(item['source']).name} | "
            f"记录原始分数：{float(item.get('recorded_score') or 0):.3f}"
        )
        self.summary.config(
            text=(
                f"最佳：总分 {float(best.get('score') or 0):.3f}  |  置信度 {float(result.get('confidence') or 0):.3f}  |  "
                f"走廊 {float(best.get('corridor_score') or 0):.3f}  房间 {float(best.get('room_score') or 0):.3f}  边缘 {float(best.get('edge_score') or 0):.3f}\n"
                f"scale {float(result.get('best_scale') or 0):.5f}  |  坐标 {best.get('top_left')}  |  "
                f"语义组件 {review.get('total_components', '?')}  |  几何复核 {'已启用' if review.get('review_applied') else '未启用'}"
            )
        )
        for child in self.candidates.get_children():
            self.candidates.delete(child)
        for rank, candidate in enumerate(result.get("top_k_candidates") or [], 1):
            point = candidate.get("top_left") or ["?", "?"]
            self.candidates.insert("", "end", values=(
                rank, f"{float(candidate.get('score') or 0):.3f}",
                f"{float(candidate.get('corridor_score') or 0):.3f}",
                f"{float(candidate.get('room_score') or 0):.3f}",
                f"{float(candidate.get('edge_score') or 0):.3f}", point[0], point[1],
            ))
        self._refresh_mask()
        full, focus = self._alignment_views(item)
        self.full_photo = ImageTk.PhotoImage(fit_image(full, 560, 610))
        self.focus_photo = ImageTk.PhotoImage(fit_image(focus, 560, 610))
        self.full_label.configure(image=self.full_photo)
        self.focus_label.configure(image=self.focus_photo)

    def _run_dir(self) -> Path:
        source = Path(self.items[self._current_index()]["source"])
        return self.review_root / source.name

    def _refresh_mask(self) -> None:
        path = self._run_dir() / MASK_FILES[self.mask_var.get()]
        image = read_bgr(path)
        self.roi_photo = ImageTk.PhotoImage(fit_image(image, 510, 690))
        self.roi_label.configure(image=self.roi_photo)

    def _alignment_views(self, item: dict) -> tuple[np.ndarray, np.ndarray]:
        result = item["result"]
        map_id = str(result["map_id"])
        run_dir = self._run_dir()
        template = read_bgr(LOCALIZER_ROOT / "templates_nightmare_clean" / f"{map_id}.png")
        full = template.copy()
        best = (result.get("top_k_candidates") or [{}])[0]
        x, y = (int(value) for value in best.get("top_left") or (0, 0))
        scale = float(result.get("best_scale") or 1.0)
        masks = (
            ("corridor_mask.png", (230, 185, 54), 0.52),
            ("room_mask.png", (70, 160, 238), 0.52),
            ("edge_mask.png", (45, 235, 250), 0.88),
        )
        roi_shape = None
        for filename, color, alpha in masks:
            mask = cv2.imread(str(run_dir / filename), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            resized = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            roi_shape = resized.shape
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(full.shape[1], x + resized.shape[1]), min(full.shape[0], y + resized.shape[0])
            if x0 < x1 and y0 < y1:
                mx0, my0 = x0 - x, y0 - y
                add_mask_overlay(full[y0:y1, x0:x1], resized[my0 : my0 + y1 - y0, mx0 : mx0 + x1 - x0], color, alpha)
        if roi_shape is None:
            roi_shape = (1, 1)
        for rank, candidate in enumerate(result.get("top_k_candidates") or [], 1):
            px, py = (int(value) for value in candidate.get("top_left") or (0, 0))
            color = (50, 240, 50) if rank == 1 else (0, 165, 255)
            thickness = 3 if rank == 1 else 1
            cv2.rectangle(full, (px, py), (px + roi_shape[1], py + roi_shape[0]), color, thickness, cv2.LINE_AA)
            cv2.putText(full, f"#{rank} {float(candidate.get('score') or 0):.3f}", (px + 5, max(18, py - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        for player in result.get("players") or []:
            point = player.get("template")
            if isinstance(point, list) and len(point) >= 2:
                px, py = int(round(point[0])), int(round(point[1]))
                cv2.circle(full, (px, py), 10, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(full, (px, py), 15, (0, 0, 255), 2, cv2.LINE_AA)
        margin = max(80, int(max(roi_shape) * 0.22))
        fx0, fy0 = max(0, x - margin), max(0, y - margin)
        fx1 = min(full.shape[1], x + roi_shape[1] + margin)
        fy1 = min(full.shape[0], y + roi_shape[0] + margin)
        return full, full[fy0:fy1, fx0:fx1].copy()


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect replayed Nightmare B1 masks and alignments.")
    parser.add_argument("--review-root", type=Path, default=DEFAULT_REVIEW_ROOT)
    args = parser.parse_args()
    app = BasementDiagnosticInspector(args.review_root)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
