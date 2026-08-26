from __future__ import annotations

import argparse
import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LOCALIZER_ROOT = ROOT.parent / "game_map_localizer"
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_project_config
from src.gui import resolve_floor_template_path
from game_map_localizer.src.color_segmenter import segment_map
from game_map_localizer.src.template_preprocessor import load_processed_template
from game_map_localizer.src.utils import imread_unicode, load_yaml


def _read_json(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8-sig") as f:
            value = json.load(f)
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _recommendation_roi_path(item: dict) -> Path | None:
    configured = str(item.get("roi_path", "")).strip()
    if configured:
        path = Path(configured)
        if path.is_file():
            return path
    source_calibration = str(item.get("source_calibration", "")).strip()
    if not source_calibration:
        return None
    calibration_path = Path(source_calibration)
    if not calibration_path.is_absolute():
        calibration_path = ROOT / calibration_path
    calibration = _read_json(calibration_path)
    transforms = calibration.get("transforms", {})
    if not isinstance(transforms, dict):
        return None
    for transform in transforms.values():
        if not isinstance(transform, dict):
            continue
        unknown_image = str(transform.get("unknown_image", "")).strip()
        if unknown_image and Path(unknown_image).is_file():
            return Path(unknown_image)
    return None


def _layout_ids(project) -> list[str]:
    ids: set[str] = set()
    for path in (LOCALIZER_ROOT / "templates_processed").iterdir():
        if path.is_dir() and path.name.startswith(("map_", "nightmare_")):
            ids.add(path.name)
    return sorted(
        ids,
        key=lambda value: (
            value.startswith("nightmare_"),
            int(value.split("_")[1]),
            {"b1": 0, "1st": 1, "2nd": 2}.get(value.rsplit("_", 1)[-1], 3),
            value,
        ),
    )


def _sample_score(sample_dir: Path) -> int:
    for name in ("edge_mask.png", "map_mask.png"):
        image = imread_unicode(sample_dir / name, cv2.IMREAD_GRAYSCALE)
        if image is not None:
            return int(cv2.countNonZero(image))
    image = imread_unicode(sample_dir / "input_roi.png")
    if image is None:
        return -1
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return int(cv2.countNonZero(cv2.Canny(gray, 45, 135)))


def _best_samples() -> dict[str, Path]:
    groups: dict[str, list[tuple[int, int, Path]]] = {}
    roots = [
        ROOT / "assets" / "debug" / "semantic_cv_location",
        ROOT / "assets" / "debug" / "roi_template_evaluation_replay",
        Path(r"C:\Users\LD\Desktop\摸金工具\IdentityV_Cryptic_Notes_Assistant_V3") / "assets" / "debug" / "semantic_cv_location",
        Path(r"C:\Users\LD\Desktop\摸金工具\GameMapIdentifier_Windows_Portable_20260726") / "assets" / "debug" / "semantic_cv_location",
    ]
    for root in roots:
        if not root.exists():
            continue
        for result_path in root.glob("*/result.json"):
            data = _read_json(result_path)
            map_id = str(data.get("map_id", ""))
            if not map_id or not data.get("best_position") or not (result_path.parent / "input_roi.png").exists():
                continue
            number = int(map_id.split("_")[1])
            expected_scale = 0.668766 if number <= 22 else 0.760819
            actual_scale = data.get("best_scale")
            scale_matches = isinstance(actual_scale, (int, float)) and abs(float(actual_scale) - expected_scale) <= 0.002
            if not scale_matches:
                continue
            groups.setdefault(map_id, []).append((1, _sample_score(result_path.parent), result_path.parent))
    return {map_id: max(items, key=lambda item: item[1])[2] for map_id, items in groups.items()}


class RoiTemplateEvaluator(tk.Tk):
    def __init__(
        self,
        config_path: Path,
        initial_map_id: str,
        recommendations_path: Path | None = None,
        statuses: set[str] | None = None,
        map_id_filter: set[str] | None = None,
    ) -> None:
        super().__init__()
        self.title("游戏内 ROI → 干净模板固定缩放评估")
        self.geometry("1420x980")
        self.minsize(900, 680)
        self.project = load_project_config(app_config_path=config_path)
        self.localizer_cfg = load_yaml(LOCALIZER_ROOT / "config.yaml")
        self.processed_dir = LOCALIZER_ROOT / "templates_processed"
        self.recommendations: dict[str, dict] = {}
        if recommendations_path is not None and recommendations_path.exists():
            recommendation_data = _read_json(recommendations_path)
            allowed_statuses = statuses or {"reliable"}
            for map_id, item in recommendation_data.get("layouts", {}).items():
                if not isinstance(item, dict) or item.get("status") not in allowed_statuses:
                    continue
                if map_id_filter and map_id not in map_id_filter:
                    continue
                roi_path = _recommendation_roi_path(item)
                affine = item.get("initial_scale_translation_affine")
                has_affine = isinstance(affine, list) and len(affine) == 2
                if roi_path is not None and item.get("scale") is not None and (has_affine or roi_path.parent.joinpath("result.json").is_file()):
                    resolved = dict(item)
                    resolved["_resolved_roi_path"] = str(roi_path)
                    self.recommendations[map_id] = resolved
        self.sample_dirs = (
            {
                map_id: Path(str(item.get("sample_dir") or Path(str(item["_resolved_roi_path"])).parent))
                for map_id, item in self.recommendations.items()
            }
            if self.recommendations
            else _best_samples()
        )
        ids = [map_id for map_id in _layout_ids(self.project) if map_id in self.sample_dirs]
        if not ids:
            raise RuntimeError("开发端缓存中没有可用的 ROI 定位记录")
        self.map_ids = ids
        self.index = self.map_ids.index(initial_map_id) if initial_map_id in self.map_ids else 0
        self.map_var = tk.StringVar(value=self.map_ids[self.index])
        self.alpha_var = tk.DoubleVar(value=0.50)
        self.view_var = tk.StringVar(value="overlap")
        self.status_var = tk.StringVar()
        self.offset_var = tk.StringVar(value="X=0  Y=0")
        self._photo: ImageTk.PhotoImage | None = None
        self._status_base = ""
        self._display_scale = 1.0
        self._drag_start: tuple[int, int, int, int] | None = None
        self.offset_x = 0
        self.offset_y = 0
        self.template: np.ndarray | None = None
        self.roi: np.ndarray | None = None
        self.warped_roi: np.ndarray | None = None
        self.structure_mask: np.ndarray | None = None
        self._build_ui()
        self.bind("<Left>", lambda _event: self._nudge(-1, 0))
        self.bind("<Right>", lambda _event: self._nudge(1, 0))
        self.bind("<Up>", lambda _event: self._nudge(0, -1))
        self.bind("<Down>", lambda _event: self._nudge(0, 1))
        self.bind("<Shift-Left>", lambda _event: self._nudge(-10, 0))
        self.bind("<Shift-Right>", lambda _event: self._nudge(10, 0))
        self.bind("<Shift-Up>", lambda _event: self._nudge(0, -10))
        self.bind("<Shift-Down>", lambda _event: self._nudge(0, 10))
        self.bind("<Escape>", lambda _event: self.destroy())
        self._load_current()

    def _build_ui(self) -> None:
        bar = ttk.Frame(self, padding=8)
        bar.pack(fill="x")
        ttk.Button(bar, text="上一布局", command=lambda: self._step(-1)).pack(side="left")
        ttk.Button(bar, text="下一布局", command=lambda: self._step(1)).pack(side="left", padx=(6, 12))
        combo = ttk.Combobox(bar, textvariable=self.map_var, values=self.map_ids, state="readonly", width=18)
        combo.pack(side="left")
        combo.bind("<<ComboboxSelected>>", self._select_map)
        ttk.Label(bar, text="ROI 透明度").pack(side="left", padx=(18, 4))
        ttk.Scale(bar, from_=0.0, to=1.0, variable=self.alpha_var, command=lambda _v: self._render(), length=240).pack(side="left")
        ttk.Label(bar, text="显示").pack(side="left", padx=(14, 4))
        for text, value in (("重合", "overlap"), ("原始 ROI", "roi"), ("干净模板", "template")):
            ttk.Radiobutton(bar, text=text, value=value, variable=self.view_var, command=self._render).pack(side="left")
        ttk.Button(bar, text="退出", command=self.destroy).pack(side="right")

        align_bar = ttk.Frame(self, padding=(8, 0, 8, 8))
        align_bar.pack(fill="x")
        ttk.Label(align_bar, text="ROI 位置").pack(side="left")
        ttk.Button(align_bar, text="←", width=4, command=lambda: self._nudge(-1, 0)).pack(side="left", padx=(8, 2))
        ttk.Button(align_bar, text="→", width=4, command=lambda: self._nudge(1, 0)).pack(side="left", padx=2)
        ttk.Button(align_bar, text="↑", width=4, command=lambda: self._nudge(0, -1)).pack(side="left", padx=2)
        ttk.Button(align_bar, text="↓", width=4, command=lambda: self._nudge(0, 1)).pack(side="left", padx=2)
        ttk.Label(align_bar, textvariable=self.offset_var, width=18, anchor="center").pack(side="left", padx=(10, 4))
        ttk.Button(align_bar, text="归零", command=self._reset_offset).pack(side="left")
        self.image_label = ttk.Label(self, anchor="center")
        self.image_label.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        self.image_label.bind("<ButtonPress-1>", self._start_drag)
        self.image_label.bind("<B1-Motion>", self._drag)
        self.image_label.bind("<ButtonRelease-1>", self._end_drag)
        ttk.Label(self, textvariable=self.status_var, anchor="w", padding=(8, 4)).pack(fill="x")
        self.bind("<Configure>", lambda _event: self.after_idle(self._render))

    def _load_current(self) -> None:
        self.offset_x = 0
        self.offset_y = 0
        self._update_offset_display()
        map_id = self.map_ids[self.index]
        self.map_var.set(map_id)
        sample_dir = self.sample_dirs[map_id]
        recommendation = self.recommendations.get(map_id)
        result = _read_json(sample_dir / "result.json")
        roi_path = Path(str(recommendation["_resolved_roi_path"])) if recommendation is not None else sample_dir / "input_roi.png"
        roi = imread_unicode(roi_path)
        floor = map_id.rsplit("_", 1)[-1]
        if floor not in {"b1", "1st", "2nd"}:
            floor = "1st"
        # Semantic CV localizes against this normalized cache, which can be
        # newer than the workspace route-image copy after a template update.
        # Review the actual localization reference for nightmare layouts.
        cache_path = LOCALIZER_ROOT / "templates_nightmare_clean" / f"{map_id}.png"
        template_path = cache_path if map_id.startswith("nightmare_") and cache_path.exists() else resolve_floor_template_path(self.project.app, map_id, floor)
        template = imread_unicode(template_path) if template_path is not None else None
        if roi is None or template is None:
            raise RuntimeError(f"读取布局素材失败：{map_id}")
        if recommendation is not None:
            scale = float(recommendation["scale"])
            affine = recommendation.get("initial_scale_translation_affine")
            if isinstance(affine, list) and len(affine) == 2:
                matrix = np.asarray(affine, dtype=np.float32)
                position_method = "report translation"
            else:
                best = result.get("best_position")
                bbox = result.get("observation_bbox")
                if not isinstance(best, list) or len(best) < 2 or not isinstance(bbox, list) or len(bbox) < 2:
                    raise RuntimeError(f"定位记录缺少 best_position/observation_bbox：{sample_dir}")
                processed = load_processed_template(self.processed_dir, map_id)
                matrix = np.float32(
                    [
                        [scale, 0.0, float(best[0]) - scale * float(bbox[0]) + processed.crop_offset[0]],
                        [0.0, scale, float(best[1]) - scale * float(bbox[1]) + processed.crop_offset[1]],
                    ]
                )
                position_method = "localization display position"
            detail = f"status={recommendation['status']}  method={recommendation['method']}"
            detail += f"  position={position_method}"
        else:
            best = result.get("best_position")
            bbox = result.get("observation_bbox")
            if not isinstance(best, list) or len(best) < 2 or not isinstance(bbox, list) or len(bbox) < 2:
                raise RuntimeError(f"定位记录缺少 best_position/observation_bbox：{sample_dir}")
            processed = load_processed_template(self.processed_dir, map_id)
            number = int(map_id.split("_")[1])
            scale = 0.668766 if number <= 22 else 0.760819
            matrix = np.float32(
                [
                    [scale, 0.0, float(best[0]) - scale * float(bbox[0]) + processed.crop_offset[0]],
                    [0.0, scale, float(best[1]) - scale * float(bbox[1]) + processed.crop_offset[1]],
                ]
            )
            detail = f"best=({best[0]},{best[1]})  bbox=({bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]})"
        warped = cv2.warpAffine(roi, matrix, (template.shape[1], template.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        segmentation = segment_map(roi, self.localizer_cfg)
        structure = cv2.warpAffine(segmentation.map_mask, matrix, (template.shape[1], template.shape[0]), flags=cv2.INTER_NEAREST)
        self.template, self.roi, self.warped_roi, self.structure_mask = template, roi, warped, structure
        score = _sample_score(sample_dir)
        self._status_base = (
            f"{map_id}  {self.index + 1}/{len(self.map_ids)}  sample={sample_dir.name}  "
            f"scale={scale:.6f}  {detail}  structure_score={score}"
        )
        self._update_status()
        self._render()

    def _render(self) -> None:
        if self.template is None or self.roi is None or self.warped_roi is None:
            return
        mode = self.view_var.get()
        if mode == "roi":
            image = self.roi
        elif mode == "template":
            image = self.template
        else:
            image = self.template.copy()
            alpha = max(0.0, min(1.0, float(self.alpha_var.get())))
            translation = np.float32([[1.0, 0.0, self.offset_x], [0.0, 1.0, self.offset_y]])
            size = (image.shape[1], image.shape[0])
            shifted_roi = cv2.warpAffine(self.warped_roi, translation, size, flags=cv2.INTER_LINEAR)
            if self.structure_mask is not None:
                shifted_mask = cv2.warpAffine(self.structure_mask, translation, size, flags=cv2.INTER_NEAREST)
                mask = shifted_mask > 0
            else:
                mask = np.max(shifted_roi, axis=2) > 32
            mixed = cv2.addWeighted(image, 1.0 - alpha, shifted_roi, alpha, 0.0)
            image[mask] = mixed[mask]
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        pil.thumbnail((max(200, self.image_label.winfo_width() - 8), max(200, self.image_label.winfo_height() - 8)), Image.Resampling.LANCZOS)
        self._display_scale = pil.width / image.shape[1]
        self._photo = ImageTk.PhotoImage(pil)
        self.image_label.configure(image=self._photo)

    def _update_offset_display(self) -> None:
        self.offset_var.set(f"X={self.offset_x:+d}  Y={self.offset_y:+d}")

    def _update_status(self) -> None:
        self.status_var.set(f"{self._status_base}  manual_offset=({self.offset_x:+d},{self.offset_y:+d})")

    def _nudge(self, dx: int, dy: int) -> str:
        self.offset_x += dx
        self.offset_y += dy
        self._update_offset_display()
        self._update_status()
        self._render()
        return "break"

    def _reset_offset(self) -> None:
        self.offset_x = 0
        self.offset_y = 0
        self._update_offset_display()
        self._update_status()
        self._render()

    def _start_drag(self, event) -> None:
        if self.view_var.get() != "overlap":
            return
        self._drag_start = (event.x, event.y, self.offset_x, self.offset_y)
        self.image_label.configure(cursor="fleur")

    def _drag(self, event) -> None:
        if self._drag_start is None or self._display_scale <= 0:
            return
        start_x, start_y, offset_x, offset_y = self._drag_start
        self.offset_x = offset_x + int(round((event.x - start_x) / self._display_scale))
        self.offset_y = offset_y + int(round((event.y - start_y) / self._display_scale))
        self._update_offset_display()
        self._update_status()
        self._render()

    def _end_drag(self, _event) -> None:
        self._drag_start = None
        self.image_label.configure(cursor="")

    def _step(self, delta: int) -> None:
        self.index = (self.index + delta) % len(self.map_ids)
        self._load_current()

    def _select_map(self, _event=None) -> None:
        if self.map_var.get() in self.map_ids:
            self.index = self.map_ids.index(self.map_var.get())
            self._load_current()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "config.json"))
    parser.add_argument("--map-id", default="map_01_1st")
    parser.add_argument(
        "--recommendations",
        default=str(ROOT / "assets" / "debug" / "per_layout_scale_recommendations.json"),
    )
    parser.add_argument("--status", action="append", default=["reliable"])
    parser.add_argument("--only-map-id", action="append", default=[])
    args = parser.parse_args()
    app = RoiTemplateEvaluator(
        Path(args.config),
        args.map_id,
        Path(args.recommendations),
        set(args.status),
        set(args.only_map_id) or None,
    )
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
