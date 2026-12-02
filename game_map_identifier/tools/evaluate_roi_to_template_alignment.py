from __future__ import annotations

import argparse
import json
import sys
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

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
from src.gui import resolve_floor_template_path, semantic_cv_reference_map_roi_size, semantic_cv_confirmed_scale_path, save_semantic_cv_confirmed_scale
from src.scale_store import SavedScale, scale_profile_app_config, update_saved_scale
from src.point_pair_scale import fit_uniform_scale_translation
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


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _resolve_config_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _valid_affine(value: object) -> bool:
    return isinstance(value, list) and len(value) == 2 and all(
        isinstance(row, list) and len(row) == 3 and all(isinstance(item, (int, float)) for item in row)
        for row in value
    )


def _fit_scale_translation_matrix(source: np.ndarray, target: np.ndarray) -> np.ndarray | None:
    try:
        return fit_uniform_scale_translation(source, target)
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return None


def save_point_pair_scale_to_program(project, map_id: str, roi_size: tuple[int, int], transform_item: dict) -> dict:
    """Publish only a point-fitted scalar to the scale stores used by CV."""
    matrix = fit_uniform_scale_translation(transform_item.get("unknown_points"), transform_item.get("template_points"))
    scale = float(matrix[0, 0])
    profile = "nightmare" if map_id.startswith("nightmare_") else "difficulty"
    app = scale_profile_app_config(project.app, profile)
    confirmed_path = semantic_cv_confirmed_scale_path(project.root_dir, app)
    paths = [confirmed_path]
    reference_size = semantic_cv_reference_map_roi_size(app)
    baseline_path = None
    if reference_size is not None and tuple(roi_size) == tuple(reference_size):
        baseline_path = _resolve_config_path(project.root_dir, app.get("semantic_cv_per_layout_scale_path", "config/per_layout_semantic_cv_scales.json"))
        paths.append(baseline_path)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for path in paths:
        if path.is_file():
            backup = path.with_name(path.name + ".bak_point_scale_" + stamp)
            backup.write_bytes(path.read_bytes())
    if baseline_path is not None:
        reference_capture = app.get("alignment_reference_capture_size", (2560, 1440))
        update_saved_scale(project.root_dir, app, SavedScale("baseline", map_id, f"{reference_capture[0]}x{reference_capture[1]}", scale), scale)
    save_semantic_cv_confirmed_scale(confirmed_path, map_id, roi_size, scale)
    source = np.asarray(transform_item["unknown_points"], dtype=np.float64)
    target = np.asarray(transform_item["template_points"], dtype=np.float64)
    errors = np.linalg.norm(source * scale + matrix[:, 2] - target, axis=1)
    return {"map_id": map_id, "scale": scale, "roi_size": list(roi_size), "point_count": len(source),
            "fit_rmse_template_px": float(np.sqrt(np.mean(errors ** 2))),
            "saved_paths": [str(path) for path in paths], "runtime_mode": "fixed_scale_cv_search",
            "translation_saved_to_runtime": False, "affine_saved_to_runtime": False}


def _scale_from_matrix(matrix: np.ndarray) -> float:
    return float((np.hypot(float(matrix[0, 0]), float(matrix[0, 1])) + np.hypot(float(matrix[1, 0]), float(matrix[1, 1]))) / 2.0)


def _transform_section(data: dict) -> dict:
    transforms = data.setdefault("transforms", {})
    if not isinstance(transforms, dict):
        transforms = data["transforms"] = {}
    return transforms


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
        self.alignment_mode_var = tk.StringVar(value="matrix")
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
        self.roi_structure_source_mask: np.ndarray | None = None
        self.active_matrix: np.ndarray | None = None
        self.scale_matrix: np.ndarray | None = None
        self.matrix_matrix: np.ndarray | None = None
        self.active_scale: float | None = None
        self.current_roi_path: Path | None = None
        self.current_template_path: Path | None = None
        self.current_source_calibration_path: Path | None = None
        self.current_transform_key: str = ""
        self.current_transform_item: dict | None = None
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
        ttk.Button(bar, text="scale对齐", command=lambda: self._set_alignment_mode("scale")).pack(side="left", padx=(18, 4))
        ttk.Button(bar, text="矩阵对齐", command=lambda: self._set_alignment_mode("matrix")).pack(side="left", padx=4)
        ttk.Button(bar, text="保存拟合Scale到程序", command=self._save_current_transform_to_program).pack(side="left", padx=(12, 4))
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

    def _source_transform_item(self, recommendation: dict | None, map_id: str) -> dict | None:
        self.current_source_calibration_path = None
        self.current_transform_key = ""
        if recommendation is None:
            return None
        configured = str(recommendation.get("source_calibration", "")).strip()
        if not configured:
            return None
        path = Path(configured)
        if not path.is_absolute():
            path = ROOT / path
        self.current_source_calibration_path = path
        data = _read_json(path)
        transforms = data.get("transforms")
        if not isinstance(transforms, dict):
            return None
        keys = [str(recommendation.get("transform_key", "")).strip(), map_id]
        for key in keys:
            item = transforms.get(key) if key else None
            if isinstance(item, dict):
                self.current_transform_key = key
                return item
        for item in transforms.values():
            if isinstance(item, dict):
                self.current_transform_key = str(recommendation.get("transform_key", "")).strip() or map_id
                return item
        return None

    def _scale_matrix_from_points(self, transform_item: dict | None) -> np.ndarray | None:
        if not isinstance(transform_item, dict):
            return None
        source = transform_item.get("unknown_points")
        target = transform_item.get("template_points")
        if not isinstance(source, list) or not isinstance(target, list):
            return None
        count = min(len(source), len(target))
        if count < 2:
            return None
        try:
            source_points = np.asarray(source[:count], dtype=np.float32)
            target_points = np.asarray(target[:count], dtype=np.float32)
        except (TypeError, ValueError):
            return None
        if source_points.ndim != 2 or target_points.ndim != 2 or source_points.shape[1] < 2 or target_points.shape[1] < 2:
            return None
        return _fit_scale_translation_matrix(source_points[:, :2], target_points[:, :2])

    def _fallback_scale_matrix(self, matrix: np.ndarray, scale: float) -> np.ndarray:
        return np.asarray([[scale, 0.0, matrix[0, 2]], [0.0, scale, matrix[1, 2]]], dtype=np.float32)

    def _set_alignment_mode(self, mode: str) -> None:
        if mode not in {"scale", "matrix"}:
            return
        if mode == "scale" and self.scale_matrix is None:
            messagebox.showinfo("无法切换", "当前记录没有可用的 scale 对齐矩阵。", parent=self)
            return
        if mode == "matrix" and self.matrix_matrix is None:
            messagebox.showinfo("无法切换", "当前记录没有可用的矩阵对齐。", parent=self)
            return
        self.alignment_mode_var.set(mode)
        self._apply_alignment_matrix()

    def _selected_base_matrix(self) -> np.ndarray | None:
        if self.alignment_mode_var.get() == "scale":
            return self.scale_matrix
        return self.matrix_matrix if self.matrix_matrix is not None else self.scale_matrix

    def _current_effective_matrix(self) -> np.ndarray | None:
        matrix = self._selected_base_matrix()
        if matrix is None:
            return None
        effective = np.asarray(matrix, dtype=np.float32).copy()
        effective[0, 2] += float(self.offset_x)
        effective[1, 2] += float(self.offset_y)
        return effective

    def _apply_alignment_matrix(self) -> None:
        if self.template is None or self.roi is None:
            return
        matrix = self._selected_base_matrix()
        if matrix is None:
            return
        self.active_matrix = np.asarray(matrix, dtype=np.float32)
        self.active_scale = _scale_from_matrix(self.active_matrix)
        size = (self.template.shape[1], self.template.shape[0])
        self.warped_roi = cv2.warpAffine(self.roi, self.active_matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if self.roi_structure_source_mask is not None:
            self.structure_mask = cv2.warpAffine(self.roi_structure_source_mask, self.active_matrix, size, flags=cv2.INTER_NEAREST)
        self._update_status()
        self._render()

    def _save_current_transform_to_program(self) -> None:
        map_id = self.map_ids[self.index]
        if self.roi is None or not isinstance(self.current_transform_item, dict):
            messagebox.showinfo("无法保存", "当前没有可用的标定点对。", parent=self)
            return
        try:
            saved = save_point_pair_scale_to_program(self.project, map_id, (self.roi.shape[1], self.roi.shape[0]), self.current_transform_item)
        except (TypeError, ValueError, OSError) as exc:
            messagebox.showerror("Scale保存失败", str(exc), parent=self)
            return
        self._status_base = f"{self._status_base}  已保存CV scale={saved['scale']:.8f}"
        self._update_status()
        messagebox.showinfo("Scale已保存", f"{map_id}\n点对拟合scale：{saved['scale']:.8f}\nCV会固定该比例并重新匹配位置。\n保存位置：\n" + "\n".join(saved["saved_paths"]), parent=self)

    def _load_current(self) -> None:
        self.offset_x = 0
        self.offset_y = 0
        self._update_offset_display()
        self.template = None
        self.roi = None
        self.warped_roi = None
        self.structure_mask = None
        self.roi_structure_source_mask = None
        self.active_matrix = None
        self.scale_matrix = None
        self.matrix_matrix = None
        self.active_scale = None
        self.current_roi_path = None
        self.current_template_path = None
        self.current_source_calibration_path = None
        self.current_transform_key = ""
        self.current_transform_item = None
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
        transform_item = self._source_transform_item(recommendation, map_id)
        if recommendation is not None:
            scale = float(recommendation["scale"])
            affine = recommendation.get("initial_scale_translation_affine")
            calibrated_matrix = transform_item.get("matrix") if isinstance(transform_item, dict) else None
            if _valid_affine(calibrated_matrix):
                matrix = np.asarray(calibrated_matrix, dtype=np.float32)
                position_method = "manual point-pair affine"
            elif _valid_affine(affine):
                matrix = np.asarray(affine, dtype=np.float32)
                position_method = "report affine"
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
        segmentation = segment_map(roi, self.localizer_cfg)
        self.template = template
        self.roi = roi
        self.roi_structure_source_mask = segmentation.map_mask
        self.matrix_matrix = np.asarray(matrix, dtype=np.float32)
        self.scale_matrix = self._scale_matrix_from_points(transform_item)
        if self.scale_matrix is None:
            self.scale_matrix = self._fallback_scale_matrix(self.matrix_matrix, scale)
        self.current_roi_path = roi_path
        self.current_template_path = template_path
        self.current_transform_item = transform_item or recommendation
        self.alignment_mode_var.set("scale" if self.scale_matrix is not None else "matrix")
        score = _sample_score(sample_dir)
        self._status_base = (
            f"{map_id}  {self.index + 1}/{len(self.map_ids)}  sample={sample_dir.name}  "
            f"scale={scale:.6f}  {detail}  structure_score={score}"
        )
        self._apply_alignment_matrix()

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
        mode = self.alignment_mode_var.get()
        scale_text = f"active_scale={self.active_scale:.6f}" if self.active_scale is not None else "active_scale=NA"
        self.status_var.set(f"{self._status_base}  mode={mode}  {scale_text}  manual_offset=({self.offset_x:+d},{self.offset_y:+d})")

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
