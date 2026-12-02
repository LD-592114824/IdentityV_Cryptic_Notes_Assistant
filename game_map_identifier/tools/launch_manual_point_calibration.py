from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import ttk
from typing import Any, Optional

import cv2
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from calibrate_roi_to_template_transform import main as calibrate_main
from src.config import load_project_config
from src.gui import resolve_floor_template_path
from src.utils import imread_unicode
from src.nightmare_layout_catalog import nightmare_runtime_label, nightmare_layouts_for_structure
from src.point_pair_scale import fit_uniform_scale_translation
from src.scale_store import scale_profile_app_config
from src.gui import semantic_cv_confirmed_scale_path


_SAMPLE_DIR_RE = re.compile(
    r"^(?P<timestamp>\d{8}_\d{6}_\d{3})_(?P<prefix>map|nightmare)_(?P<layout>\d{2})_(?P<floor>b1|1st|2nd)$"
)
_DIFFICULTY_BY_PREFIX = {"map": "困难", "nightmare": "噩梦"}
_DIFFICULTY_ORDER = {"困难": 0, "噩梦": 1}
_FLOOR_ORDER = {"b1": 0, "1st": 1, "2nd": 2}


@dataclass(frozen=True)
class RoiCandidate:
    difficulty: str
    map_id: str
    layout: str
    floor: str
    timestamp: str
    candidate_number: int
    sample_dir: Path
    roi_path: Path
    sample_origin: str = ""


def _scan_candidate_roots() -> list[Path]:
    desktop = Path.home() / "Desktop" / "摸金工具"
    return [
        ROOT / "assets" / "debug" / "semantic_cv_location",
        desktop / "_github_identityv_base_20260826" / "game_map_identifier" / "assets" / "debug" / "semantic_cv_location",
        desktop / "_github_identityv_latest_inspect_20260826" / "game_map_identifier" / "assets" / "debug" / "semantic_cv_location",
        desktop / "IdentityV_Cryptic_Notes_Assistant_GitHub" / "game_map_identifier" / "assets" / "debug" / "semantic_cv_location",
    ]


def _parse_candidate_dir(sample_dir: Path) -> Optional[tuple[str, str, str, str]]:
    match = _SAMPLE_DIR_RE.match(sample_dir.name)
    if match is None:
        return None
    prefix = match.group("prefix")
    difficulty = _DIFFICULTY_BY_PREFIX.get(prefix)
    if difficulty is None:
        return None
    layout = f"{prefix}_{match.group('layout')}"
    floor = match.group("floor")
    timestamp = match.group("timestamp")
    return difficulty, layout, floor, timestamp


def _resolve_roi_path(sample_dir: Path) -> Optional[Path]:
    for name in ("original_roi.png", "input_roi.png"):
        roi_path = sample_dir / name
        if roi_path.is_file():
            return roi_path
    return None


def _build_candidates() -> list[RoiCandidate]:
    records: list[RoiCandidate] = []
    seen: set[Path] = set()
    for root in _scan_candidate_roots():
        if not root.is_dir():
            continue
        for sample_dir in sorted(root.iterdir()):
            if not sample_dir.is_dir():
                continue
            parsed = _parse_candidate_dir(sample_dir)
            if parsed is None:
                continue
            roi_path = _resolve_roi_path(sample_dir)
            if roi_path is None:
                continue
            resolved = roi_path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            difficulty, layout, floor, timestamp = parsed
            records.append(
                RoiCandidate(
                    difficulty=difficulty,
                    map_id=f"{layout}_{floor}",
                    layout=layout,
                    floor=floor,
                    timestamp=timestamp,
                    candidate_number=0,
                    sample_dir=sample_dir,
                    roi_path=roi_path,
                )
            )

    # Collection ROIs are real second-floor captures, independent of the
    # localization debug folders. Shared-entry samples remain visibly labelled
    # as such; they are not new captures or training labels for the variant.
    manifest_path = ROOT / "config" / "nightmare_screenshot_samples.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        known = {(item.layout, item.roi_path.resolve()) for item in records}
        for item in manifest.get("samples", []):
            if not isinstance(item, dict) or not item.get("image"):
                continue
            raw_label = str(item.get("map_id", ""))
            structure = nightmare_runtime_label(raw_label)
            if structure not in {"nightmare_21", "nightmare_22", "nightmare_23", "nightmare_24", "nightmare_25", "nightmare_26"}:
                continue
            floor = str(item.get("entry_floor", "2nd"))
            if floor != "2nd":
                continue
            path = Path(str(item["image"]))
            path = (path if path.is_absolute() else ROOT / path).resolve()
            if not path.is_file():
                continue
            match = re.search(r"(\d{8}_\d{6}_\d{3})$", path.stem)
            timestamp = match.group(1) if match else str(item.get("created_at", ""))
            layouts = nightmare_layouts_for_structure(structure)
            for layout in layouts:
                if int(layout.rsplit("_", 1)[1]) < 22 or (layout, path) in known:
                    continue
                origin = f"采样组 {raw_label}"
                if layout != structure:
                    origin = f"共享 {structure} 侧门样本，非 {layout} 独立采集"
                records.append(RoiCandidate("噩梦", f"{layout}_{floor}", layout, floor, timestamp, 0, path.parent, path, origin))
                known.add((layout, path))

    groups: dict[tuple[str, str, str], list[RoiCandidate]] = {}
    for candidate in records:
        groups.setdefault((candidate.difficulty, candidate.layout, candidate.floor), []).append(candidate)

    ordered: list[RoiCandidate] = []
    for key in sorted(groups, key=lambda item: (_DIFFICULTY_ORDER.get(item[0], 99), item[1], _FLOOR_ORDER.get(item[2], 99))):
        group = sorted(groups[key], key=lambda item: item.timestamp, reverse=True)
        for index, candidate in enumerate(group, 1):
            ordered.append(
                RoiCandidate(
                    difficulty=candidate.difficulty,
                    map_id=candidate.map_id,
                    layout=candidate.layout,
                    floor=candidate.floor,
                    timestamp=candidate.timestamp,
                    candidate_number=index,
                    sample_dir=candidate.sample_dir,
                    roi_path=candidate.roi_path,
                    sample_origin=candidate.sample_origin,
                )
            )
    return ordered


def _difficulty_from_map_id(map_id: str) -> str:
    return "噩梦" if map_id.startswith("nightmare_") else "困难"


def _map_id_from_hint(map_id: str) -> str:
    if map_id:
        return map_id
    return ""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, json.JSONDecodeError):
        return {}


def _resolve_config_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _formal_transform_path(app: dict[str, Any], map_id: str) -> Path:
    floor = map_id.rsplit("_", 1)[-1]
    if floor == "2nd":
        configured = app.get("second_floor_roi_to_template_transform_path", "config/second_floor_roi_to_template_transform.json")
    else:
        configured = app.get("roi_to_template_transform_path", "config/roi_to_template_transform.json")
    return _resolve_config_path(ROOT, str(configured))


def _transform_item(data: dict[str, Any], key: str) -> dict[str, Any] | None:
    transforms = data.get("transforms")
    if isinstance(transforms, dict) and isinstance(transforms.get(key), dict):
        return transforms[key]
    item = data.get(key)
    if isinstance(item, dict):
        return item
    if key == "global" and isinstance(data.get("global"), dict):
        return data["global"]
    return None


def _same_file(left: object, right: Path) -> bool:
    raw = str(left or "").strip()
    if not raw:
        return False
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    try:
        return path.resolve() == right.resolve()
    except OSError:
        return False


def _candidate_calibration_status(
    candidate: RoiCandidate,
    *,
    app: dict[str, Any],
    output_name: str,
    save_key: str,
    json_cache: Optional[dict[Path, dict[str, Any]]] = None,
) -> str:
    def cached_read(path: Path) -> dict[str, Any]:
        if json_cache is None:
            return _read_json(path)
        if path not in json_cache:
            json_cache[path] = _read_json(path)
        return json_cache[path]

    scale_app = scale_profile_app_config(app, "nightmare" if candidate.map_id.startswith("nightmare_") else "difficulty")
    confirmed = cached_read(semantic_cv_confirmed_scale_path(ROOT, scale_app))
    confirmed_layouts = confirmed.get("layouts", {})
    scales = confirmed_layouts.get(candidate.map_id, {}) if isinstance(confirmed_layouts, dict) else {}
    if isinstance(scales, dict) and any(isinstance(record, dict) and isinstance(record.get("scale"), (float, int)) and record["scale"] > 0 for record in scales.values()):
        return "Scale已写入(同楼层)"
    formal = cached_read(_formal_transform_path(app, candidate.map_id))
    formal_item = _transform_item(formal, candidate.map_id)
    if isinstance(formal_item, dict):
        if _same_file(formal_item.get("unknown_image"), candidate.roi_path):
            return "已写入程序"
        return "已写入程序(同楼层)"
    if candidate.floor != "2nd":
        global_item = _transform_item(formal, "global")
        if isinstance(global_item, dict) and _same_file(global_item.get("unknown_image"), candidate.roi_path):
            return "已写入程序(global)"

    output_path = ROOT / "assets" / "debug" / "manual_scale_calibration" / candidate.map_id / output_name
    candidate_data = cached_read(output_path)
    item = _transform_item(candidate_data, save_key) or _transform_item(candidate_data, candidate.map_id)
    if isinstance(item, dict):
        if _same_file(item.get("unknown_image"), candidate.roi_path):
            return "待验收保存"
        return "同楼层有候选"
    return "未标定"


class RoiPicker(tk.Tk):
    def __init__(self, *, initial_map_id: str = "", output_name: str = "manual_selected_point_pairs.json", save_key: str = "manual_selected_roi") -> None:
        super().__init__()
        self.title("精细标定 ROI 选择器")
        self.geometry("1360x860")
        self.minsize(1080, 720)
        self.candidates = _build_candidates()
        if not self.candidates:
            raise RuntimeError("未找到可用于精细标定的 ROI 样本")

        self.selection: Optional[RoiCandidate] = None
        self.output_name = output_name
        self.save_key = save_key
        self.project = load_project_config(app_config_path=ROOT / "config" / "config.json")
        status_json_cache: dict[Path, dict[str, Any]] = {}
        self.calibration_status = {
            (candidate.map_id, candidate.roi_path.resolve()): _candidate_calibration_status(
                candidate,
                app=self.project.app,
                output_name=self.output_name,
                save_key=self.save_key,
                json_cache=status_json_cache,
            )
            for candidate in self.candidates
        }
        self.preview_photo: Optional[ImageTk.PhotoImage] = None
        self.difficulty_var = tk.StringVar()
        self.layout_var = tk.StringVar()
        self.floor_var = tk.StringVar()
        self.status_var = tk.StringVar(value="先选难度、地图号、楼层号和样本序号；列表会标出已写入、待保存和未标定状态。")
        self.summary_var = tk.StringVar(value="")

        self._by_difficulty: dict[str, list[RoiCandidate]] = {}
        self._layouts_by_difficulty: dict[str, list[str]] = {}
        self._floors_by_difficulty_layout: dict[tuple[str, str], list[str]] = {}
        self._samples: list[RoiCandidate] = []
        self._initial_map_id = _map_id_from_hint(initial_map_id)
        self._build_indexes()
        self._build_ui()
        self._seed_initial_selection()

    def _build_indexes(self) -> None:
        for candidate in self.candidates:
            self._by_difficulty.setdefault(candidate.difficulty, []).append(candidate)
            if candidate.layout not in self._layouts_by_difficulty.setdefault(candidate.difficulty, []):
                self._layouts_by_difficulty[candidate.difficulty].append(candidate.layout)
            key = (candidate.difficulty, candidate.layout)
            self._floors_by_difficulty_layout.setdefault(key, [])
            if candidate.floor not in self._floors_by_difficulty_layout[key]:
                self._floors_by_difficulty_layout[key].append(candidate.floor)

        for difficulty in self._by_difficulty:
            self._layouts_by_difficulty[difficulty].sort(key=self._layout_sort_key)
        for number in range(22, 27):
            layout = f"nightmare_{number:02d}"
            if layout not in self._layouts_by_difficulty.get("噩梦", []):
                continue
            floors = self._floors_by_difficulty_layout.setdefault(("噩梦", layout), [])
            for floor in _FLOOR_ORDER:
                if resolve_floor_template_path(self.project.app, layout, floor) and floor not in floors:
                    floors.append(floor)
        for floors in self._floors_by_difficulty_layout.values():
            floors.sort(key=lambda item: _FLOOR_ORDER.get(item, 99))

    @staticmethod
    def _layout_sort_key(layout: str) -> tuple[str, int, str]:
        match = re.match(r"^(?P<prefix>map|nightmare)_(?P<layout>\d+)$", layout)
        if match is None:
            return (layout, 0, layout)
        return (match.group("prefix"), int(match.group("layout")), layout)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self, padding=14)
        outer.pack(fill="both", expand=True)

        left = ttk.Frame(outer)
        left.pack(side="left", fill="y")
        right = ttk.Frame(outer)
        right.pack(side="right", fill="both", expand=True, padx=(14, 0))

        controls = ttk.Frame(left)
        controls.pack(fill="x", pady=(0, 10))
        controls.columnconfigure(1, weight=1)

        ttk.Label(controls, text="难度").grid(row=0, column=0, sticky="w", pady=4)
        self.difficulty_box = ttk.Combobox(controls, textvariable=self.difficulty_var, state="readonly", width=24)
        self.difficulty_box.grid(row=0, column=1, sticky="ew", pady=4)
        self.difficulty_box.bind("<<ComboboxSelected>>", lambda _event: self._on_difficulty_change())

        ttk.Label(controls, text="地图号").grid(row=1, column=0, sticky="w", pady=4)
        self.layout_box = ttk.Combobox(controls, textvariable=self.layout_var, state="readonly", width=24)
        self.layout_box.grid(row=1, column=1, sticky="ew", pady=4)
        self.layout_box.bind("<<ComboboxSelected>>", lambda _event: self._on_layout_change())

        ttk.Label(controls, text="楼层号").grid(row=2, column=0, sticky="w", pady=4)
        self.floor_box = ttk.Combobox(controls, textvariable=self.floor_var, state="readonly", width=24)
        self.floor_box.grid(row=2, column=1, sticky="ew", pady=4)
        self.floor_box.bind("<<ComboboxSelected>>", lambda _event: self._refresh_samples())

        ttk.Label(left, text="样本序号", anchor="w").pack(fill="x", pady=(10, 4))
        sample_frame = ttk.Frame(left)
        sample_frame.pack(fill="both", expand=True)
        self.sample_list = tk.Listbox(sample_frame, height=24, exportselection=False)
        scrollbar = ttk.Scrollbar(sample_frame, orient="vertical", command=self.sample_list.yview)
        self.sample_list.configure(yscrollcommand=scrollbar.set)
        self.sample_list.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.sample_list.bind("<<ListboxSelect>>", lambda _event: self._on_sample_change())
        self.sample_list.bind("<Double-Button-1>", lambda _event: self._confirm())

        ttk.Button(left, text="打开标定", command=self._confirm).pack(fill="x", pady=(12, 6))
        ttk.Label(left, textvariable=self.status_var, wraplength=380, justify="left").pack(fill="x", pady=(4, 0))

        ttk.Label(right, textvariable=self.summary_var, anchor="w").pack(fill="x", pady=(0, 8))
        self.preview_label = ttk.Label(right, anchor="center")
        self.preview_label.pack(fill="both", expand=True)

        footer = ttk.Label(
            self,
            text="先切难度，再切地图号和楼层号；样本序号按同一布局的时间戳倒序排列。",
            anchor="w",
        )
        footer.pack(fill="x", padx=14, pady=(0, 12))

    def _seed_initial_selection(self) -> None:
        difficulties = sorted(self._by_difficulty, key=lambda value: _DIFFICULTY_ORDER.get(value, 99))
        if self._initial_map_id:
            target_difficulty = _difficulty_from_map_id(self._initial_map_id)
        else:
            target_difficulty = difficulties[0]
        if target_difficulty not in self._by_difficulty:
            target_difficulty = difficulties[0]
        self.difficulty_var.set(target_difficulty)
        self._refresh_layouts(preferred_map_id=self._initial_map_id)

    def _refresh_layouts(self, *, preferred_map_id: str = "") -> None:
        difficulty = self.difficulty_var.get().strip()
        layouts = self._layouts_by_difficulty.get(difficulty, [])
        self.difficulty_box["values"] = sorted(self._by_difficulty, key=lambda value: _DIFFICULTY_ORDER.get(value, 99))
        self.layout_box["values"] = layouts
        preferred_layout = preferred_map_id.rsplit("_", 1)[0] if preferred_map_id else ""
        if preferred_layout in layouts:
            self.layout_var.set(preferred_layout)
        elif self.layout_var.get() not in layouts:
            self.layout_var.set(layouts[0] if layouts else "")
        self._refresh_floors(preferred_map_id=preferred_map_id)

    def _refresh_floors(self, *, preferred_map_id: str = "") -> None:
        difficulty = self.difficulty_var.get().strip()
        layout = self.layout_var.get().strip()
        key = (difficulty, layout)
        floors = self._floors_by_difficulty_layout.get(key, [])
        self.floor_box["values"] = floors
        preferred_floor = preferred_map_id.rsplit("_", 1)[1] if preferred_map_id else ""
        if preferred_floor in floors:
            self.floor_var.set(preferred_floor)
        elif self.floor_var.get() not in floors:
            self.floor_var.set(floors[0] if floors else "")
        self._refresh_samples()

    def _on_difficulty_change(self) -> None:
        self._refresh_layouts()

    def _on_layout_change(self) -> None:
        self._refresh_floors()

    def _refresh_samples(self) -> None:
        difficulty = self.difficulty_var.get().strip()
        layout = self.layout_var.get().strip()
        floor = self.floor_var.get().strip()
        self.sample_list.delete(0, tk.END)
        self._samples = []

        if not difficulty or not layout or not floor:
            self.summary_var.set("")
            self.preview_label.configure(image="")
            return

        records = [
            candidate
            for candidate in self.candidates
            if candidate.difficulty == difficulty and candidate.layout == layout and candidate.floor == floor
        ]
        self._samples = records
        for item in records:
            status = self.calibration_status.get((item.map_id, item.roi_path.resolve()), "未标定")
            self.sample_list.insert(
                tk.END,
                f"[{status}] {item.candidate_number:03d}  {item.timestamp}  {item.roi_path.name}  {item.sample_origin}",
            )

        if records:
            self.sample_list.selection_set(0)
            self.sample_list.activate(0)
            self.sample_list.see(0)
            self._show_preview(records[0])
        else:
            self.preview_label.configure(image="")
            self.summary_var.set(f"{layout}_{floor} 没有可用样本")
        status_counts: dict[str, int] = {}
        for item in records:
            status_counts[self.calibration_status.get((item.map_id, item.roi_path.resolve()), "未标定")] = status_counts.get(
                self.calibration_status.get((item.map_id, item.roi_path.resolve()), "未标定"), 0
            ) + 1
        status_text = "；".join(f"{key} {value}" for key, value in status_counts.items()) if status_counts else "无样本"
        self.status_var.set(f"当前 {layout}_{floor}：{status_text}。选择一张 ROI 后打开标定。")

    def _on_sample_change(self) -> None:
        selection = self.sample_list.curselection()
        if not selection:
            return
        index = int(selection[0])
        if 0 <= index < len(self._samples):
            self._show_preview(self._samples[index])

    def _show_preview(self, candidate: RoiCandidate) -> None:
        image = imread_unicode(candidate.roi_path)
        if image is None:
            self.preview_label.configure(image="")
            self.summary_var.set(f"{candidate.map_id} / {candidate.roi_path.name} | {candidate.sample_origin} 预览失败")
            return
        preview = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        preview.thumbnail((820, 640), Image.Resampling.LANCZOS)
        self.preview_photo = ImageTk.PhotoImage(preview)
        self.preview_label.configure(image=self.preview_photo)
        self.summary_var.set(
            f"{candidate.difficulty} | {candidate.map_id} | 样本 {candidate.candidate_number:03d} | "
            f"{self.calibration_status.get((candidate.map_id, candidate.roi_path.resolve()), '未标定')} | {candidate.roi_path.name} | {candidate.sample_origin}"
        )

    def _current_candidate(self) -> Optional[RoiCandidate]:
        selection = self.sample_list.curselection()
        if not selection:
            return None
        index = int(selection[0])
        if 0 <= index < len(self._samples):
            return self._samples[index]
        return None

    def _confirm(self) -> None:
        candidate = self._current_candidate()
        if candidate is None:
            self.status_var.set("请先选择一张 ROI。")
            return
        self.selection = candidate
        payload = {
            "difficulty": candidate.difficulty,
            "map_id": candidate.map_id,
            "layout": candidate.layout,
            "floor": candidate.floor,
            "candidate_number": candidate.candidate_number,
            "sample_dir": str(candidate.sample_dir),
            "roi_path": str(candidate.roi_path),
            "sample_origin": candidate.sample_origin,
        }
        selection_path = ROOT / "assets" / "debug" / "manual_scale_calibration" / candidate.map_id / "manual_roi_selection.json"
        selection_path.parent.mkdir(parents=True, exist_ok=True)
        selection_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.status_var.set(f"已选择 {candidate.map_id} 的第 {candidate.candidate_number:03d} 个样本，正在打开标定工具...")
        self.update_idletasks()
        self.after(50, self.destroy)


def _run_calibration(candidate: RoiCandidate, output_name: str, save_key: str, window_title_suffix: str) -> int:
    project = load_project_config(app_config_path=ROOT / "config" / "config.json")
    template_path = resolve_floor_template_path(project.app, candidate.map_id, candidate.floor)
    if template_path is None or not template_path.is_file():
        raise RuntimeError(f"Clean collection template is unavailable: {template_path}")
    if not candidate.roi_path.is_file():
        raise RuntimeError(f"Selected ROI is unavailable: {candidate.roi_path}")

    output_path = ROOT / "assets" / "debug" / "manual_scale_calibration" / candidate.map_id / output_name
    sys.argv = [
        "calibrate_roi_to_template_transform.py",
        "--map-id",
        candidate.map_id,
        "--unknown-image",
        str(candidate.roi_path),
        "--template",
        str(template_path),
        "--output",
        str(output_path),
        "--per-map",
        "--save-key",
        save_key,
        "--window-title",
        f"{candidate.map_id}_{window_title_suffix}",
    ]
    result = calibrate_main()
    if result != 0:
        return result

    try:
        _open_alignment_review(candidate, output_path, save_key)
    except Exception as exc:
        print(f"alignment review launch failed: {exc}", file=sys.stderr)
    return 0


def _extract_transform(output_path: Path, map_id: str, save_key: str) -> dict:
    payload = json.loads(output_path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"unexpected calibration output: {output_path}")
    transforms = payload.get("transforms", {})
    if not isinstance(transforms, dict):
        raise RuntimeError(f"missing transforms in calibration output: {output_path}")
    item = transforms.get(save_key)
    if not isinstance(item, dict):
        item = transforms.get(map_id)
    if not isinstance(item, dict):
        raise RuntimeError(f"cannot find calibration transform for {map_id} in {output_path}")
    matrix = item.get("matrix")
    if not (isinstance(matrix, list) and len(matrix) == 2 and all(isinstance(row, list) and len(row) == 3 for row in matrix)):
        raise RuntimeError(f"invalid affine matrix in calibration output: {output_path}")
    return item


def _fit_scale_from_matrix(matrix: list[list[float]]) -> float:
    row0 = matrix[0]
    row1 = matrix[1]
    scale_x = float((float(row0[0]) ** 2 + float(row0[1]) ** 2) ** 0.5)
    scale_y = float((float(row1[0]) ** 2 + float(row1[1]) ** 2) ** 0.5)
    return (scale_x + scale_y) / 2.0


def _open_alignment_review(candidate: RoiCandidate, output_path: Path, save_key: str) -> None:
    transform = _extract_transform(output_path, candidate.map_id, save_key)
    matrix = transform["matrix"]
    scale_matrix = fit_uniform_scale_translation(transform.get("unknown_points"), transform.get("template_points"))
    scale = float(scale_matrix[0, 0])
    review_dir = ROOT / "assets" / "debug" / "manual_scale_calibration" / candidate.map_id
    review_dir.mkdir(parents=True, exist_ok=True)
    review_path = review_dir / "manual_scale_alignment_review.json"
    review_payload = {
        "version": 1,
        "description": "Auto-generated review for manual precise point-pair calibration.",
        "layouts": {
            candidate.map_id: {
                "status": "reliable",
                "method": "manual_precise_point_pairs_scale_fit",
                "roi_path": str(candidate.roi_path),
                "scale": scale,
                "initial_scale_translation_affine": matrix,
                "source_calibration": str(output_path),
                "transform_key": save_key,
            }
        },
    }
    review_path.write_text(json.dumps(review_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    evaluator = ROOT / "tools" / "evaluate_roi_to_template_alignment.py"
    python_exe = Path(sys.executable)
    subprocess.Popen(
        [
            str(python_exe),
            str(evaluator),
            "--config",
            str(ROOT / "config" / "config.json"),
            "--map-id",
            candidate.map_id,
            "--recommendations",
            str(review_path),
            "--status",
            "reliable",
            "--only-map-id",
            candidate.map_id,
        ],
        cwd=str(ROOT.parent),
        shell=False,
    )


def run() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map-id", default="", help="initial map selection, e.g. nightmare_04_2nd")
    parser.add_argument("--output-name", default="manual_selected_point_pairs.json")
    parser.add_argument("--save-key", default="manual_selected_roi")
    parser.add_argument("--window-title-suffix", default="manual_scale_calibration")
    parser.add_argument("--pick-roi", action="store_true", help="open the ROI picker before calibration")
    args = parser.parse_args()

    selection_payload: dict[str, object] | None = None
    if args.map_id:
        selection_path = ROOT / "assets" / "debug" / "manual_scale_calibration" / args.map_id / "manual_roi_selection.json"
        if selection_path.is_file():
            payload = json.loads(selection_path.read_text(encoding="utf-8-sig"))
            if str(payload.get("map_id", "")) == args.map_id:
                selection_payload = payload

    if args.pick_roi or selection_payload is None:
        picker = RoiPicker(initial_map_id=args.map_id, output_name=args.output_name, save_key=args.save_key)
        picker.mainloop()
        if picker.selection is None:
            return 1
        return _run_calibration(picker.selection, args.output_name, args.save_key, args.window_title_suffix)

    candidate = RoiCandidate(
        difficulty=str(selection_payload.get("difficulty", _difficulty_from_map_id(str(selection_payload["map_id"])))),
        map_id=str(selection_payload["map_id"]),
        layout=str(selection_payload.get("layout", str(selection_payload["map_id"]).rsplit("_", 1)[0])),
        floor=str(selection_payload.get("floor", str(selection_payload["map_id"]).rsplit("_", 1)[1])),
        timestamp="",
        candidate_number=int(selection_payload.get("candidate_number", 1)),
        sample_dir=Path(str(selection_payload["sample_dir"])),
        roi_path=Path(str(selection_payload["roi_path"])),
        sample_origin=str(selection_payload.get("sample_origin", "")),
    )
    return _run_calibration(candidate, args.output_name, args.save_key, args.window_title_suffix)


if __name__ == "__main__":
    raise SystemExit(run())
