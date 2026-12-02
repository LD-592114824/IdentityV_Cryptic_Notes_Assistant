from __future__ import annotations

import argparse
import ctypes
import json
import re
import statistics
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageTk
import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime_diagnostics import diagnostic_event, diagnostic_path, mark_clean_exit
from src.recognition_profiles import get_recognition_profile
from src.gui import (
    difficulty_zhanshi_route_variant,
    nightmare_route_map_version,
    nightmare_zhanshi_route_variant,
)
from src.config import save_app_config
from src.windows import enable_physical_pixel_coordinates
from tools.run_f2_f5_roi_replay import (
    ALIGNMENT_ROI,
    GAME_CLIENT_SIZE,
    ReplaySample,
    create_app as create_replay_app,
    discover_samples,
    group_samples,
)


POLL_INTERVAL_MS = 20
DEFAULT_CYCLES = 100
DEFAULT_BETWEEN_CYCLES_MS = 0
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_VISIBLE_HOLD_MS = 200
FILTER_CACHE_VERSION = 1

DIFFICULTY_ROUTE_LABELS = {
    "lianghapi": "凉哈皮",
    "zhanshi": "展十",
}
NIGHTMARE_ROUTE_LABELS = {
    "clean_template": "干净模板",
    "zhanshi": "展十",
    "lianghapi": "凉哈皮",
}
ZHANSHI_VARIANT_LABELS = {
    "fast": "速刷版",
    "full_coffin": "全棺版",
}


def _label_for_value(labels: dict[str, str], value: str, default: str) -> str:
    return labels.get(value, labels[default])


def _value_for_label(labels: dict[str, str], label: str, default: str) -> str:
    reverse = {display: key for key, display in labels.items()}
    return reverse.get(label, default)


class DebugImageViewer:
    """Scrollable viewer for the current ROI's model and CV debug images."""

    CANDIDATE_IMAGE_RE = re.compile(r"^candidate_(\d{2})(?:(_rejected)|(_bg_conflict))?\.png$", re.IGNORECASE)

    MODEL_IMAGE_ORDER = (
        "four_state_on_original_roi.png",
        "fog_background_on_original_roi.png",
        "three_state_on_original_roi.png",
        "input_masked_roi.png",
        "bg_mask_raw.png",
        "fog_mask_raw.png",
        "transition_mask_raw.png",
        "structure_mask_raw.png",
        "bg_mask.png",
        "fog_mask.png",
        "transition_mask.png",
        "structure_mask.png",
        "map_mask.png",
        "bg_probability.png",
        "fog_probability.png",
        "transition_probability.png",
        "structure_probability.png",
    )
    CV_IMAGE_ORDER = (
        "floor_tabs.png",
        "input_roi.png",
        "original_roi.png",
        "fog_background_on_original_roi.png",
        "three_state_on_original_roi.png",
        "roi.png",
        "corridor_mask.png",
        "room_mask.png",
        "map_mask.png",
        "visible_mask.png",
        "valid_mask.png",
        "unknown_mask.png",
        "fog_mask.png",
        "known_background_mask.png",
        "edge_after_ignore_mask.png",
        "edge_mask.png",
        "stair_mask.png",
        "ignore_mask.png",
        "player_marker_ignore_mask.png",
        "yellow_door_ignore_mask.png",
        "fast_player_marker_ignore_mask.png",
        "fast_map_icon_ignore_mask.png",
        "semantic_player_marker_fill_mask.png",
        "M_safe.png",
        "distance_D.png",
        "fog_core_seed.png",
        "fog_core.png",
        "fog_blend_seed.png",
        "fog_blend.png",
        "fog_veto.png",
        "narrow_edge.png",
        "bg_core_seed.png",
        "bg_color_support.png",
        "Pbg_ring.png",
        "bg_stable_candidate.png",
        "bg_edge_candidate.png",
        "BG_full.png",
        "BG_core_hard.png",
        "BG_edge_hard.png",
        "BG_hard.png",
        "bg_confidence.png",
        "player_candidates.png",
        "candidates_on_template.png",
        "candidate_score_grid.png",
    )

    @classmethod
    def _ordered_paths(
        cls,
        directory: Path,
        order: tuple[str, ...],
        *,
        exclude_names: set[str] | frozenset[str] = frozenset(),
    ) -> list[Path]:
        paths = [directory / name for name in order if (directory / name).is_file() and name not in exclude_names]
        ordered = set(paths)
        paths.extend(
            path
            for path in sorted(directory.glob("*.png"))
            if path not in ordered and path.name not in exclude_names
        )
        return paths

    @classmethod
    def _cv_image_paths(cls, directory: Path) -> list[Path]:
        paths = [directory / name for name in cls.CV_IMAGE_ORDER if (directory / name).is_file()]
        ordered = set(paths)
        paths.extend(
            path
            for path in sorted(directory.glob("*.png"))
            if path not in ordered
            and not path.name.startswith("segformer_")
            and not cls.CANDIDATE_IMAGE_RE.match(path.name)
            and path.name != "candidate_score_grid.png"
        )
        return paths

    @classmethod
    def _candidate_image_groups(cls, directory: Path) -> list[tuple[str, list[Path]]]:
        grouped: dict[str, list[Path]] = {}
        for path in sorted(directory.glob("candidate_*.png")):
            match = cls.CANDIDATE_IMAGE_RE.match(path.name)
            if match is None:
                continue
            grouped.setdefault(match.group(1), []).append(path)

        def sort_key(path: Path) -> tuple[int, str]:
            if path.name.endswith("_bg_conflict.png"):
                return 1, path.name
            return 0, path.name

        groups: list[tuple[str, list[Path]]] = []
        overview = directory / "candidate_score_grid.png"
        if overview.is_file():
            groups.append(("候选总览", [overview]))
        for number in sorted(grouped, key=lambda value: int(value)):
            paths = sorted(grouped[number], key=sort_key)
            label = f"候选{int(number):02d}"
            if any(path.name.endswith("_rejected.png") for path in paths):
                label += "（BG拒绝）"
            groups.append((label, paths))
        return groups

    @staticmethod
    def _preferred_image_index(paths: list[Path]) -> int:
        preferred_names = (
            "edge_after_ignore_mask.png",
            "edge_mask.png",
            "four_state_on_original_roi.png",
            "fog_background_on_original_roi.png",
            "three_state_on_original_roi.png",
            "segformer_fog_background_on_original_roi.png",
            "segformer_three_state_on_original_roi.png",
            "segformer_four_state_on_original_roi.png",
            "segformer_map_mask.png",
            "segformer_structure_mask.png",
            "segformer_bg_mask.png",
            "segformer_transition_mask.png",
            "segformer_input_masked_roi.png",
        )
        for preferred in preferred_names:
            for index, path in enumerate(paths):
                if path.name == preferred:
                    return index
        return 0

    @staticmethod
    def _is_complete_debug_dir(directory: Path) -> bool:
        if not directory.is_dir():
            return False
        if not (directory / "result.json").is_file():
            return False
        return all(
            (directory / model_dir / "four_state_on_original_roi.png").is_file()
            and (directory / model_dir / "bg_mask.png").is_file()
            for model_dir in ("segformer_62", "segformer_148")
        )

    def __init__(self, parent: Any, debug_dir: Path, title: str) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.parent = parent
        self.debug_root = Path(debug_dir)
        self.window = tk.Toplevel(parent)
        self.window.title(f"G定位调试查看：{title}")
        self.window.geometry("1500x900")
        self.window.minsize(900, 600)
        self.window.configure(bg="#111820")
        self.window.transient(parent)
        self.zoom = 1.0
        self.photo: Optional[ImageTk.PhotoImage] = None
        self.image: Optional[Image.Image] = None
        self._leaf_node_to_path: dict[str, Path] = {}
        self._path_to_label: dict[Path, str] = {}
        self.paths: list[Path] = []
        self._path_to_index: dict[Path, int] = {}

        toolbar = tk.Frame(self.window, bg="#111820")
        toolbar.pack(fill="x", padx=8, pady=8)
        self.name_var = tk.StringVar(value="")
        tk.Label(toolbar, textvariable=self.name_var, bg="#111820", fg="#d9e2e8").pack(side="left", padx=(0, 18))
        tk.Label(toolbar, text="Fog/Unknown", bg="#37aa37", fg="white", padx=6).pack(side="left", padx=3)
        tk.Label(toolbar, text="Known BG", bg="#aa419e", fg="white", padx=6).pack(side="left", padx=3)
        tk.Label(toolbar, text="Structure", bg="#d2912d", fg="white", padx=6).pack(side="left", padx=3)
        tk.Label(toolbar, text="Transition", bg="#1eaade", fg="white", padx=6).pack(side="left", padx=3)
        ttk.Button(toolbar, text="缩小", command=lambda: self._set_zoom(self.zoom / 1.25)).pack(side="left")
        ttk.Button(toolbar, text="100%", command=lambda: self._set_zoom(1.0)).pack(side="left", padx=5)
        ttk.Button(toolbar, text="放大", command=lambda: self._set_zoom(self.zoom * 1.25)).pack(side="left")
        self.zoom_var = tk.StringVar(value="100%")
        tk.Label(toolbar, textvariable=self.zoom_var, bg="#111820", fg="#9fb0bc").pack(side="left", padx=10)

        body = tk.Frame(self.window, bg="#111820")
        body.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        left = tk.Frame(body, bg="#111820")
        left.pack(side="left", fill="y", padx=(0, 8))
        self.tree = ttk.Treeview(left, show="tree", selectmode="browse", height=36)
        self.tree.pack(side="left", fill="y")
        left_scroll = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        left_scroll.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=left_scroll.set)
        canvas_frame = tk.Frame(body, bg="black")
        canvas_frame.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(canvas_frame, bg="black", highlightthickness=0)
        self.x_scroll = ttk.Scrollbar(canvas_frame, orient="horizontal", command=self.canvas.xview)
        self.y_scroll = ttk.Scrollbar(canvas_frame, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=self.x_scroll.set, yscrollcommand=self.y_scroll.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.y_scroll.grid(row=0, column=1, sticky="ns")
        self.x_scroll.grid(row=1, column=0, sticky="ew")
        canvas_frame.rowconfigure(0, weight=1)
        canvas_frame.columnconfigure(0, weight=1)

        self._build_tree()
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        self.canvas.bind("<ButtonPress-1>", lambda event: self.canvas.scan_mark(event.x, event.y))
        self.canvas.bind("<B1-Motion>", lambda event: self.canvas.scan_dragto(event.x, event.y, gain=1))
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.window.bind("+", lambda _event: self._set_zoom(self.zoom * 1.25))
        self.window.bind("-", lambda _event: self._set_zoom(self.zoom / 1.25))
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        if self.paths:
            preferred_index = self._preferred_image_index(self.paths)
            self._select_current_tree_leaf(preferred_index)
            self._load(preferred_index)
        self.window.after(80, self._focus)

    def _build_tree(self) -> None:
        self.tree.delete(*self.tree.get_children())
        self._leaf_node_to_path.clear()
        self._path_to_label.clear()
        self.paths.clear()
        groups = (
            (
                "62样本模型",
                self._ordered_paths(
                    self.debug_root / "segformer_62",
                    self.MODEL_IMAGE_ORDER,
                    exclude_names={"edge_after_ignore_mask.png"},
                ),
            ),
            (
                "148样本模型",
                self._ordered_paths(
                    self.debug_root / "segformer_148",
                    self.MODEL_IMAGE_ORDER,
                    exclude_names={"edge_after_ignore_mask.png"},
                ),
            ),
            ("传统CV与输入", self._cv_image_paths(self.debug_root)),
        )
        for label, paths in groups:
            if not paths:
                continue
            group_id = self.tree.insert("", "end", text=f"{label} ({len(paths)})", open=True)
            for path in paths:
                leaf_id = self.tree.insert(group_id, "end", text=path.name)
                self._leaf_node_to_path[leaf_id] = path
                self._path_to_label[path] = label
                self.paths.append(path)
        candidate_groups = self._candidate_image_groups(self.debug_root)
        if candidate_groups:
            candidate_root = self.tree.insert("", "end", text=f"候选 ({len(candidate_groups)})", open=True)
            for label, paths in candidate_groups:
                if not paths:
                    continue
                group_id = self.tree.insert(candidate_root, "end", text=label, open=True)
                for path in paths:
                    leaf_id = self.tree.insert(group_id, "end", text=path.name)
                    self._leaf_node_to_path[leaf_id] = path
                    self._path_to_label[path] = label
                    self.paths.append(path)
        self._path_to_index = {path: index for index, path in enumerate(self.paths)}

    def _select_current_tree_leaf(self, index: int) -> None:
        if not hasattr(self, "_path_to_index") or index < 0 or index >= len(self.paths):
            return
        current_path = self.paths[index]
        for item_id, path in self._leaf_node_to_path.items():
            if path == current_path:
                self.tree.selection_set(item_id)
                self.tree.see(item_id)
                return

    def _on_select(self, _event: Any) -> None:
        selection = self.tree.selection()
        if not selection:
            return
        item_id = selection[0]
        path = self._leaf_node_to_path.get(item_id)
        if path is None:
            return
        index = self._path_to_index.get(path)
        if index is None:
            return
        self._load(index)

    def _focus(self) -> None:
        self.window.lift()
        self.window.focus_force()

    def close(self) -> None:
        try:
            self.window.destroy()
        finally:
            try:
                self.parent.lift()
                self.parent.focus_force()
            except Exception:
                pass

    def _load(self, index: int) -> None:
        try:
            self.image = Image.open(self.paths[index]).convert("RGB")
        except (OSError, IndexError):
            return
        path = self.paths[index]
        self.name_var.set(f"{self._path_to_label.get(path, '调试输出')} / {path.name}")
        self._render()

    def _set_zoom(self, value: float) -> None:
        self.zoom = max(0.10, min(6.0, float(value)))
        self._render()

    def _render(self) -> None:
        if self.image is None:
            return
        width = max(1, int(round(self.image.width * self.zoom)))
        height = max(1, int(round(self.image.height * self.zoom)))
        resized = self.image.resize((width, height), Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.canvas.configure(scrollregion=(0, 0, width, height))
        self.zoom_var.set(f"{self.zoom * 100:.0f}%")

    def _on_wheel(self, event: Any) -> str:
        self._set_zoom(self.zoom * (1.1 if event.delta > 0 else 1 / 1.1))
        return "break"


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def process_resource_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "thread_count": threading.active_count(),
    }
    if not sys.platform.startswith("win"):
        return snapshot
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        user32.GetGuiResources.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        user32.GetGuiResources.restype = ctypes.c_ulong
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        process = kernel32.GetCurrentProcess()
        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(counters)
        if psapi.GetProcessMemoryInfo(
            process,
            ctypes.byref(counters),
            counters.cb,
        ):
            snapshot.update(
                {
                    "working_set_mb": round(counters.WorkingSetSize / (1024 * 1024), 3),
                    "peak_working_set_mb": round(counters.PeakWorkingSetSize / (1024 * 1024), 3),
                    "private_mb": round(counters.PrivateUsage / (1024 * 1024), 3),
                }
            )
        snapshot["gdi_handles"] = int(user32.GetGuiResources(process, 0))
        snapshot["user_handles"] = int(user32.GetGuiResources(process, 1))
    except Exception as exc:
        snapshot["snapshot_error"] = repr(exc)
    return snapshot


@dataclass
class CycleResult:
    cycle: int
    sample_index: int
    sample_name: str
    expected_floor: str
    request_id: Optional[int]
    status: str
    response_ms: Optional[float]
    pipeline_return_ms: Optional[float]
    post_alignment_busy_ms: Optional[float]
    aligned_phase: Optional[str]
    detected_floor: Optional[str]
    floor_correct: Optional[bool]
    overlay_visible: bool
    error: Optional[str]
    resources: dict[str, Any]


class RouteOverlayStressWindow:
    def __init__(
        self,
        app: Any,
        samples: list[ReplaySample],
        sample_groups: Optional[dict[str, list[ReplaySample]]] = None,
        *,
        initial_cycles: int = DEFAULT_CYCLES,
        initial_interval_ms: int = DEFAULT_BETWEEN_CYCLES_MS,
        initial_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        initial_visible_hold_ms: int = DEFAULT_VISIBLE_HOLD_MS,
        autostart: bool = False,
        exit_on_complete: bool = False,
    ) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.app = app
        self.sample_groups = sample_groups or group_samples(samples)
        self.group_ids = list(self.sample_groups)
        self.selected_group = self.group_ids[0] if self.group_ids else ""
        self.samples = list(self.sample_groups.get(self.selected_group, samples))
        self.index = 0
        self._component_count_cache: dict[Path, Optional[dict[str, int]]] = {}
        self._teammate_marker_cache: dict[Path, Optional[dict[str, Any]]] = {}
        self._filter_cache_path = PROJECT_ROOT / "assets" / "cache" / "route_overlay_roi_filter_cache.json"
        self._filter_cache = self._load_filter_cache()
        self._filter_cache_rebuild_requested = False
        self._visible_indices_cache: Optional[list[int]] = None
        self._localizer_root: Optional[Path] = None
        self._localizer_config: Optional[dict[str, Any]] = None
        self.photo: Optional[ImageTk.PhotoImage] = None
        self.running = False
        self.run_started_at = 0.0
        self.cycle_started_at = 0.0
        self.current_request_id: Optional[int] = None
        self._aligned_at: Optional[float] = None
        self._aligned_event: Optional[dict[str, Any]] = None
        self._pipeline_returned_at: Optional[float] = None
        self.completed_cycles = 0
        self.results: list[CycleResult] = []
        self._after_id: Optional[str] = None
        self._current_cycle_target = 0
        self._current_sample: Optional[ReplaySample] = None
        self._last_debug_dir: Optional[Path] = None
        self._pending_debug_dir: Optional[Path] = None
        self._debug_poll_after_id: Optional[str] = None
        self._debug_watch_started_at = time.time()
        self._manual_drag_test = False
        self._roi_origin = [ALIGNMENT_ROI[0], ALIGNMENT_ROI[1]]
        self._roi_drag_start: Optional[tuple[int, int, int, int]] = None
        self._initial_resources: dict[str, Any] = {}
        self._exit_on_complete = bool(exit_on_complete)
        self.report_path = diagnostic_path(
            f"route_overlay_stress_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        self.app._aligned_overlay_rendered_observer = self._on_aligned_overlay_rendered
        self.app._semantic_cv_constraint_result_observer = self._on_constraint_result_ready
        self.app._global_hotkey_event_gate = self._is_simulator_foreground
        self.app._suppress_semantic_cv_location_sheet = True

        self.window = tk.Toplevel(app)
        self.window.title("虚像对齐压力测试")
        self.window.configure(bg="black")
        self.window.geometry(f"{GAME_CLIENT_SIZE[0]}x{GAME_CLIENT_SIZE[1]}+0+0")
        self.window.resizable(False, False)
        self.window.overrideredirect(False)
        self.canvas = tk.Canvas(
            self.window,
            width=GAME_CLIENT_SIZE[0],
            height=GAME_CLIENT_SIZE[1],
            bg="black",
            highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True)
        self.image_item = self.canvas.create_image(ALIGNMENT_ROI[0], ALIGNMENT_ROI[1], anchor="nw")

        panel = tk.Frame(self.window, bg="#111820", bd=1, relief="solid")
        panel.place(x=22, y=22, width=770, height=610)
        tk.Label(
            panel,
            text="虚像对齐循环压力测试",
            bg="#111820",
            fg="#ffffff",
            font=("Microsoft YaHei UI", 20, "bold"),
        ).place(x=24, y=18)
        tk.Label(
            panel,
            text="完成响应后立即关闭虚像、切换 ROI，再按设定间隔开始下一轮",
            bg="#111820",
            fg="#9fb0bc",
            font=("Microsoft YaHei UI", 11),
        ).place(x=25, y=62)

        self.cycles_var = tk.StringVar(value=str(max(0, initial_cycles)))
        self.interval_var = tk.StringVar(value=str(max(0, initial_interval_ms)))
        self.timeout_var = tk.StringVar(value=str(max(0.5, initial_timeout_seconds)))
        self.visible_hold_var = tk.StringVar(value=str(max(0, initial_visible_hold_ms)))
        fields = (
            ("循环次数（0=持续）", self.cycles_var, 25),
            ("轮间等待（毫秒）", self.interval_var, 205),
            ("虚像保持（毫秒）", self.visible_hold_var, 385),
            ("单轮超时（秒）", self.timeout_var, 565),
        )
        for label, variable, x in fields:
            tk.Label(
                panel,
                text=label,
                bg="#111820",
                fg="#d9e2e8",
                font=("Microsoft YaHei UI", 10),
            ).place(x=x, y=104)
            ttk.Entry(panel, textvariable=variable, width=14).place(x=x, y=132, width=160, height=30)

        tk.Label(panel, text="地图样本组", bg="#111820", fg="#d9e2e8", font=("Microsoft YaHei UI", 10)).place(x=25, y=176)
        self.group_var = tk.StringVar(value=self.selected_group)
        self.group_combo = ttk.Combobox(panel, textvariable=self.group_var, state="readonly", width=28)
        self.group_combo["values"] = [f"{map_id} ({len(self.sample_groups[map_id])} 个)" for map_id in self.group_ids]
        self.group_combo.place(x=25, y=202, width=250, height=30)
        self.group_combo.bind("<<ComboboxSelected>>", self._on_group_selected)
        tk.Label(panel, text="困难路线图版本", bg="#111820", fg="#d9e2e8", font=("Microsoft YaHei UI", 10)).place(x=300, y=176)
        self.difficulty_route_version_var = tk.StringVar(
            value=_label_for_value(
                DIFFICULTY_ROUTE_LABELS,
                str(app.project_config.app.get("route_map_version", "lianghapi")).strip().lower(),
                "lianghapi",
            )
        )
        self.difficulty_route_version_combo = ttk.Combobox(
            panel,
            textvariable=self.difficulty_route_version_var,
            state="readonly",
            width=16,
        )
        self.difficulty_route_version_combo["values"] = list(DIFFICULTY_ROUTE_LABELS.values())
        self.difficulty_route_version_combo.place(x=300, y=202, width=120, height=30)
        self.difficulty_route_version_combo.bind("<<ComboboxSelected>>", self._on_route_version_changed)
        tk.Label(panel, text="噩梦路线图版本", bg="#111820", fg="#d9e2e8", font=("Microsoft YaHei UI", 10)).place(x=435, y=176)
        self.nightmare_route_version_var = tk.StringVar(
            value=_label_for_value(
                NIGHTMARE_ROUTE_LABELS,
                nightmare_route_map_version(app.project_config.app),
                "clean_template",
            )
        )
        self.nightmare_route_version_combo = ttk.Combobox(
            panel,
            textvariable=self.nightmare_route_version_var,
            state="readonly",
            width=16,
        )
        self.nightmare_route_version_combo["values"] = list(NIGHTMARE_ROUTE_LABELS.values())
        self.nightmare_route_version_combo.place(x=435, y=202, width=120, height=30)
        self.nightmare_route_version_combo.bind("<<ComboboxSelected>>", self._on_route_version_changed)
        tk.Label(panel, text="噩梦展十版型", bg="#111820", fg="#d9e2e8", font=("Microsoft YaHei UI", 10)).place(x=570, y=176)
        self.nightmare_zhanshi_variant_var = tk.StringVar(
            value=ZHANSHI_VARIANT_LABELS.get(nightmare_zhanshi_route_variant(app.project_config.app), "速刷版")
        )
        self.nightmare_zhanshi_variant_combo = ttk.Combobox(
            panel,
            textvariable=self.nightmare_zhanshi_variant_var,
            state="readonly",
            width=16,
        )
        self.nightmare_zhanshi_variant_combo["values"] = list(ZHANSHI_VARIANT_LABELS.values())
        self.nightmare_zhanshi_variant_combo.place(x=570, y=202, width=140, height=30)
        self.nightmare_zhanshi_variant_combo.bind("<<ComboboxSelected>>", self._on_route_version_changed)
        tk.Label(panel, text="组内 ROI 样本", bg="#111820", fg="#d9e2e8", font=("Microsoft YaHei UI", 10)).place(x=25, y=244)
        self.sample_choice_var = tk.StringVar(value="")
        self.sample_combo = ttk.Combobox(panel, textvariable=self.sample_choice_var, state="readonly", width=52)
        self.sample_combo.place(x=25, y=270, width=690, height=30)
        self.sample_combo.bind("<<ComboboxSelected>>", self._on_sample_selected)
        self.sparse_roi_filter_var = tk.BooleanVar(value=False)
        self._last_sparse_roi_filter_value = False
        ttk.Checkbutton(
            panel,
            text="只显示预裁切后连通色块 <= 2 的 ROI",
            variable=self.sparse_roi_filter_var,
            command=self._on_roi_filter_changed,
        ).place(x=25, y=304, width=340, height=24)
        self.teammate_marker_filter_var = tk.BooleanVar(value=False)
        self._last_teammate_marker_filter_value = False
        ttk.Checkbutton(
            panel,
            text="只显示含2/3/4号色标ROI",
            variable=self.teammate_marker_filter_var,
            command=self._on_roi_filter_changed,
        ).place(x=380, y=304, width=260, height=24)
        ttk.Button(panel, text="重建筛选缓存", command=self.rebuild_filter_cache).place(x=640, y=302, width=105, height=28)

        self.start_button = ttk.Button(panel, text="开始", command=self.start)
        self.start_button.place(x=25, y=338, width=150, height=38)
        self.stop_button = ttk.Button(panel, text="停止", command=lambda: self.stop("user_stop"))
        self.stop_button.place(x=190, y=338, width=150, height=38)
        ttk.Button(panel, text="关闭", command=self.close).place(x=355, y=338, width=150, height=38)
        ttk.Button(panel, text="打开日志目录", command=self.open_log_directory).place(
            x=520, y=338, width=190, height=38
        )
        self.debug_button = ttk.Button(panel, text="查看本次掩膜/16候选", command=self.open_last_debug_viewer, state="disabled")
        self.debug_button.place(x=25, y=386, width=250, height=38)
        ttk.Button(panel, text="下一张 ROI", command=self.next_sample).place(x=300, y=386, width=180, height=38)
        self.manual_locate_button = ttk.Button(
            panel,
            text="手动定位",
            command=self.locate_selected_roi,
        )
        self.manual_locate_button.place(x=505, y=386, width=205, height=38)

        self.status_var = tk.StringVar(value="准备就绪")
        self.constraint_var = tk.StringVar(value="当前ROI约束：尚未执行定位（模拟界面条件：连通色块 <= 2）")
        self.sample_var = tk.StringVar(value="")
        self.metrics_var = tk.StringVar(value="")
        tk.Label(
            panel,
            textvariable=self.status_var,
            anchor="w",
            bg="#111820",
            fg="#ffd36a",
            font=("Microsoft YaHei UI", 11, "bold"),
        ).place(x=25, y=434, width=690, height=28)
        tk.Label(
            panel,
            textvariable=self.constraint_var,
            anchor="w",
            bg="#111820",
            fg="#ffdf7a",
            font=("Microsoft YaHei UI", 10, "bold"),
        ).place(x=25, y=462, width=710, height=24)
        tk.Label(
            panel,
            textvariable=self.sample_var,
            anchor="nw",
            justify="left",
            bg="#111820",
            fg="#d9e2e8",
            font=("Consolas", 10),
        ).place(x=25, y=492, width=710, height=45)
        tk.Label(
            panel,
            textvariable=self.metrics_var,
            anchor="nw",
            justify="left",
            bg="#111820",
            fg="#9fb0bc",
            font=("Microsoft YaHei UI", 10),
        ).place(x=25, y=546, width=710, height=55)

        self.window.bind("<Escape>", lambda _event: self.close())
        self.window.bind("<Right>", lambda _event: self.next_sample())
        self.window.bind("<Left>", lambda _event: self.previous_sample())
        self.window.bind("<FocusOut>", self._on_focus_out)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self._refresh_sample_combo()
        self.show_sample(0)
        self.window.after(150, self._focus)
        self.window.after(250, self._poll_latest_debug_artifacts)
        self._write_report("ready")
        if autostart:
            self.window.after(250, self.start)

    def _focus(self) -> None:
        self.window.lift()
        self.window.focus_force()

    def _is_simulator_foreground(self) -> bool:
        if not sys.platform.startswith("win"):
            return self.window.focus_displayof() is not None
        try:
            foreground = int(ctypes.windll.user32.GetForegroundWindow() or 0)  # type: ignore[attr-defined]
            return foreground == int(self.window.winfo_id())
        except Exception:
            return False

    def _replay_screen_origin(self) -> tuple[int, int]:
        """Return the actual client-space map origin, including window chrome."""
        self.window.update_idletasks()
        return (
            int(self.canvas.winfo_rootx()) + int(self._roi_origin[0]),
            int(self.canvas.winfo_rooty()) + int(self._roi_origin[1]),
        )

    def _on_focus_out(self, _event: Any) -> None:
        self.window.after(100, self._hide_overlay_if_background)

    def _hide_overlay_if_background(self) -> None:
        if self._is_simulator_foreground():
            return
        self.app._route_overlay_cancel_reason = "stress_window_backgrounded"
        self.app._cancel_route_overlay_generation()

    def _schedule(self, delay_ms: int, callback: Any) -> None:
        if self._after_id is not None:
            try:
                self.window.after_cancel(self._after_id)
            except Exception:
                pass
        self._after_id = self.window.after(max(0, delay_ms), callback)

    def _refresh_constraint_status(self) -> None:
        result = getattr(self.app, "_last_semantic_cv_result_data", None)
        entries = []
        if isinstance(result, dict):
            simulator = result.get("simulator_match_constraints")
            if isinstance(simulator, dict):
                labels = simulator.get("labels")
                label_text = "、".join(str(item) for item in labels) if isinstance(labels, list) else "本楼层约束"
                total = simulator.get("total_components")
                requested = bool(simulator.get("requested", False))
                enabled = bool(simulator.get("enabled", False))
                if not requested:
                    entries.append(f"{label_text}未配置标定区域")
                else:
                    entries.append(f"{label_text}{'已启用' if enabled else '未启用'}，连通色块={total}")
            else:
                for label, key in (("一楼侧门", "first_f1_side_door_match_constraint"), ("一楼正门", "first_f1_front_door_match_constraint"), ("负一楼TP", "first_b1_tp_match_constraint"), ("一二楼", "first_second_floor_match_constraint")):
                    item = result.get(key)
                    if isinstance(item, dict):
                        total = item.get("total_components")
                        enabled = bool(item.get("enabled", False))
                        suffix = f"，连通色块={total}" if total is not None else ""
                        entries.append(f"{label}{'已启用' if enabled else '未启用'}{suffix}")
        if entries:
            self.constraint_var.set("当前ROI约束：" + " | ".join(entries) + "（启用条件：连通色块 <= 2）")
        else:
            self.constraint_var.set("当前ROI约束：未启用（模拟界面条件：连通色块 <= 2）")

    def _on_constraint_result_ready(self, result: dict[str, Any]) -> None:
        self.app._last_semantic_cv_result_data = result
        self._refresh_constraint_status()

    def _load_filter_cache(self) -> dict[str, Any]:
        try:
            data = json.loads(self._filter_cache_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            return {"version": FILTER_CACHE_VERSION, "samples": {}}
        if not isinstance(data, dict):
            return {"version": FILTER_CACHE_VERSION, "samples": {}}
        samples = data.get("samples")
        if not isinstance(samples, dict):
            data["samples"] = {}
        data["version"] = int(data.get("version", FILTER_CACHE_VERSION) or FILTER_CACHE_VERSION)
        return data

    def _save_filter_cache(self) -> None:
        try:
            self._filter_cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = dict(self._filter_cache)
            payload["version"] = FILTER_CACHE_VERSION
            payload["updated_at"] = datetime.now().astimezone().isoformat()
            temp_path = self._filter_cache_path.with_suffix(self._filter_cache_path.suffix + ".tmp")
            temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            temp_path.replace(self._filter_cache_path)
            self._filter_cache = payload
        except OSError as exc:
            diagnostic_event("overlay_stress_filter_cache_save_failed", path=str(self._filter_cache_path), error=repr(exc))

    @staticmethod
    def _sample_cache_key(sample: ReplaySample) -> str:
        try:
            return str(sample.image_path.resolve()).casefold()
        except OSError:
            return str(sample.image_path).casefold()

    def _filter_cache_entry(self, sample: ReplaySample) -> dict[str, Any]:
        samples = self._filter_cache.setdefault("samples", {})
        key = self._sample_cache_key(sample)
        entry = samples.get(key)
        if not isinstance(entry, dict):
            entry = {
                "sample_name": sample.name,
                "map_id": sample.map_id,
                "image_path": str(sample.image_path),
            }
            samples[key] = entry
        return entry

    def _cached_filter_value(self, sample: ReplaySample, field: str) -> Any:
        samples = self._filter_cache.get("samples")
        if not isinstance(samples, dict):
            return None
        entry = samples.get(self._sample_cache_key(sample))
        if not isinstance(entry, dict) or field not in entry:
            return None
        return entry.get(field)

    def _has_cached_filter_value(self, sample: ReplaySample, field: str) -> bool:
        samples = self._filter_cache.get("samples")
        if not isinstance(samples, dict):
            return False
        entry = samples.get(self._sample_cache_key(sample))
        return isinstance(entry, dict) and field in entry

    def _store_filter_value(self, sample: ReplaySample, field: str, value: Any) -> None:
        entry = self._filter_cache_entry(sample)
        entry[field] = value
        entry[f"{field}_updated_at"] = datetime.now().astimezone().isoformat()
        self._save_filter_cache()

    def _localizer_cfg(self) -> dict[str, Any]:
        if self._localizer_config is None:
            localizer_root = self._localizer_root or self.app._semantic_cv_project_root()
            self._localizer_root = localizer_root
            self._localizer_config = self.app._load_semantic_cv_config(localizer_root)
            self._localizer_config["force_fog_background_v7"] = True
        return self._localizer_config

    @staticmethod
    def _crop_mask(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
        x, y, width, height = bbox
        return mask[y : y + height, x : x + width]

    @staticmethod
    def _mask_from_hsv_ranges(hsv: np.ndarray, ranges: object) -> np.ndarray:
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        if not isinstance(ranges, list):
            return mask
        for item in ranges:
            if not isinstance(item, list) or len(item) != 6:
                continue
            lo = np.array(item[:3], dtype=np.uint8)
            hi = np.array(item[3:], dtype=np.uint8)
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))
        return mask

    @staticmethod
    def _cleanup_mask(mask: np.ndarray, kernel_size: int) -> np.ndarray:
        kernel_size = max(1, int(kernel_size))
        if kernel_size <= 1:
            return mask
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        return cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)

    @staticmethod
    def _resolve_ignore_roi(item: object, width: int, height: int) -> Optional[tuple[int, int, int, int]]:
        if not isinstance(item, list) or len(item) != 4:
            return None
        values = [float(value) for value in item]
        if all(0.0 <= value <= 1.0 for value in values):
            x = int(round(values[0] * width))
            y = int(round(values[1] * height))
            w = int(round(values[2] * width))
            h = int(round(values[3] * height))
        else:
            x, y, w, h = [int(round(value)) for value in values]
        if w <= 0 or h <= 0:
            return None
        x1 = max(0, min(width, x))
        y1 = max(0, min(height, y))
        x2 = max(0, min(width, x + w))
        y2 = max(0, min(height, y + h))
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2 - x1, y2 - y1

    def _static_ignore_mask(self, shape: tuple[int, ...], cfg: dict[str, Any]) -> np.ndarray:
        height, width = int(shape[0]), int(shape[1])
        mask = np.zeros((height, width), dtype=np.uint8)
        for item in cfg.get("static_ignore_rois", []) or []:
            roi = self._resolve_ignore_roi(item, width, height)
            if roi is None:
                continue
            x, y, w, h = roi
            mask[y : y + h, x : x + w] = 255
        dilate = int(cfg.get("static_ignore_dilate", 0))
        if dilate > 0 and cv2.countNonZero(mask) > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate, dilate))
            mask = cv2.dilate(mask, kernel, iterations=1)
        return mask

    @staticmethod
    def _content_bbox(mask: np.ndarray, padding: int = 16) -> tuple[int, int, int, int]:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return 0, 0, mask.shape[1], mask.shape[0]
        x1 = max(0, int(xs.min()) - padding)
        y1 = max(0, int(ys.min()) - padding)
        x2 = min(mask.shape[1], int(xs.max()) + padding + 1)
        y2 = min(mask.shape[0], int(ys.max()) + padding + 1)
        return x1, y1, x2 - x1, y2 - y1

    def _component_content_bbox(
        self,
        mask: np.ndarray,
        padding: int = 16,
        *,
        min_area: int = 300,
        keep_area_ratio: float = 0.08,
        max_components: int = 8,
    ) -> tuple[int, int, int, int]:
        binary = (mask > 0).astype(np.uint8)
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, 8)
        components: list[tuple[int, int]] = []
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area >= int(min_area):
                components.append((area, label))
        if not components:
            return self._content_bbox(mask, padding=padding)
        components.sort(reverse=True)
        largest = components[0][0]
        keep = np.zeros(mask.shape, dtype=np.uint8)
        kept = 0
        for area, label in components:
            if kept >= max_components:
                break
            if area < largest * float(keep_area_ratio):
                continue
            keep[labels == label] = 255
            kept += 1
        return self._content_bbox(keep if kept else mask, padding=padding)

    @staticmethod
    def _counts_from_debug_result(sample: ReplaySample) -> Optional[dict[str, int]]:
        result_path = sample.image_path.parent / "result.json"
        if not result_path.is_file():
            return None
        try:
            data = json.loads(result_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            return None
        sources = (
            data.get("semantic_component_review"),
            data.get("simulator_match_constraints"),
            data.get("first_f1_side_door_match_constraint"),
            data.get("first_f1_front_door_match_constraint"),
            data.get("first_b1_tp_match_constraint"),
            data.get("first_second_floor_match_constraint"),
        )
        for source in sources:
            if not isinstance(source, dict) or source.get("total_components") is None:
                continue
            try:
                total = int(source.get("total_components"))
                room = int(source.get("room_components", 0) or 0)
                corridor = int(source.get("corridor_components", max(0, total - room)) or 0)
                minimum = int(source.get("min_component_area", 60) or 60)
            except (TypeError, ValueError):
                continue
            return {
                "room_components": room,
                "corridor_components": corridor,
                "total_components": total,
                "min_component_area": minimum,
            }
        return None

    def _sample_component_counts(
        self,
        sample: ReplaySample,
        *,
        allow_compute: bool = False,
        force: bool = False,
    ) -> Optional[dict[str, int]]:
        cached = self._component_count_cache.get(sample.image_path)
        if not force and (cached is not None or sample.image_path in self._component_count_cache):
            return cached
        if not force and self._has_cached_filter_value(sample, "component_counts"):
            persisted = self._cached_filter_value(sample, "component_counts")
            counts = persisted if isinstance(persisted, dict) else None
            self._component_count_cache[sample.image_path] = counts
            return counts
        saved_counts = None if force else self._counts_from_debug_result(sample)
        if saved_counts is not None:
            self._component_count_cache[sample.image_path] = saved_counts
            self._store_filter_value(sample, "component_counts", saved_counts)
            return saved_counts
        if not allow_compute:
            self._component_count_cache[sample.image_path] = None
            return None
        try:
            cfg = self._localizer_cfg()
            image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"无法读取 ROI 样本：{sample.image_path}")
            prep = cfg.get("preprocess", {})
            colors = cfg.get("colors", {})
            padding = int(prep.get("crop_padding", 16))
            min_area = int(prep.get("min_map_area", 300))

            def structure_masks(source: np.ndarray, ignore_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                hsv = cv2.cvtColor(source, cv2.COLOR_BGR2HSV)
                corridor = self._mask_from_hsv_ranges(hsv, colors.get("corridor_hsv", []))
                room = self._mask_from_hsv_ranges(hsv, colors.get("room_hsv", []))
                annotation_ignore = cv2.bitwise_or(
                    self._mask_from_hsv_ranges(hsv, colors.get("player_hsv", [])),
                    self._mask_from_hsv_ranges(hsv, colors.get("yellow_door_hsv", [])),
                )
                combined_ignore = cv2.bitwise_or(ignore_mask, annotation_ignore)
                keep_mask = cv2.bitwise_not(combined_ignore)
                corridor = cv2.bitwise_and(corridor, keep_mask)
                room = cv2.bitwise_and(room, keep_mask)
                kernel_size = int(prep.get("morph_kernel", 3))
                corridor = self._cleanup_mask(corridor, kernel_size)
                room = self._cleanup_mask(room, kernel_size)
                return corridor, room, cv2.bitwise_or(corridor, room)

            static_ignore_mask = self._static_ignore_mask(image.shape, cfg)
            base_ignore_mask = static_ignore_mask
            corridor_mask, room_mask, map_mask = structure_masks(image, base_ignore_mask)
            pre_crop_bbox = self._component_content_bbox(
                map_mask,
                padding=int(prep.get("roi_pre_crop_padding", 16)),
                min_area=int(prep.get("roi_pre_crop_min_area", min_area)),
                keep_area_ratio=float(prep.get("roi_pre_crop_keep_area_ratio", 0.08)),
            )
            px, py, pw, ph = pre_crop_bbox
            if (px, py, pw, ph) != (0, 0, image.shape[1], image.shape[0]):
                image = image[py : py + ph, px : px + pw].copy()
                static_ignore_mask = static_ignore_mask[py : py + ph, px : px + pw].copy()
                base_ignore_mask = static_ignore_mask
                corridor_mask, room_mask, map_mask = structure_masks(image, base_ignore_mask)

            obs_bbox = self._component_content_bbox(
                map_mask,
                padding=padding,
                min_area=min_area,
            )
            room_mask = self._crop_mask(room_mask, obs_bbox)
            corridor_mask = self._crop_mask(corridor_mask, obs_bbox)
            component_min_area = 60

            def count(mask: np.ndarray) -> int:
                _count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
                    (mask > 0).astype(np.uint8),
                    connectivity=8,
                )
                return int(sum(area >= component_min_area for area in stats[1:, cv2.CC_STAT_AREA]))

            rooms = count(room_mask)
            corridors = count(corridor_mask)
            counts = {
                "room_components": rooms,
                "corridor_components": corridors,
                "total_components": rooms + corridors,
                "min_component_area": component_min_area,
            }
            self._component_count_cache[sample.image_path] = counts
            self._store_filter_value(sample, "component_counts", counts)
            return counts
        except Exception as exc:
            diagnostic_event(
                "overlay_stress_sparse_filter_count_failed",
                sample_name=sample.name,
                image_path=str(sample.image_path),
                error=repr(exc),
            )
            self._component_count_cache[sample.image_path] = None
            self._store_filter_value(sample, "component_counts", None)
            return None

    def _sample_matches_sparse_filter(self, sample: ReplaySample) -> bool:
        if not bool(self.sparse_roi_filter_var.get()):
            return True
        counts = self._sample_component_counts(sample)
        return counts is not None and int(counts.get("total_components", 9999)) <= 2

    def _sample_teammate_marker_info(
        self,
        sample: ReplaySample,
        *,
        allow_compute: bool = False,
        force: bool = False,
    ) -> Optional[dict[str, Any]]:
        cached = self._teammate_marker_cache.get(sample.image_path)
        if not force and (cached is not None or sample.image_path in self._teammate_marker_cache):
            return cached
        if not force and self._has_cached_filter_value(sample, "teammate_marker_info"):
            persisted = self._cached_filter_value(sample, "teammate_marker_info")
            info = persisted if isinstance(persisted, dict) else None
            self._teammate_marker_cache[sample.image_path] = info
            return info
        if not allow_compute:
            self._teammate_marker_cache[sample.image_path] = None
            return None
        try:
            cfg = self._localizer_cfg()
            image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"无法读取 ROI 样本：{sample.image_path}")
            localizer_root = self._localizer_root or self.app._semantic_cv_project_root()
            localizer_parent = localizer_root.parent
            if str(localizer_parent) not in sys.path:
                sys.path.insert(0, str(localizer_parent))
            from game_map_localizer.src.icon_detector import detect_player_icon

            detection = detect_player_icon(image, cfg)
            ids = sorted(
                str(player_id)
                for player_id, marker in detection.markers.items()
                if str(player_id) in {"2", "3", "4"} and marker.center is not None
            )
            info = {"contains_teammate_marker": bool(ids), "player_ids": ids}
            self._teammate_marker_cache[sample.image_path] = info
            self._store_filter_value(sample, "teammate_marker_info", info)
            return info
        except Exception as exc:
            diagnostic_event(
                "overlay_stress_teammate_marker_filter_failed",
                sample_name=sample.name,
                image_path=str(sample.image_path),
                error=repr(exc),
            )
            self._teammate_marker_cache[sample.image_path] = None
            self._store_filter_value(sample, "teammate_marker_info", None)
            return None

    def _sample_matches_teammate_marker_filter(self, sample: ReplaySample) -> bool:
        if not bool(self.teammate_marker_filter_var.get()):
            return True
        info = self._sample_teammate_marker_info(sample)
        return bool(info and info.get("contains_teammate_marker"))

    def _sample_matches_active_filters(self, sample: ReplaySample) -> bool:
        return self._sample_matches_sparse_filter(sample) and self._sample_matches_teammate_marker_filter(sample)

    def _roi_filters_enabled(self) -> bool:
        return bool(self.sparse_roi_filter_var.get()) or bool(self.teammate_marker_filter_var.get())

    def _active_filter_status_text(self) -> str:
        labels = []
        if bool(self.sparse_roi_filter_var.get()):
            labels.append("连通色块<=2")
        if bool(self.teammate_marker_filter_var.get()):
            labels.append("含2/3/4号色标")
        return " + ".join(labels) if labels else "全部 ROI"

    def _empty_filter_status_text(self) -> str:
        return f"当前筛选条件无缓存命中或无可显示 ROI：{self._active_filter_status_text()}。需要重算时请点击“重建筛选缓存”。"

    def _visible_sample_indices(self) -> list[int]:
        if not self._roi_filters_enabled():
            return list(range(len(self.samples)))
        if self._visible_indices_cache is None:
            self.status_var.set(f"正在筛选 ROI：{self._active_filter_status_text()}...")
            self.window.update_idletasks()
            self._visible_indices_cache = [
                index for index, sample in enumerate(self.samples) if self._sample_matches_active_filters(sample)
            ]
        return list(self._visible_indices_cache)

    def _filtered_position(self, index: int) -> tuple[int, int]:
        visible = self._visible_sample_indices()
        if not visible:
            return 0, 0
        try:
            return visible.index(index) + 1, len(visible)
        except ValueError:
            return min(index + 1, len(self.samples)), len(visible)

    def _coerce_visible_index(self, index: int, direction: int = 1) -> Optional[int]:
        if not self.samples:
            return None
        index %= len(self.samples)
        visible = self._visible_sample_indices()
        if not visible:
            return None
        if not self._roi_filters_enabled() or index in visible:
            return index
        step = 1 if direction >= 0 else -1
        visible_set = set(visible)
        for offset in range(1, len(self.samples) + 1):
            candidate = (index + offset * step) % len(self.samples)
            if candidate in visible_set:
                return candidate
        return visible[0]

    def _step_sample_index(self, step: int) -> Optional[int]:
        visible = self._visible_sample_indices()
        if not visible:
            return None
        if not self._roi_filters_enabled():
            return (self.index + step) % len(self.samples)
        try:
            position = visible.index(self.index)
        except ValueError:
            return visible[0 if step >= 0 else -1]
        return visible[(position + step) % len(visible)]

    def _cycle_sample_index(self, cycle_offset: int) -> Optional[int]:
        visible = self._visible_sample_indices()
        if not visible:
            return None
        return visible[cycle_offset % len(visible)]

    def _on_roi_filter_changed(self) -> None:
        if self.running:
            self.sparse_roi_filter_var.set(self._last_sparse_roi_filter_value)
            self.teammate_marker_filter_var.set(self._last_teammate_marker_filter_value)
            self.status_var.set("请先停止压力测试，再切换 ROI 筛选。")
            return
        self._last_sparse_roi_filter_value = bool(self.sparse_roi_filter_var.get())
        self._last_teammate_marker_filter_value = bool(self.teammate_marker_filter_var.get())
        self._visible_indices_cache = None
        self._refresh_sample_combo()
        target = self._coerce_visible_index(self.index, direction=1)
        if target is None:
            self.status_var.set(self._empty_filter_status_text())
            return
        self.show_sample(target)
        if self._roi_filters_enabled():
            self.status_var.set(
                f"筛选已启用：{self._active_filter_status_text()}，当前组命中 {len(self._visible_sample_indices())} 张 ROI。"
            )
        else:
            self.status_var.set("筛选已关闭：显示当前样本组全部 ROI。")

    def rebuild_filter_cache(self) -> None:
        if self.running:
            self.status_var.set("请先停止压力测试，再重建筛选缓存。")
            return
        total = len(self.samples)
        if total <= 0:
            self.status_var.set("当前样本组没有 ROI，无法重建筛选缓存。")
            return
        self.status_var.set(f"正在重建当前组筛选缓存：0/{total}")
        self.window.update_idletasks()
        component_ok = 0
        teammate_ok = 0
        for index, sample in enumerate(self.samples, start=1):
            self._component_count_cache.pop(sample.image_path, None)
            self._teammate_marker_cache.pop(sample.image_path, None)
            counts = self._sample_component_counts(sample, allow_compute=True, force=True)
            info = self._sample_teammate_marker_info(sample, allow_compute=True, force=True)
            if counts is not None:
                component_ok += 1
            if info is not None:
                teammate_ok += 1
            if index == total or index % 5 == 0:
                self.status_var.set(f"正在重建当前组筛选缓存：{index}/{total}")
                self.window.update_idletasks()
        self._visible_indices_cache = None
        self._refresh_sample_combo()
        target = self._coerce_visible_index(self.index, direction=1)
        if target is not None:
            self.show_sample(target)
        self.status_var.set(
            f"筛选缓存已重建：连通数 {component_ok}/{total}，2/3/4色标 {teammate_ok}/{total}。"
        )

    def _refresh_sample_combo(self) -> None:
        visible = self._visible_sample_indices()
        names = []
        for sample_index in visible:
            sample = self.samples[sample_index]
            name = re.sub(r"_(?:b1|1st|2nd)$", "", sample.name, flags=re.IGNORECASE)
            if bool(self.sparse_roi_filter_var.get()):
                counts = self._sample_component_counts(sample)
                total = counts.get("total_components") if counts else "?"
                name = f"{name}  [连通={total}]"
            if bool(self.teammate_marker_filter_var.get()):
                info = self._sample_teammate_marker_info(sample)
                ids = ",".join(info.get("player_ids", [])) if info else "?"
                name = f"{name}  [色标={ids}]"
            names.append(name)
        self.sample_combo["values"] = names
        if names:
            try:
                self.sample_combo.current(visible.index(self.index))
            except ValueError:
                self.sample_combo.current(0)
        else:
            self.sample_choice_var.set("")

    def _on_group_selected(self, _event: Any) -> None:
        selected_index = self.group_combo.current()
        if selected_index < 0 or selected_index >= len(self.group_ids):
            return
        if self.running:
            self.status_var.set("请先停止压力测试，再切换地图样本组。")
            self.group_combo.set(f"{self.selected_group} ({len(self.samples)} 个)")
            return
        self.selected_group = self.group_ids[selected_index]
        self.samples = list(self.sample_groups[self.selected_group])
        self.index = 0
        self._visible_indices_cache = None
        self._last_debug_dir = None
        self.debug_button.state(["disabled"])
        self._refresh_route_version_ui_state()
        self._refresh_sample_combo()
        target = self._coerce_visible_index(0, direction=1)
        if target is None:
            self.status_var.set(self._empty_filter_status_text())
            return
        self.show_sample(target)

    def _on_sample_selected(self, _event: Any) -> None:
        selected_index = self.sample_combo.current()
        visible = self._visible_sample_indices()
        if selected_index < 0 or selected_index >= len(visible):
            return
        if self.running:
            self.status_var.set("请先停止压力测试，再切换 ROI 样本。")
            try:
                self.sample_combo.current(visible.index(self.index))
            except ValueError:
                self.sample_combo.current(0)
            return
        self.show_sample(visible[selected_index])

    def _on_route_version_changed(self, _event: Any = None) -> None:
        self._apply_route_version_selection()
        if self._current_sample is not None:
            self.show_sample(self.index)

    def _apply_route_version_selection(self) -> None:
        app = self.app.project_config.app
        profile_key = "nightmare" if self.selected_group.startswith("nightmare_") else "difficulty"
        if profile_key == "nightmare":
            nightmare_label = self.nightmare_route_version_var.get().strip()
            nightmare_version = _value_for_label(NIGHTMARE_ROUTE_LABELS, nightmare_label, "clean_template")
            app["nightmare_route_map_version"] = nightmare_version
            if nightmare_version == "zhanshi":
                app["nightmare_zhanshi_route_variant"] = _value_for_label(
                    ZHANSHI_VARIANT_LABELS,
                    self.nightmare_zhanshi_variant_var.get().strip(),
                    "fast",
                )
        else:
            difficulty_label = self.difficulty_route_version_var.get().strip()
            app["route_map_version"] = _value_for_label(DIFFICULTY_ROUTE_LABELS, difficulty_label, "lianghapi")
            if app["route_map_version"] == "zhanshi":
                app.setdefault("difficulty_zhanshi_route_variant", difficulty_zhanshi_route_variant(app))
        self._refresh_route_version_ui_state()
        try:
            save_app_config(self.app.project_config.app_config_path, app)
        except OSError as exc:
            self.status_var.set(f"路线图版本保存失败：{exc}")

    def _refresh_route_version_ui_state(self) -> None:
        profile_key = "nightmare" if self.selected_group.startswith("nightmare_") else "difficulty"
        if profile_key == "nightmare":
            self.nightmare_route_version_combo.state(["!disabled"])
            if self.nightmare_route_version_var.get().strip() == "展十":
                self.nightmare_zhanshi_variant_combo.state(["!disabled"])
            else:
                self.nightmare_zhanshi_variant_combo.state(["disabled"])
        else:
            self.difficulty_route_version_combo.state(["!disabled"])

    def _configure_app_for_sample(self, sample: ReplaySample) -> None:
        base = sample.map_id
        profile_key = "nightmare" if base.startswith("nightmare_") else "difficulty"
        if getattr(getattr(self.app, "recognition_profile", None), "key", None) != profile_key:
            self.app.project_config.app["recognition_profile"] = profile_key
            self.app.recognition_profile = get_recognition_profile(profile_key)
        variants = getattr(self.app, "_side_door_layout_variants", {}).get(base, (base,))
        self.app._active_route_layouts = tuple(variants)
        self.app._active_route_layout_index = self.app._active_route_layouts.index(base) if base in self.app._active_route_layouts else 0
        self.app._side_door_structure_confirmed = True
        self.app._active_floor_suffix = self.app.recognition_profile.entry_floor
        self._refresh_route_version_ui_state()
        self.app._replay_alignment_roi_provider = lambda path=sample.image_path: cv2.imread(
            str(path), cv2.IMREAD_COLOR
        )
        self.app._replay_alignment_screen_origin_provider = self._replay_screen_origin
        floor_map_id = self.app._floor_map_id(base, sample.floor)
        self.app._pending_alignment_map_id = floor_map_id
        self.app._confirmed_alignment_map_id = floor_map_id
        self.app.cheatsheet.hide()

    def open_last_debug_viewer(self) -> None:
        debug_dir = self._resolve_complete_debug_dir(self._last_debug_dir or self._pending_debug_dir)
        if debug_dir is None:
            self.status_var.set("本次 G 定位的完整模型掩膜结果还在生成，暂时先看 input_roi/floor_tabs。")
            return
        self._last_debug_dir = debug_dir
        self._pending_debug_dir = None
        DebugImageViewer(
            self.window,
            debug_dir,
            self._current_sample.name if self._current_sample else self.selected_group,
        )

    def _arm_debug_directory(self, value: object) -> None:
        if not isinstance(value, str) or not value:
            return
        self._pending_debug_dir = Path(value)
        self._last_debug_dir = self._resolve_complete_debug_dir(self._pending_debug_dir)
        self._poll_debug_directory()

    def _resolve_complete_debug_dir(self, candidate: Path | None) -> Optional[Path]:
        if candidate is None:
            return None
        candidate = Path(candidate)

        def is_complete(directory: Path) -> bool:
            if not directory.is_dir():
                return False
            if not (directory / "result.json").is_file():
                return False
            return all(
                (directory / model_dir / "four_state_on_original_roi.png").is_file()
                and (directory / model_dir / "bg_mask.png").is_file()
                for model_dir in ("segformer_62", "segformer_148")
            )

        if is_complete(candidate):
            return candidate
        outputs = candidate / "outputs"
        if outputs.is_dir():
            ready = [path.parent for path in outputs.rglob("result.json") if is_complete(path.parent)]
            if ready:
                return max(ready, key=lambda path: path.stat().st_mtime)
        return None

    def _poll_latest_debug_artifacts(self) -> None:
        """Enable inspection after files land, even if overlay rendering failed."""
        try:
            root = Path(self.app.project_config.root_dir) / "assets" / "debug" / "semantic_cv_location"
            candidates = []
            for directory in root.iterdir() if root.is_dir() else ():
                if not directory.is_dir() or directory.stat().st_mtime < self._debug_watch_started_at:
                    continue
                if self._current_sample is not None and self._current_sample.map_id not in directory.name:
                    continue
                resolved = self._resolve_complete_debug_dir(directory)
                if resolved is not None:
                    candidates.append(resolved)
            if candidates:
                self._last_debug_dir = max(candidates, key=lambda item: item.stat().st_mtime)
                self._pending_debug_dir = None
                self.debug_button.state(["!disabled"])
        except (OSError, AttributeError):
            pass
        self.window.after(250, self._poll_latest_debug_artifacts)

    def _poll_debug_directory(self) -> None:
        self._debug_poll_after_id = None
        path = self._resolve_complete_debug_dir(self._pending_debug_dir or self._last_debug_dir)
        if path is None:
            if self._pending_debug_dir is not None:
                self._debug_poll_after_id = self.window.after(120, self._poll_debug_directory)
            return
        self._last_debug_dir = path
        self._pending_debug_dir = None
        if path.is_dir():
            self.debug_button.state(["!disabled"])
            self._debug_poll_after_id = None
            return
        self._debug_poll_after_id = self.window.after(100, self._poll_debug_directory)

    def next_sample(self) -> None:
        if self.running:
            self.status_var.set("请先停止压力测试，再切换 ROI 样本。")
            return
        target = self._step_sample_index(1)
        if target is None:
            self.status_var.set(self._empty_filter_status_text())
            return
        self.show_sample(target)

    def previous_sample(self) -> None:
        if self.running:
            self.status_var.set("请先停止压力测试，再切换 ROI 样本。")
            return
        target = self._step_sample_index(-1)
        if target is None:
            self.status_var.set(self._empty_filter_status_text())
            return
        self.show_sample(target)

    def locate_selected_roi(self) -> None:
        """Run the exact same localization action as the configured G hotkey."""
        if self.running:
            self.status_var.set("请先停止循环压力测试，再手动定位当前 ROI。")
            return
        self._manual_drag_test = False
        self._current_sample = self.samples[self.index]
        self.current_request_id = None
        self._aligned_at = None
        self._aligned_event = None
        self._pipeline_returned_at = None
        self._last_debug_dir = None
        self.debug_button.state(["disabled"])
        self._debug_watch_started_at = time.time()
        self.status_var.set("正在定位当前 ROI 并生成路线图虚像。")
        diagnostic_event(
            "overlay_manual_location_requested",
            sample_index=self.index,
            sample_name=self._current_sample.name,
            expected_floor=self._current_sample.floor,
        )
        self.app._trigger_hotkey_action("locate_current_floor")

    def show_sample(self, index: int) -> ReplaySample:
        if not self.running:
            self.app._route_overlay_cancel_reason = "stress_sample_changed"
            self.app._cancel_route_overlay_generation()
        coerced_index = self._coerce_visible_index(index, direction=1)
        if coerced_index is None:
            raise RuntimeError("No ROI sample is visible under the current filter")
        index = coerced_index
        self.index = index % len(self.samples)
        sample = self.samples[self.index]
        if not self.running:
            self._current_sample = sample
            self.current_request_id = None
            self._aligned_at = None
            self._aligned_event = None
            self._last_debug_dir = None
            self.debug_button.state(["disabled"])
            self._debug_watch_started_at = time.time()
        self._configure_app_for_sample(sample)
        with Image.open(sample.image_path) as source:
            image = source.convert("RGB")
        expected_size = ALIGNMENT_ROI[2:]
        if image.size != expected_size:
            raise RuntimeError(
                f"Unexpected ROI size for {sample.image_path}: {image.size}, expected {expected_size}"
            )
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.itemconfigure(self.image_item, image=self.photo)
        self.canvas.coords(self.image_item, *self._roi_origin)
        position, total = self._filtered_position(self.index)
        scope = "筛选ROI" if self._roi_filters_enabled() else "ROI"
        self.sample_var.set(
            f"{sample.map_id}  {scope} {position}/{total}\n{re.sub(r'_(?:b1|1st|2nd)$', '', sample.name, flags=re.IGNORECASE)}"
        )
        if hasattr(self, "sample_combo"):
            visible = self._visible_sample_indices()
            try:
                combo_index = visible.index(self.index)
            except ValueError:
                combo_index = -1
            if combo_index >= 0 and self.sample_combo.current() != combo_index:
                self.sample_combo.current(combo_index)
        self.window.update_idletasks()
        return sample

    def reset_roi_position(self) -> None:
        self._roi_origin[:] = [ALIGNMENT_ROI[0], ALIGNMENT_ROI[1]]
        self.canvas.coords(self.image_item, *self._roi_origin)
        if self._manual_drag_test:
            self.status_var.set("ROI 已复位；请重新点击“定位并拖拽 ROI”建立新的虚像基准。")

    def _start_roi_drag(self, event: Any) -> None:
        if not self._manual_drag_test or not bool(getattr(self.app.route_overlay, "_visible", False)):
            return
        self._roi_drag_start = (int(event.x_root), int(event.y_root), self._roi_origin[0], self._roi_origin[1])
        self.status_var.set("正在拖拽 ROI；观察虚像是否同步跟随。")

    def _drag_roi(self, event: Any) -> None:
        if self._roi_drag_start is None:
            return
        start_x, start_y, origin_x, origin_y = self._roi_drag_start
        self._roi_origin[0] = origin_x + int(event.x_root) - start_x
        self._roi_origin[1] = origin_y + int(event.y_root) - start_y
        self.canvas.coords(self.image_item, *self._roi_origin)
        self.metrics_var.set(
            f"手动拖拽偏移：dx={self._roi_origin[0] - ALIGNMENT_ROI[0]} px，"
            f"dy={self._roi_origin[1] - ALIGNMENT_ROI[1]} px"
        )

    def _finish_roi_drag(self, _event: Any) -> None:
        self._roi_drag_start = None

    def start_manual_drag_test(self) -> None:
        if self.running:
            self.status_var.set("请先停止循环压力测试。")
            return
        self._manual_drag_test = True
        self.reset_roi_position()
        sample = self.show_sample(self.index)
        self._current_sample = sample
        self._aligned_at = None
        self._aligned_event = None
        self._pipeline_returned_at = None
        self.app._route_overlay_cancel_reason = "stress_manual_drag_prepare"
        self.app._cancel_route_overlay_generation()
        self.app._first_location_map_zoom_pending = False
        self.app._first_floor_side_door_constraint_active = False
        self.app._second_floor_transition_constraint_active = False
        self.cycle_started_at = time.perf_counter()
        self.status_var.set("正在建立虚像基准，请等待虚像出现。")
        diagnostic_event(
            "overlay_drag_simulation_started",
            sample_index=self.index,
            sample_name=sample.name,
            expected_floor=sample.floor,
        )
        try:
            self.app._request_map_location_after_toggle(None)
            self.current_request_id = self.app._route_overlay_request_id
        except BaseException as exc:
            self.status_var.set(f"拖拽模拟定位失败：{exc}")
            self._manual_drag_test = False

    def _settings(self) -> tuple[int, int, float, int]:
        cycles = max(0, int(self.cycles_var.get().strip()))
        interval_ms = max(0, int(self.interval_var.get().strip()))
        timeout_seconds = max(0.5, float(self.timeout_var.get().strip()))
        visible_hold_ms = max(0, int(self.visible_hold_var.get().strip()))
        return cycles, interval_ms, timeout_seconds, visible_hold_ms

    def start(self) -> None:
        if self.running:
            return
        try:
            self._settings()
        except ValueError:
            self.status_var.set("参数无效：请输入有效数字")
            return
        visible = self._visible_sample_indices()
        if not visible:
            self.status_var.set(self._empty_filter_status_text())
            return
        self.running = True
        self.results.clear()
        self.completed_cycles = 0
        self.run_started_at = time.perf_counter()
        self._initial_resources = process_resource_snapshot()
        self.start_button.state(["disabled"])
        self.status_var.set("压力测试启动中")
        diagnostic_event(
            "overlay_stress_test_started",
            sample_count=len(visible),
            cycles=self._settings()[0],
            between_cycles_ms=self._settings()[1],
            timeout_seconds=self._settings()[2],
            visible_hold_ms=self._settings()[3],
            report_path=str(self.report_path),
            resources=self._initial_resources,
        )
        self._write_report("running")
        self._schedule(0, self._begin_cycle)

    def _begin_cycle(self) -> None:
        self._after_id = None
        if not self.running:
            return
        cycle_limit, _interval_ms, _timeout, _visible_hold_ms = self._settings()
        if cycle_limit and self.completed_cycles >= cycle_limit:
            self.stop("completed")
            return

        cycle_number = self.completed_cycles + 1
        sample_index = self._cycle_sample_index(self.completed_cycles)
        if sample_index is None:
            self.status_var.set("当前筛选条件下没有可用 ROI。")
            self.stop("no_visible_sample")
            return
        sample = self.show_sample(sample_index)
        self._last_debug_dir = None
        self.debug_button.state(["disabled"])
        self._debug_watch_started_at = time.time()
        self._current_cycle_target = cycle_number
        self._current_sample = sample
        self._aligned_at = None
        self._aligned_event = None
        self._pipeline_returned_at = None
        self.app._route_overlay_cancel_reason = "stress_cycle_prepare"
        self.app._cancel_route_overlay_generation()
        self.app._first_location_map_zoom_pending = False
        self.app._first_floor_side_door_constraint_active = False
        self.app._second_floor_transition_constraint_active = False
        self.cycle_started_at = time.perf_counter()
        self.status_var.set(f"第 {cycle_number} 轮：正在定位")
        self.constraint_var.set("当前ROI约束：正在判定（模拟界面条件：连通色块 <= 2）")
        diagnostic_event(
            "overlay_stress_cycle_started",
            cycle=cycle_number,
            sample_index=self.index,
            sample_name=sample.name,
            expected_floor=sample.floor,
            resources=process_resource_snapshot(),
        )
        self._write_report("running", active_cycle=cycle_number, active_sample=sample.name)
        try:
            self.app._request_map_location_after_toggle(None)
            self.current_request_id = self.app._route_overlay_request_id
        except BaseException as exc:
            self._finish_cycle("exception", error=repr(exc))
            return
        self._schedule(POLL_INTERVAL_MS, self._poll_cycle)

    def _on_aligned_overlay_rendered(self, event: dict[str, Any]) -> None:
        if self._current_sample is None:
            return
        request_id = event.get("visible_request_id")
        self._arm_debug_directory(event.get("debug_dir"))
        # G can be pressed manually without starting the stress loop.
        self._refresh_constraint_status()
        self.window.after(50, self._refresh_constraint_status)
        self.window.after(250, self._refresh_constraint_status)
        if not self.running and not self._manual_drag_test and self.current_request_id is None:
            self.current_request_id = request_id if isinstance(request_id, int) else None
        if (
            not bool(event.get("shown", False))
            or self.current_request_id is None
            or request_id != self.current_request_id
            or self._aligned_at is not None
        ):
            return
        self._aligned_at = time.perf_counter()
        self._aligned_event = dict(event)
        debug_dir = event.get("debug_dir")
        if isinstance(debug_dir, str) and debug_dir:
            self._last_debug_dir = Path(debug_dir)
            self.debug_button.state(["!disabled"])
        response_ms = round((self._aligned_at - self.cycle_started_at) * 1000.0, 3)
        if self._manual_drag_test:
            self.status_var.set("虚像已就绪。按住 ROI 图像左键拖拽，观察路线虚像同步移动。")
            self.metrics_var.set(f"初始虚像响应：{response_ms:.1f} ms；ROI 偏移：0 px, 0 px")
            diagnostic_event(
                "overlay_drag_simulation_ready",
                request_id=self.current_request_id,
                sample_name=self._current_sample.name,
                response_ms=response_ms,
            )
            return
        diagnostic_event(
            "overlay_stress_alignment_reached",
            cycle=self._current_cycle_target,
            request_id=self.current_request_id,
            sample_name=self._current_sample.name,
            response_ms=response_ms,
            aligned_event=event,
        )
        _cycles, _interval, _timeout, visible_hold_ms = self._settings()
        if visible_hold_ms <= 0:
            self.app._route_overlay_cancel_reason = "stress_aligned_overlay_rendered"
            self.app._cancel_route_overlay_generation()

    def _poll_cycle(self) -> None:
        self._after_id = None
        if not self.running or self._current_sample is None:
            return
        elapsed = time.perf_counter() - self.cycle_started_at
        _cycles, _interval, timeout_seconds, visible_hold_ms = self._settings()
        self._refresh_constraint_status()
        request_id = self.current_request_id
        active_id = self.app._active_route_overlay_request_id
        if active_id is None:
            if request_id is not None and self._aligned_at is not None:
                if self._pipeline_returned_at is None:
                    self._pipeline_returned_at = time.perf_counter()
                visible_until = self._aligned_at + (visible_hold_ms / 1000.0)
                remaining_ms = round((visible_until - time.perf_counter()) * 1000.0)
                if remaining_ms > 0:
                    self._schedule(remaining_ms, self._poll_cycle)
                    return
                self._finish_cycle("success")
            else:
                visible_id = self.app._route_overlay_visible_request_id
                status_text = str(self.app.status_var.get())
                self._finish_cycle(
                    "no_overlay",
                    error=(
                        f"request={request_id}, active={active_id}, visible={visible_id}, "
                        f"app_status={status_text}"
                    ),
                )
            return
        if elapsed >= timeout_seconds:
            self._finish_cycle(
                "timeout",
                error=f"request {request_id} did not complete within {timeout_seconds:.3f}s",
            )
            return
        self._schedule(POLL_INTERVAL_MS, self._poll_cycle)

    def _finish_cycle(self, status: str, *, error: Optional[str] = None) -> None:
        sample = self._current_sample
        if sample is None:
            return
        finished_at = time.perf_counter()
        pipeline_returned_at = self._pipeline_returned_at or finished_at
        pipeline_return_ms = round((pipeline_returned_at - self.cycle_started_at) * 1000.0, 3)
        response_ms = (
            round((self._aligned_at - self.cycle_started_at) * 1000.0, 3)
            if self._aligned_at is not None
            else None
        )
        post_alignment_busy_ms = (
            round(pipeline_return_ms - response_ms, 3)
            if response_ms is not None
            else None
        )
        detected_floor = getattr(self.app, "_active_floor_suffix", None)
        aligned_event = self._aligned_event or {}
        visible = bool(aligned_event.get("shown", False))
        result = CycleResult(
            cycle=self._current_cycle_target,
            sample_index=self.index,
            sample_name=sample.name,
            expected_floor=sample.floor,
            request_id=self.current_request_id,
            status=status,
            response_ms=response_ms,
            pipeline_return_ms=pipeline_return_ms,
            post_alignment_busy_ms=post_alignment_busy_ms,
            aligned_phase=str(aligned_event.get("phase")) if aligned_event else None,
            detected_floor=detected_floor,
            floor_correct=detected_floor == sample.floor if detected_floor in {"1st", "2nd"} else None,
            overlay_visible=bool(visible),
            error=error,
            resources=process_resource_snapshot(),
        )
        self.results.append(result)
        self.completed_cycles += 1
        diagnostic_event("overlay_stress_cycle_completed", **asdict(result))

        self.app._route_overlay_cancel_reason = "stress_cycle_complete"
        self.app._cancel_route_overlay_generation()
        self.current_request_id = None
        self._current_sample = None
        self._update_metrics()
        if self._last_debug_dir is not None and self._last_debug_dir.is_dir():
            self.debug_button.state(["!disabled"])
        self._write_report("running")
        _cycles, interval_ms, _timeout, _visible_hold_ms = self._settings()
        self._schedule(interval_ms, self._begin_cycle)

    def _update_metrics(self) -> None:
        successes = [item for item in self.results if item.status == "success"]
        durations = [item.response_ms for item in successes if item.response_ms is not None]
        floor_correct = sum(item.floor_correct is True for item in self.results)
        latest = self.results[-1] if self.results else None
        latest_text = (
            f"最新：{latest.status} / {latest.response_ms:.1f} ms / floor={latest.detected_floor}"
            if latest and latest.response_ms is not None
            else ""
        )
        average = statistics.fmean(durations) if durations else 0.0
        self.metrics_var.set(
            f"完成 {len(self.results)}，成功 {len(successes)}，楼层正确 {floor_correct}/{len(self.results)}，"
            f"平均响应 {average:.1f} ms\n{latest_text}"
        )
        self.status_var.set(f"第 {len(self.results)} 轮已完成，虚像已关闭")

    def _report_payload(self, status: str, **extra: Any) -> dict[str, Any]:
        successes = [item for item in self.results if item.status == "success"]
        durations = [item.response_ms for item in successes if item.response_ms is not None]
        final_resources = process_resource_snapshot()
        return {
            "status": status,
            "updated_at": datetime.now().astimezone().isoformat(),
            "report_path": str(self.report_path),
            "sample_count": len(self._visible_sample_indices()),
            "sparse_roi_filter_enabled": bool(self.sparse_roi_filter_var.get()),
            "teammate_marker_filter_enabled": bool(self.teammate_marker_filter_var.get()),
            "settings": {
                "cycles": self._settings()[0],
                "between_cycles_ms": self._settings()[1],
                "timeout_seconds": self._settings()[2],
                "visible_hold_ms": self._settings()[3],
            },
            "summary": {
                "completed": len(self.results),
                "successes": len(successes),
                "failures": len(self.results) - len(successes),
                "floor_correct": sum(item.floor_correct is True for item in self.results),
                "average_response_ms": round(statistics.fmean(durations), 3) if durations else None,
                "minimum_response_ms": min(durations) if durations else None,
                "maximum_response_ms": max(durations) if durations else None,
                "elapsed_seconds": round(time.perf_counter() - self.run_started_at, 3)
                if self.run_started_at
                else 0.0,
            },
            "initial_resources": self._initial_resources,
            "current_resources": final_resources,
            "resource_delta": {
                key: round(float(final_resources[key]) - float(self._initial_resources[key]), 3)
                for key in ("working_set_mb", "private_mb", "gdi_handles", "user_handles", "thread_count")
                if key in final_resources and key in self._initial_resources
            },
            "cycles": [asdict(item) for item in self.results],
            **extra,
        }

    def _write_report(self, status: str, **extra: Any) -> None:
        try:
            payload = self._report_payload(status, **extra)
            temporary = self.report_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(self.report_path)
        except Exception:
            pass

    def stop(self, reason: str) -> None:
        if self._after_id is not None:
            try:
                self.window.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        was_running = self.running
        self.running = False
        self._manual_drag_test = False
        self._roi_drag_start = None
        self.app._route_overlay_cancel_reason = f"stress_test_{reason}"
        self.app._cancel_route_overlay_generation()
        self.start_button.state(["!disabled"])
        self.status_var.set(f"压力测试已停止：{reason}")
        self._write_report(reason)
        if was_running:
            summary_payload = self._report_payload(reason)
            diagnostic_event(
                "overlay_stress_test_stopped",
                reason=reason,
                report_path=str(self.report_path),
                summary=summary_payload.get("summary"),
                resource_delta=summary_payload.get("resource_delta"),
            )
        if reason == "completed" and self._exit_on_complete:
            self.window.after(100, self._shutdown)

    def open_log_directory(self) -> None:
        if sys.platform.startswith("win"):
            import os

            os.startfile(str(self.report_path.parent))  # type: ignore[attr-defined]

    def close(self) -> None:
        self.stop("window_closed")
        self._shutdown()

    def _shutdown(self) -> None:
        if getattr(self.app, "_aligned_overlay_rendered_observer", None) == self._on_aligned_overlay_rendered:
            self.app._aligned_overlay_rendered_observer = None
        if getattr(self.app, "_semantic_cv_constraint_result_observer", None) == self._on_constraint_result_ready:
            self.app._semantic_cv_constraint_result_observer = None
        self.app._global_hotkey_event_gate = None
        self.app._replay_alignment_roi_provider = None
        self.app._replay_alignment_screen_origin_provider = None
        self.app._suppress_semantic_cv_location_sheet = False
        try:
            self.window.destroy()
        finally:
            self.app.destroy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Route overlay response stress test")
    parser.add_argument("--cycles", type=int, default=DEFAULT_CYCLES)
    parser.add_argument("--interval-ms", type=int, default=DEFAULT_BETWEEN_CYCLES_MS)
    parser.add_argument("--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--visible-hold-ms", type=int, default=DEFAULT_VISIBLE_HOLD_MS)
    parser.add_argument("--autostart", action="store_true")
    parser.add_argument("--exit-on-complete", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    enable_physical_pixel_coordinates()
    samples = discover_samples()
    sample_groups = group_samples(samples)
    app = create_replay_app()
    # The stress tool deliberately keeps complete per-request artifacts so a
    # user can inspect every mask and the first-stage candidate shortlist.
    app.project_config.app["semantic_cv_save_full_debug_images"] = True
    app.project_config.app["semantic_cv_save_debug_images"] = True
    # Make the replay/debug tool explicit about the production background
    # splitter so a stale worker/config cannot silently run legacy/V6 logic.
    app.project_config.app["semantic_cv_force_fog_background_v7"] = True
    app.project_config.app["semantic_cv_debug_candidate_count"] = 0
    app.project_config.app["semantic_cv_adaptive_scale_coarse_fast_mode_enabled"] = False
    app.project_config.app["semantic_cv_adaptive_scale_staged_fine_enabled"] = False
    app._first_location_map_zoom_pending = False
    app._semantic_cv_initial_location_floors.update({"1st", "2nd"})
    app._semantic_cv_scale_retry_floors.clear()
    stress_window = RouteOverlayStressWindow(
        app,
        samples,
        sample_groups=sample_groups,
        initial_cycles=args.cycles,
        initial_interval_ms=args.interval_ms,
        initial_timeout_seconds=args.timeout_seconds,
        initial_visible_hold_ms=args.visible_hold_ms,
        autostart=args.autostart,
        exit_on_complete=args.exit_on_complete,
    )
    diagnostic_event("overlay_stress_interface_ready", samples=[sample.name for sample in samples])
    print(f"stress_report={stress_window.report_path}", flush=True)
    try:
        app.mainloop()
    finally:
        mark_clean_exit("route_overlay_stress_test_closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
