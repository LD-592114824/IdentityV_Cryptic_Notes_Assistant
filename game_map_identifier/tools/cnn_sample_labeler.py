from __future__ import annotations

import argparse
import json
import ctypes
import shutil
import sys
import tkinter as tk
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.capture import CaptureError, CaptureInfo
from src.cnn_sample_capture import (
    FIXED_CNN_SAMPLE_ROI_VERSION,
    capture_fixed_cnn_sample_roi,
)
from src.config import ConfigError, load_project_config
from src.recognition_profiles import RecognitionProfile, get_recognition_profile
from src.utils import ensure_dir, imread_unicode, imwrite_unicode, timestamp


MIN_SAMPLE_INTERVAL_SECONDS = 0.1
DEFAULT_SAMPLE_INTERVAL_SECONDS = 1.2


def collection_profile(profile: RecognitionProfile) -> RecognitionProfile:
    """Expose pending classes to collectors without changing model inference labels."""
    if profile.key != "nightmare" or "nightmare_14" in profile.labels:
        return profile
    return replace(profile, labels=profile.labels + ("nightmare_14",))


def normalize_profile_label(raw: str, profile: RecognitionProfile) -> str:
    value = str(raw).strip().split()[0] if str(raw).strip() else ""
    if value.isdigit():
        prefix = "nightmare" if profile.key == "nightmare" else "map"
        value = f"{prefix}_{int(value):02d}"
    return value


def validate_sample_interval(value: object) -> float:
    try:
        interval = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("采样间隔必须是数字。") from exc
    if interval < MIN_SAMPLE_INTERVAL_SECONDS:
        raise ValueError(f"采样间隔至少 {MIN_SAMPLE_INTERVAL_SECONDS:.1f} 秒。")
    return interval


class ImagePanel(ttk.Frame):
    def __init__(self, master, title: str, width: int, height: int) -> None:
        super().__init__(master)
        self.width = width
        self.height = height
        self._photo: Optional[ImageTk.PhotoImage] = None
        ttk.Label(self, text=title).pack(anchor="w")
        self.label = ttk.Label(self, anchor="center", relief="solid")
        self.label.pack(fill="both", expand=True)

    def set_image(self, image: Optional[np.ndarray]) -> None:
        if image is None:
            self._photo = None
            self.label.configure(image="", text="No image")
            return
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        pil = Image.fromarray(rgb)
        pil.thumbnail((self.width, self.height), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (self.width, self.height), (32, 32, 32))
        x = (self.width - pil.width) // 2
        y = (self.height - pil.height) // 2
        canvas.paste(pil, (x, y))
        self._photo = ImageTk.PhotoImage(canvas)
        self.label.configure(image=self._photo, text="")


class CNNSampleLabeler(tk.Tk):
    """Manual labelling and continuous sampling tool for CNN map recognition."""

    def __init__(self, profile: RecognitionProfile) -> None:
        super().__init__()
        self.profile = profile
        self.project = load_project_config(ROOT)
        self.manifest_path = profile.manifest_path(ROOT)
        self.sample_dir = profile.sample_dir(ROOT)
        deleted_dir_name = "nightmare_deleted_roi" if profile.key == "nightmare" else "deleted_roi"
        self.deleted_dir = ROOT / "assets" / "samples" / deleted_dir_name
        self.samples: list[dict[str, Any]] = []
        self.last_capture: Optional[CaptureInfo] = None
        self.last_roi: Optional[np.ndarray] = None
        self.running = False
        self.paused = False
        self.active_map_id = ""
        self.saved_this_run = 0
        self._capture_job: Optional[str] = None
        self._hotkey_job: Optional[str] = None
        self._hotkey_down: dict[int, bool] = {}
        self.tree_iid_to_index: dict[str, int] = {}

        self.map_ids = list(profile.labels)
        self.map_var = tk.StringVar(value=self.map_ids[0] if self.map_ids else "")
        self.quick_label_var = tk.StringVar(value="")
        self.interval_var = tk.DoubleVar(value=DEFAULT_SAMPLE_INTERVAL_SECONDS)
        self.status_var = tk.StringVar(value="")
        self.run_var = tk.StringVar(value="Stopped")
        self.filter_var = tk.StringVar(value="全部")
        self.counts_var = tk.StringVar(value="")

        self.title(f"CNN地图样本标注与连续采样 - {profile.display_name}")
        self.geometry("1320x820")
        self.minsize(1180, 720)
        self._load_manifest()
        self._build()
        self._bind_keys()
        self._refresh_all()

    def _build(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        top = ttk.Frame(root)
        top.pack(fill="x")
        ttk.Label(top, text="布局编号").pack(side="left")
        ttk.Entry(top, textvariable=self.quick_label_var, width=8).pack(side="left", padx=(4, 6))
        ttk.Button(top, text="确认编号", command=self.apply_quick_label).pack(side="left")
        ttk.Label(top, text="当前标签").pack(side="left", padx=(16, 4))
        values = [self._label_text(map_id) for map_id in self.map_ids]
        self.map_combo = ttk.Combobox(top, textvariable=self.map_var, values=values, width=24, state="readonly")
        if values:
            self.map_combo.set(values[0])
        self.map_combo.pack(side="left")
        ttk.Label(top, text="采样间隔秒").pack(side="left", padx=(16, 4))
        ttk.Spinbox(
            top,
            textvariable=self.interval_var,
            from_=MIN_SAMPLE_INTERVAL_SECONDS,
            to=10.0,
            increment=0.1,
            width=6,
        ).pack(side="left")
        ttk.Button(top, text="开始连续采样 (F6)", command=self.start_sampling).pack(side="left", padx=(12, 4))
        ttk.Button(top, text="暂停/继续 (F7)", command=self.toggle_pause).pack(side="left", padx=4)
        ttk.Button(top, text="停止 (F8)", command=self.stop_sampling).pack(side="left", padx=4)
        ttk.Button(top, text="单张采样并保存 (F10)", command=self.capture_and_save_once).pack(side="left", padx=12)
        ttk.Button(top, text="退出", command=self.on_close).pack(side="right")

        hint = ttk.Label(
            root,
            text=(
                f"当前为{self.profile.display_name}，先输入 1-{len(self.map_ids)} 或选择布局标签，确认后开始采样。"
                f"入口：{self.profile.entry_floor} / {self.profile.entry_door}；最短采样间隔 {MIN_SAMPLE_INTERVAL_SECONDS:.1f} 秒。"
                "下方样本列表支持重标注和删除。"
            ),
        )
        hint.pack(fill="x", pady=(8, 6))

        state_row = ttk.Frame(root)
        state_row.pack(fill="x")
        ttk.Label(state_row, text="状态:").pack(side="left")
        ttk.Label(state_row, textvariable=self.run_var, font=("Microsoft YaHei UI", 11, "bold")).pack(side="left", padx=6)
        ttk.Label(state_row, textvariable=self.counts_var).pack(side="right")

        main = ttk.PanedWindow(root, orient="horizontal")
        main.pack(fill="both", expand=True, pady=(8, 0))

        left = ttk.Frame(main)
        right = ttk.Frame(main)
        main.add(left, weight=3)
        main.add(right, weight=4)

        self.raw_panel = ImagePanel(left, "最新原始截图", 560, 250)
        self.roi_panel = ImagePanel(left, "最新 CNN ROI / 样本预览", 560, 360)
        self.raw_panel.pack(fill="both", expand=True, pady=(0, 8))
        self.roi_panel.pack(fill="both", expand=True)

        manage_top = ttk.Frame(right)
        manage_top.pack(fill="x")
        ttk.Label(manage_top, text="筛选").pack(side="left")
        filter_values = ["全部"] + self.map_ids
        self.filter_combo = ttk.Combobox(manage_top, textvariable=self.filter_var, values=filter_values, width=16, state="readonly")
        self.filter_combo.pack(side="left", padx=(4, 8))
        self.filter_combo.bind("<<ComboboxSelected>>", lambda _event: self._refresh_sample_tree())
        ttk.Button(manage_top, text="刷新", command=self._refresh_all).pack(side="left", padx=4)
        ttk.Button(manage_top, text="将选中样本重标注为当前标签", command=self.relabel_selected).pack(side="left", padx=8)
        ttk.Button(manage_top, text="删除选中样本", command=self.delete_selected).pack(side="left", padx=4)

        counts_box = ttk.LabelFrame(right, text="各布局样本数")
        counts_box.pack(fill="x", pady=(8, 0))
        self.count_tree = ttk.Treeview(counts_box, columns=("map_id", "count", "status"), show="headings", height=6)
        self.count_tree.heading("map_id", text="布局")
        self.count_tree.heading("count", text="样本数")
        self.count_tree.heading("status", text="状态")
        self.count_tree.column("map_id", width=90, anchor="w")
        self.count_tree.column("count", width=80, anchor="e")
        self.count_tree.column("status", width=120, anchor="w")
        count_ybar = ttk.Scrollbar(counts_box, orient="vertical", command=self.count_tree.yview)
        self.count_tree.configure(yscrollcommand=count_ybar.set)
        self.count_tree.pack(side="left", fill="x", expand=True, padx=(6, 0), pady=6)
        count_ybar.pack(side="right", fill="y", padx=(0, 6), pady=6)

        columns = ("sample_id", "map_id", "created_at", "roi_version", "note")
        self.tree = ttk.Treeview(right, columns=columns, show="headings", selectmode="extended")
        widths = {
            "sample_id": 260,
            "map_id": 70,
            "created_at": 150,
            "roi_version": 150,
            "note": 220,
        }
        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=widths[col], anchor="w")
        ybar = ttk.Scrollbar(right, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=ybar.set)
        self.tree.pack(side="left", fill="both", expand=True, pady=(8, 0))
        ybar.pack(side="right", fill="y", pady=(8, 0))
        self.tree.bind("<<TreeviewSelect>>", lambda _event: self.preview_selected())

        ttk.Label(root, textvariable=self.status_var, relief="sunken", anchor="w").pack(fill="x", pady=(8, 0))

    def _bind_keys(self) -> None:
        if sys.platform != "win32":
            self.bind_all("<F6>", lambda _event: self.start_sampling())
            self.bind_all("<F7>", lambda _event: self.toggle_pause())
            self.bind_all("<F8>", lambda _event: self.stop_sampling())
            self.bind_all("<F10>", lambda _event: self.capture_and_save_once())
        self.bind_all("<Delete>", lambda _event: self.delete_selected())
        self.bind_all("<Escape>", lambda _event: self.on_close())
        self._poll_global_hotkeys()

    def _poll_global_hotkeys(self) -> None:
        if sys.platform != "win32":
            return
        actions = {
            0x75: self.start_sampling,  # F6
            0x76: self.toggle_pause,  # F7
            0x77: self.stop_sampling,  # F8
            0x79: self.capture_and_save_once,  # F10
        }
        user32 = ctypes.windll.user32
        for vk, action in actions.items():
            is_down = bool(user32.GetAsyncKeyState(vk) & 0x8000)
            was_down = self._hotkey_down.get(vk, False)
            if is_down and not was_down:
                action()
            self._hotkey_down[vk] = is_down
        self._hotkey_job = self.after(30, self._poll_global_hotkeys)

    def _label_text(self, map_id: str) -> str:
        return f"{map_id} {self._map_name(map_id)}"

    def _map_name(self, map_id: str) -> str:
        cfg = self.project.maps.get(map_id)
        return cfg.name if cfg else self.profile.label_name(map_id)

    def _selected_map_id(self) -> str:
        return normalize_profile_label(self.map_var.get(), self.profile)

    def _is_valid_map_id(self, map_id: str) -> bool:
        return map_id in self.map_ids

    def apply_quick_label(self) -> None:
        raw = self.quick_label_var.get().strip()
        if not raw:
            return
        map_id = normalize_profile_label(raw, self.profile)
        if not self._is_valid_map_id(map_id):
            example = "nightmare_01" if self.profile.key == "nightmare" else "map_01"
            messagebox.showerror("编号无效", f"请输入 1-{len(self.map_ids)} 或 {example} 这种格式。")
            return
        self.map_combo.set(self._label_text(map_id))
        self.quick_label_var.set("")
        self.status_var.set(f"当前采样标签已设为 {map_id}")

    def _load_manifest(self) -> None:
        if not self.manifest_path.exists():
            self.samples = []
            return
        with self.manifest_path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
        raw = data.get("samples", []) if isinstance(data, dict) else []
        self.samples = [item for item in raw if isinstance(item, dict)]

    def _write_manifest(self) -> None:
        ensure_dir(self.manifest_path.parent)
        payload = {
            "version": 1,
            "profile": self.profile.key,
            "labels": list(self.profile.labels),
            "entry_floor": self.profile.entry_floor,
            "entry_door": self.profile.entry_door,
            "floors": list(self.profile.floors),
            "samples": self.samples,
        }
        self.manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _sample_path(self, item: dict[str, Any]) -> Path:
        raw = Path(str(item.get("image", "")))
        return raw if raw.is_absolute() else ROOT / raw

    def _refresh_all(self) -> None:
        self._load_manifest()
        self._refresh_sample_tree()
        self._refresh_counts()

    def _refresh_sample_tree(self) -> None:
        selected_filter = self.filter_var.get().strip()
        self.tree_iid_to_index.clear()
        for item in self.tree.get_children():
            self.tree.delete(item)
        for index in range(len(self.samples) - 1, -1, -1):
            item = self.samples[index]
            map_id = str(item.get("map_id", ""))
            if selected_filter and selected_filter != "全部" and map_id != selected_filter:
                continue
            sample_id = str(item.get("sample_id", ""))
            iid = f"row_{index}_{sample_id}"
            self.tree_iid_to_index[iid] = index
            self.tree.insert(
                "",
                "end",
                iid=iid,
                values=(
                    sample_id,
                    map_id,
                    str(item.get("created_at", "")),
                    str(item.get("roi_version", "")),
                    str(item.get("note", "")),
                ),
            )

    def _refresh_counts(self) -> None:
        counts = {map_id: 0 for map_id in self.map_ids}
        for item in self.samples:
            map_id = str(item.get("map_id", ""))
            counts[map_id] = counts.get(map_id, 0) + 1
        labelled = sum(counts.values())
        missing = [map_id for map_id in self.map_ids if counts.get(map_id, 0) == 0]
        self.counts_var.set(f"样本总数 {labelled}；本轮 {self.saved_this_run}；无样本类别 {len(missing)}")
        if hasattr(self, "count_tree"):
            for row in self.count_tree.get_children():
                self.count_tree.delete(row)
            for map_id in self.map_ids:
                count = counts.get(map_id, 0)
                status = "缺样本" if count == 0 else "偏少" if count < 20 else "可训练"
                self.count_tree.insert("", "end", values=(map_id, count, status))

    def _capture_roi(self) -> tuple[CaptureInfo, np.ndarray]:
        return capture_fixed_cnn_sample_roi()

    def _save_roi_sample(self, map_id: str, roi: np.ndarray, note: str) -> dict[str, Any]:
        if not self._is_valid_map_id(map_id):
            raise RuntimeError(f"未知地图标签：{map_id}")
        ensure_dir(self.sample_dir)
        sample_id = f"{map_id}_{timestamp()}"
        image_path = self.sample_dir / f"{sample_id}.png"
        if not imwrite_unicode(image_path, roi):
            raise RuntimeError(f"样本图片保存失败：{image_path}")
        item = {
            "sample_id": sample_id,
            "map_id": map_id,
            "map_name": self._map_name(map_id),
            "image": image_path.relative_to(ROOT).as_posix(),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "note": note,
            "roi_version": FIXED_CNN_SAMPLE_ROI_VERSION,
            "profile": self.profile.key,
            "entry_floor": self.profile.entry_floor,
            "entry_door": self.profile.entry_door,
        }
        self.samples.append(item)
        self._write_manifest()
        return item

    def capture_and_save_once(self) -> None:
        self.apply_quick_label()
        map_id = self._selected_map_id()
        if not self._is_valid_map_id(map_id):
            messagebox.showerror("标签无效", f"请选择或输入有效标签：{map_id}")
            return
        try:
            capture, roi = self._capture_roi()
            item = self._save_roi_sample(map_id, roi, "cnn_labeler_manual_once")
        except (CaptureError, ValueError, RuntimeError) as exc:
            self.status_var.set(f"采样失败：{exc}")
            messagebox.showerror("采样失败", str(exc))
            return
        self.last_capture = capture
        self.last_roi = roi
        self.saved_this_run += 1
        self.raw_panel.set_image(capture.image)
        self.roi_panel.set_image(roi)
        self._refresh_all()
        self.status_var.set(f"已保存 {item['sample_id']} -> {map_id}")

    def start_sampling(self) -> None:
        if self.running:
            return
        self.apply_quick_label()
        map_id = self._selected_map_id()
        if not self._is_valid_map_id(map_id):
            messagebox.showerror("标签无效", f"请选择或输入有效标签：{map_id}")
            return
        try:
            interval = validate_sample_interval(self.interval_var.get())
        except ValueError as exc:
            self.interval_var.set(DEFAULT_SAMPLE_INTERVAL_SECONDS)
            messagebox.showerror("采样间隔无效", str(exc))
            return
        self.active_map_id = map_id
        self.running = True
        self.paused = False
        self.saved_this_run = 0
        self.map_combo.configure(state="disabled")
        self.run_var.set(f"Running -> {map_id}, every {interval:.1f}s")
        self.status_var.set(f"开始连续采样：{map_id}")
        self._capture_once_for_loop()

    def stop_sampling(self) -> None:
        if self._capture_job is not None:
            try:
                self.after_cancel(self._capture_job)
            except Exception:
                pass
            self._capture_job = None
        if not self.running:
            return
        self.running = False
        self.paused = False
        self.active_map_id = ""
        self.map_combo.configure(state="readonly")
        self.run_var.set("Stopped")
        self.status_var.set(f"连续采样已停止，本轮保存 {self.saved_this_run} 张。")

    def toggle_pause(self) -> None:
        if not self.running:
            self.status_var.set("尚未开始采样。")
            return
        self.paused = not self.paused
        if self.paused:
            self._cancel_capture_job()
            self.run_var.set("Paused")
            self.status_var.set("已暂停。")
        else:
            self.run_var.set(f"Running -> {self.active_map_id}, every {float(self.interval_var.get()):.1f}s")
            self.status_var.set("已继续。")
            self._schedule_next()

    def _schedule_next(self) -> None:
        if not self.running or self.paused:
            return
        self._cancel_capture_job()
        interval_ms = max(100, int(validate_sample_interval(self.interval_var.get()) * 1000))
        self._capture_job = self.after(interval_ms, self._capture_once_for_loop)

    def _cancel_capture_job(self) -> None:
        if self._capture_job is None:
            return
        try:
            self.after_cancel(self._capture_job)
        except tk.TclError:
            pass
        self._capture_job = None

    def _capture_once_for_loop(self) -> None:
        self._capture_job = None
        if not self.running or self.paused:
            return
        try:
            capture, roi = self._capture_roi()
            item = self._save_roi_sample(self.active_map_id, roi, "cnn_labeler_continuous")
        except (CaptureError, ValueError, RuntimeError) as exc:
            self.status_var.set(f"连续采样失败：{exc}")
            self._schedule_next()
            return
        self.last_capture = capture
        self.last_roi = roi
        self.saved_this_run += 1
        self.raw_panel.set_image(capture.image)
        self.roi_panel.set_image(roi)
        self._refresh_all()
        self.status_var.set(f"已保存 {item['sample_id']} -> {self.active_map_id}")
        self._schedule_next()

    def _selected_manifest_items(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for iid in self.tree.selection():
            index = self.tree_iid_to_index.get(str(iid))
            if index is not None and 0 <= index < len(self.samples):
                items.append(self.samples[index])
        return items

    def preview_selected(self) -> None:
        items = self._selected_manifest_items()
        if not items:
            return
        path = self._sample_path(items[-1])
        image = imread_unicode(path)
        if image is None:
            self.status_var.set(f"样本图片读取失败：{path}")
            return
        self.roi_panel.set_image(image)
        self.status_var.set(f"预览：{items[-1].get('sample_id')} / {items[-1].get('map_id')}")

    def relabel_selected(self) -> None:
        items = self._selected_manifest_items()
        if not items:
            self.status_var.set("请先在列表中选择样本。")
            return
        self.apply_quick_label()
        target = self._selected_map_id()
        if not self._is_valid_map_id(target):
            messagebox.showerror("标签无效", f"请选择有效目标标签：{target}")
            return
        if not messagebox.askyesno("确认重标注", f"将 {len(items)} 个样本重标注为 {target}？"):
            return
        now = datetime.now().isoformat(timespec="seconds")
        for item in items:
            old = str(item.get("map_id", ""))
            item["map_id"] = target
            item["map_name"] = self._map_name(target)
            item["relabel_note"] = f"relabelled from {old} at {now}"
        self._write_manifest()
        self._refresh_all()
        self.status_var.set(f"已重标注 {len(items)} 个样本 -> {target}")

    def delete_selected(self) -> None:
        items = self._selected_manifest_items()
        if not items:
            self.status_var.set("请先在列表中选择样本。")
            return
        if not messagebox.askyesno("确认删除", f"从训练集中删除 {len(items)} 个样本？图片会移动到 deleted_roi。"):
            return
        ensure_dir(self.deleted_dir)
        deleted_objects = {id(item) for item in items}
        for item in items:
            src = self._sample_path(item)
            if src.exists():
                dst = self.deleted_dir / f"{src.stem}_deleted_{timestamp()}{src.suffix}"
                try:
                    shutil.move(str(src), str(dst))
                    item["deleted_image"] = dst.relative_to(ROOT).as_posix()
                except Exception:
                    pass
        self.samples = [item for item in self.samples if id(item) not in deleted_objects]
        self._write_manifest()
        self._refresh_all()
        self.status_var.set(f"已删除 {len(items)} 个样本。")

    def on_close(self) -> None:
        if self._hotkey_job is not None:
            try:
                self.after_cancel(self._hotkey_job)
            except Exception:
                pass
            self._hotkey_job = None
        self.stop_sampling()
        self.destroy()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CNN地图样本标注与连续采样工具")
    parser.add_argument("--profile", default="difficulty", choices=("difficulty", "nightmare"))
    args = parser.parse_args(argv)
    try:
        app = CNNSampleLabeler(collection_profile(get_recognition_profile(args.profile)))
    except ConfigError as exc:
        print(f"Startup failed: {exc}", file=sys.stderr)
        return 2
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
