from __future__ import annotations

import json
import shutil
import sys
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Optional

import cv2
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_project_config
from src.utils import ensure_dir, imread_unicode


@dataclass
class RelabelItem:
    source: str
    sample_id: str
    image: str
    created_at: str
    map_id: str = ""
    note: str = ""
    roi_version: str = ""


def read_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else default


def write_json(path: Path, data: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


class SampleRelabeler(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.project = load_project_config(ROOT)
        self.sample_path = ROOT / "config" / "screenshot_samples.json"
        self.pending_path = ROOT / "config" / "pending_samples.json"
        self.deleted_path = ROOT / "config" / "deleted_samples.json"
        self.samples_manifest = read_json(self.sample_path, {"version": 1, "samples": []})
        self.pending_manifest = read_json(self.pending_path, {"version": 1, "pending_samples": [], "assigned_samples": []})
        self.deleted_manifest = read_json(self.deleted_path, {"version": 1, "deleted_samples": []})
        self.all_items = self._load_items()
        self.items: list[RelabelItem] = []
        self.index = 0
        self.photo: Optional[ImageTk.PhotoImage] = None

        self.title("Screenshot Sample Relabeler")
        self.geometry("1040x760")
        self.minsize(900, 640)

        self.map_var = tk.StringVar()
        self.filter_var = tk.StringVar(value="全部")
        self.status_var = tk.StringVar()
        self.info_var = tk.StringVar()
        self._build()
        self._bind_keys()
        self.apply_filter(reset_index=True)

    def _load_items(self) -> list[RelabelItem]:
        items: list[RelabelItem] = []
        for item in self.samples_manifest.get("samples", []):
            if isinstance(item, dict):
                items.append(
                    RelabelItem(
                        source="sample",
                        sample_id=str(item.get("sample_id", "")),
                        image=str(item.get("image", "")),
                        created_at=str(item.get("created_at", "")),
                        map_id=str(item.get("map_id", "")),
                        note=str(item.get("note", "")),
                        roi_version=str(item.get("roi_version", "")),
                    )
                )
        for item in self.pending_manifest.get("pending_samples", []):
            if isinstance(item, dict):
                items.append(
                    RelabelItem(
                        source="pending",
                        sample_id=str(item.get("sample_id", "")),
                        image=str(item.get("image", "")),
                        created_at=str(item.get("created_at", "")),
                        map_id="",
                        note=str(item.get("note", "")),
                        roi_version=str(item.get("roi_version", "")),
                    )
                )
        return [item for item in items if item.sample_id and item.image]

    def _filter_values(self) -> list[str]:
        values = ["全部", "待标注", "正式样本"]
        values.extend(f"{map_id} {cfg.name}" for map_id, cfg in self.project.maps.items())
        return values

    def _build(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        top = ttk.Frame(root)
        top.pack(fill="x")
        ttk.Button(top, text="上一张 (A)", command=lambda: self.move(-1)).pack(side="left")
        ttk.Button(top, text="下一张 (D)", command=lambda: self.move(1)).pack(side="left", padx=6)
        ttk.Label(top, text="筛选").pack(side="left", padx=(8, 4))
        self.filter_combo = ttk.Combobox(
            top,
            textvariable=self.filter_var,
            values=self._filter_values(),
            width=18,
            state="readonly",
        )
        self.filter_combo.pack(side="left")
        self.filter_combo.bind("<<ComboboxSelected>>", lambda _event: self.apply_filter(reset_index=True))
        ttk.Label(top, textvariable=self.info_var).pack(side="left", padx=12)

        map_values = [f"{map_id} {cfg.name}" for map_id, cfg in self.project.maps.items()]
        ttk.Label(top, text="重新标注为").pack(side="left", padx=(20, 4))
        self.map_combo = ttk.Combobox(top, textvariable=self.map_var, values=map_values, width=20, state="readonly")
        self.map_combo.pack(side="left")
        ttk.Button(top, text="保存标注 (S)", command=self.save_current).pack(side="left", padx=8)
        ttk.Button(top, text="复用到所选地图 (R)", command=self.reuse_current).pack(side="left")
        ttk.Button(top, text="转为待标注 (P)", command=self.demote_current).pack(side="left")
        ttk.Button(top, text="删除样本 (Delete)", command=self.delete_current).pack(side="left", padx=8)
        ttk.Button(top, text="退出", command=self.destroy).pack(side="right")

        self.image_label = ttk.Label(root, anchor="center", relief="solid")
        self.image_label.pack(fill="both", expand=True, pady=10)

        ttk.Label(root, textvariable=self.status_var, relief="sunken", anchor="w").pack(fill="x")

    def _bind_keys(self) -> None:
        self.bind("<a>", lambda _event: self.move(-1))
        self.bind("<A>", lambda _event: self.move(-1))
        self.bind("<Left>", lambda _event: self.move(-1))
        self.bind("<d>", lambda _event: self.move(1))
        self.bind("<D>", lambda _event: self.move(1))
        self.bind("<Right>", lambda _event: self.move(1))
        self.bind("<s>", lambda _event: self.save_current())
        self.bind("<S>", lambda _event: self.save_current())
        self.bind("<r>", lambda _event: self.reuse_current())
        self.bind("<R>", lambda _event: self.reuse_current())
        self.bind("<p>", lambda _event: self.demote_current())
        self.bind("<P>", lambda _event: self.demote_current())
        self.bind("<Delete>", lambda _event: self.delete_current())
        self.bind("<BackSpace>", lambda _event: self.delete_current())
        self.bind("<Escape>", lambda _event: self.destroy())

    def selected_map_id(self) -> str:
        raw = self.map_var.get().strip()
        return raw.split()[0] if raw else ""

    def selected_filter_key(self) -> str:
        raw = self.filter_var.get().strip()
        return raw.split()[0] if raw else "全部"

    def _item_matches_filter(self, item: RelabelItem, key: str) -> bool:
        if key == "全部":
            return True
        if key == "待标注":
            return item.source == "pending"
        if key == "正式样本":
            return item.source == "sample"
        return item.source == "sample" and item.map_id == key

    def refresh_items(self, reset_index: bool = False) -> None:
        self.all_items = self._load_items()
        self.filter_combo.configure(values=self._filter_values())
        self.apply_filter(reset_index=reset_index)

    def apply_filter(self, reset_index: bool = True) -> None:
        previous_id = ""
        if not reset_index and self.items and 0 <= self.index < len(self.items):
            previous_id = self.items[self.index].sample_id
        key = self.selected_filter_key()
        self.items = [item for item in self.all_items if self._item_matches_filter(item, key)]
        if previous_id:
            for idx, item in enumerate(self.items):
                if item.sample_id == previous_id:
                    self.index = idx
                    break
            else:
                self.index = min(self.index, max(0, len(self.items) - 1))
        else:
            self.index = 0
        self.show_current()

    def show_current(self) -> None:
        if not self.items:
            self.info_var.set(f"没有可重标注样本  筛选: {self.filter_var.get()}")
            self.status_var.set("")
            self.photo = None
            self.image_label.configure(image="", text="当前筛选下没有样本")
            return
        item = self.items[self.index]
        path = ROOT / item.image
        image = imread_unicode(path)
        if image is None:
            self.image_label.configure(image="", text=f"无法读取图像：{path}")
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            pil.thumbnail((980, 620), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (980, 620), (32, 32, 32))
            x = (980 - pil.width) // 2
            y = (620 - pil.height) // 2
            canvas.paste(pil, (x, y))
            self.photo = ImageTk.PhotoImage(canvas)
            self.image_label.configure(image=self.photo, text="")
        if item.map_id:
            cfg = self.project.maps.get(item.map_id)
            self.map_var.set(f"{item.map_id} {cfg.name if cfg else ''}".strip())
        else:
            values = list(self.project.maps.items())
            if values:
                self.map_var.set(f"{values[0][0]} {values[0][1].name}")
        self.info_var.set(
            f"{self.index + 1}/{len(self.items)}  {item.source}: {item.sample_id}  筛选: {self.filter_var.get()}"
        )
        self.status_var.set(f"created_at={item.created_at}  current_map={item.map_id or '未标注'}  roi_version={item.roi_version or 'legacy'}  image={item.image}")

    def move(self, delta: int) -> None:
        if not self.items:
            return
        self.index = (self.index + delta) % len(self.items)
        self.show_current()

    def save_current(self) -> None:
        if not self.items:
            return
        item = self.items[self.index]
        map_id = self.selected_map_id()
        if map_id not in self.project.maps:
            messagebox.showerror("地图无效", f"请选择有效地图：{map_id}")
            return
        if item.source == "sample":
            self._update_sample(item, map_id)
        else:
            self._assign_pending(item, map_id)
        write_json(self.sample_path, self.samples_manifest)
        write_json(self.pending_path, self.pending_manifest)
        self.refresh_items(reset_index=False)

    def reuse_current(self) -> None:
        if not self.items:
            return
        item = self.items[self.index]
        map_id = self.selected_map_id()
        if map_id not in self.project.maps:
            messagebox.showerror("地图无效", f"请选择有效地图：{map_id}")
            return
        if item.source != "sample":
            messagebox.showinfo("不能复用待标注样本", "请先把待标注样本保存为正式样本，再执行复用。")
            return
        if item.map_id == map_id:
            messagebox.showinfo("无需复用", f"当前样本已经属于 {map_id}。")
            return
        ok = messagebox.askyesno(
            "确认复用样本",
            f"将当前样本复用到 {map_id}？\n\n"
            f"原样本仍会保留在 {item.map_id}，程序会复制一份图片并新增 {map_id} 的样本记录。",
        )
        if not ok:
            return
        try:
            self._reuse_sample(item, map_id)
        except Exception as exc:
            messagebox.showerror("复用失败", str(exc))
            return
        write_json(self.sample_path, self.samples_manifest)
        self.refresh_items(reset_index=False)

    def delete_current(self) -> None:
        if not self.items:
            return
        item = self.items[self.index]
        ok = messagebox.askyesno(
            "确认删除样本",
            f"确认删除当前样本吗？\n\n{item.source}: {item.sample_id}\n\n图片会移到 deleted_roi 备份目录，不会直接永久删除。",
        )
        if not ok:
            return
        try:
            self._delete_item(item)
        except Exception as exc:
            messagebox.showerror("删除失败", str(exc))
            return
        write_json(self.sample_path, self.samples_manifest)
        write_json(self.pending_path, self.pending_manifest)
        write_json(self.deleted_path, self.deleted_manifest)
        self.refresh_items(reset_index=False)

    def demote_current(self) -> None:
        if not self.items:
            return
        item = self.items[self.index]
        if item.source != "sample":
            messagebox.showinfo("已经是待标注", "当前项本来就是待标注样本。")
            return
        try:
            self._demote_sample(item)
        except Exception as exc:
            messagebox.showerror("转为待标注失败", str(exc))
            return
        write_json(self.sample_path, self.samples_manifest)
        write_json(self.pending_path, self.pending_manifest)
        self.refresh_items(reset_index=False)

    def _update_sample(self, item: RelabelItem, map_id: str) -> None:
        for sample in self.samples_manifest.get("samples", []):
            if isinstance(sample, dict) and sample.get("sample_id") == item.sample_id:
                old_id = sample.get("map_id", "")
                sample["map_id"] = map_id
                sample["map_name"] = self.project.maps[map_id].name
                sample.setdefault("roi_version", item.roi_version or "legacy")
                sample["relabel_note"] = f"relabelled from {old_id}"
                self.status_var.set(f"已更新：{item.sample_id} -> {map_id}")
                return

    def _sample_record(self, sample_id: str) -> dict[str, Any]:
        for sample in self.samples_manifest.get("samples", []):
            if isinstance(sample, dict) and sample.get("sample_id") == sample_id:
                return sample
        raise RuntimeError(f"未找到正式样本：{sample_id}")

    def _unique_sample_id(self, base_id: str) -> str:
        existing = {
            str(sample.get("sample_id", ""))
            for sample in self.samples_manifest.get("samples", [])
            if isinstance(sample, dict)
        }
        if base_id not in existing:
            return base_id
        suffix = 2
        while f"{base_id}_{suffix}" in existing:
            suffix += 1
        return f"{base_id}_{suffix}"

    def _reuse_sample(self, item: RelabelItem, map_id: str) -> None:
        source_sample = self._sample_record(item.sample_id)
        source_path = ROOT / item.image
        if not source_path.exists():
            raise RuntimeError(f"源图片不存在：{source_path}")

        target_dir = ensure_dir(ROOT / "assets" / "samples" / "game_roi")
        base_id = f"{map_id}_reuse_{item.sample_id}"
        new_sample_id = self._unique_sample_id(base_id)
        target_path = target_dir / f"{new_sample_id}{source_path.suffix or '.png'}"
        shutil.copy2(source_path, target_path)

        reused_item = dict(source_sample)
        reused_item["sample_id"] = new_sample_id
        reused_item["map_id"] = map_id
        reused_item["map_name"] = self.project.maps[map_id].name
        reused_item["image"] = target_path.relative_to(ROOT).as_posix()
        reused_item["created_at"] = datetime.now().isoformat(timespec="seconds")
        reused_item["reused_from_sample_id"] = item.sample_id
        reused_item["reused_from_map_id"] = item.map_id
        reused_item["reuse_note"] = f"reused from {item.sample_id} because early fog view is indistinguishable"
        self.samples_manifest.setdefault("samples", []).append(reused_item)
        self.status_var.set(f"已复用：{item.sample_id} -> {map_id} ({new_sample_id})")

    def _demote_sample(self, item: RelabelItem) -> None:
        source_path = ROOT / item.image
        target_dir = ensure_dir(ROOT / "assets" / "samples" / "pending_roi")
        pending_id = f"pending_{item.sample_id}"
        target_path = target_dir / f"{pending_id}.png"
        shutil.copy2(source_path, target_path)

        removed_sample = None
        remaining_samples = []
        for sample in self.samples_manifest.get("samples", []):
            if isinstance(sample, dict) and sample.get("sample_id") == item.sample_id:
                removed_sample = sample
            else:
                remaining_samples.append(sample)
        if removed_sample is None:
            raise RuntimeError(f"未找到正式样本：{item.sample_id}")

        self.samples_manifest["samples"] = remaining_samples
        pending_item = {
            "sample_id": pending_id,
            "status": "pending",
            "image": target_path.relative_to(ROOT).as_posix(),
            "created_at": removed_sample.get("created_at", item.created_at),
            "note": removed_sample.get("note", item.note),
            "roi_version": removed_sample.get("roi_version", item.roi_version or "legacy"),
            "demoted_from_sample_id": item.sample_id,
            "demoted_from_map_id": removed_sample.get("map_id", item.map_id),
        }
        self.pending_manifest.setdefault("pending_samples", []).append(pending_item)
        self.status_var.set(f"已转为待标注：{item.sample_id}")

    def _delete_item(self, item: RelabelItem) -> None:
        source_path = ROOT / item.image
        target_dir = ensure_dir(ROOT / "assets" / "samples" / "deleted_roi")
        target_path = target_dir / f"{item.sample_id}.png"
        if source_path.exists():
            shutil.move(str(source_path), str(target_path))

        removed = None
        if item.source == "sample":
            remaining = []
            for sample in self.samples_manifest.get("samples", []):
                if isinstance(sample, dict) and sample.get("sample_id") == item.sample_id:
                    removed = sample
                else:
                    remaining.append(sample)
            self.samples_manifest["samples"] = remaining
        else:
            remaining = []
            for pending in self.pending_manifest.get("pending_samples", []):
                if isinstance(pending, dict) and pending.get("sample_id") == item.sample_id:
                    removed = pending
                else:
                    remaining.append(pending)
            self.pending_manifest["pending_samples"] = remaining

        if removed is None:
            raise RuntimeError(f"未在清单中找到样本：{item.sample_id}")
        deleted_item = dict(removed)
        deleted_item["deleted_from"] = item.source
        deleted_item["deleted_image_backup"] = target_path.relative_to(ROOT).as_posix()
        self.deleted_manifest.setdefault("deleted_samples", []).append(deleted_item)
        self.status_var.set(f"已删除样本：{item.sample_id}")

    def _assign_pending(self, item: RelabelItem, map_id: str) -> None:
        src = ROOT / item.image
        target_dir = ensure_dir(ROOT / "assets" / "samples" / "game_roi")
        new_sample_id = f"{map_id}_{item.sample_id.removeprefix('pending_')}"
        dst = target_dir / f"{new_sample_id}.png"
        shutil.copy2(src, dst)
        self.samples_manifest.setdefault("samples", []).append(
            {
                "sample_id": new_sample_id,
                "map_id": map_id,
                "map_name": self.project.maps[map_id].name,
                "image": dst.relative_to(ROOT).as_posix(),
                "created_at": item.created_at,
                "note": item.note,
                "roi_version": item.roi_version or "legacy",
                "source_pending_sample_id": item.sample_id,
            }
        )
        remaining = []
        assigned_item = None
        for pending in self.pending_manifest.get("pending_samples", []):
            if isinstance(pending, dict) and pending.get("sample_id") == item.sample_id:
                pending["status"] = "assigned"
                pending["assigned_map_id"] = map_id
                pending["assigned_sample_id"] = new_sample_id
                assigned_item = pending
            else:
                remaining.append(pending)
        self.pending_manifest["pending_samples"] = remaining
        if assigned_item is not None:
            self.pending_manifest.setdefault("assigned_samples", []).append(assigned_item)
        self.status_var.set(f"已转正：{item.sample_id} -> {map_id}")


def main() -> int:
    app = SampleRelabeler()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
