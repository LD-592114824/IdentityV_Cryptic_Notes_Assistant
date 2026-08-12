from __future__ import annotations

import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from estimate_per_layout_scales import _index_candidates
from game_map_localizer.src.utils import imread_unicode


QUEUE_PATH = ROOT / "assets" / "debug" / "manual_scale_calibration" / "recalibration_queue_20260801.json"
PAGE_SIZE = 30


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


class RoiQueueSelector(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.geometry("1320x920")
        self.minsize(980, 640)
        self.queue = _read_json(QUEUE_PATH)
        self.map_ids = list(self.queue["scale_recalibration"])
        self.candidate_index = _index_candidates(200)
        self.index = self._first_pending_index()
        self.page = 0
        self.photos: list[ImageTk.PhotoImage] = []
        self.status_var = tk.StringVar()
        self.progress_var = tk.StringVar()
        self.body = ttk.Frame(self)
        self._build_header()
        self.body.pack(fill="both", expand=True)
        self._render_map()

    def _first_pending_index(self) -> int:
        for index, map_id in enumerate(self.map_ids):
            selection = ROOT / "assets" / "debug" / "manual_scale_calibration" / map_id / "manual_roi_selection.json"
            if not selection.is_file():
                return index
            payload = _read_json(selection)
            item = self.queue["scale_recalibration"][map_id]
            item["selected_roi"] = payload.get("roi_path")
            item["selected_candidate_number"] = payload.get("candidate_number")
            item["status"] = "roi_selected"
        self._save_queue()
        return len(self.map_ids)

    def _build_header(self) -> None:
        header = ttk.Frame(self, padding=(12, 10))
        header.pack(fill="x")
        ttk.Label(header, textvariable=self.progress_var).pack(side="left")
        ttk.Button(header, text="上一页", command=lambda: self._change_page(-1)).pack(side="right", padx=(6, 0))
        ttk.Button(header, text="下一页", command=lambda: self._change_page(1)).pack(side="right")
        ttk.Label(self, textvariable=self.status_var, anchor="w", padding=(12, 0, 12, 8)).pack(fill="x")

    def _candidates(self, map_id: str) -> list[dict]:
        result = []
        for sample_dir in self.candidate_index.get(map_id, []):
            roi_path = sample_dir / "original_roi.png"
            if not roi_path.is_file():
                roi_path = sample_dir / "input_roi.png"
            if roi_path.is_file():
                result.append({"sample_dir": str(sample_dir), "roi_path": str(roi_path)})
        return result

    def _render_map(self) -> None:
        for child in self.body.winfo_children():
            child.destroy()
        self.photos.clear()
        if self.index >= len(self.map_ids):
            self.title("ROI 选择完成")
            self.progress_var.set(f"已完成 {len(self.map_ids)}/{len(self.map_ids)}")
            self.status_var.set("所有待重新标定布局的 ROI 均已选择。")
            ttk.Label(self.body, text="ROI 选择完成", font=("Segoe UI", 24)).pack(expand=True)
            return
        map_id = self.map_ids[self.index]
        candidates = self._candidates(map_id)
        max_page = max(0, (len(candidates) - 1) // PAGE_SIZE)
        self.page = min(self.page, max_page)
        start = self.page * PAGE_SIZE
        page_items = candidates[start : start + PAGE_SIZE]
        self.title(f"{map_id} - 选择用于手动标定 scale 的 ROI")
        self.progress_var.set(
            f"布局 {self.index + 1}/{len(self.map_ids)}: {map_id}   "
            f"候选 {start + 1}-{start + len(page_items)}/{len(candidates)}   页 {self.page + 1}/{max_page + 1}"
        )
        self.status_var.set("点击候选后会保存，并自动进入下一个布局。")
        outer = ttk.Frame(self.body, padding=(12, 0, 12, 12))
        outer.pack(fill="both", expand=True)
        canvas = tk.Canvas(outer, highlightthickness=0)
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        frame = ttk.Frame(canvas)
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.create_window((0, 0), window=frame, anchor="nw")
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        frame.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind_all("<MouseWheel>", lambda event: canvas.yview_scroll(-int(event.delta / 120), "units"))
        for page_index, item in enumerate(page_items):
            image = imread_unicode(Path(item["roi_path"]))
            if image is None:
                continue
            preview = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            preview.thumbnail((350, 275), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(preview)
            self.photos.append(photo)
            candidate_number = start + page_index + 1
            card = ttk.Frame(frame, padding=6, relief="solid")
            card.grid(row=page_index // 3, column=page_index % 3, padx=6, pady=6, sticky="nsew")
            tk.Button(
                card,
                image=photo,
                command=lambda i=item, n=candidate_number: self._select(i, n),
                cursor="hand2",
            ).pack()
            ttk.Label(
                card,
                text=f"候选 {candidate_number}: {Path(item['sample_dir']).name}\n{Path(item['roi_path']).name}",
                justify="left",
                wraplength=350,
            ).pack(fill="x", pady=(5, 0))
        for column in range(3):
            frame.columnconfigure(column, weight=1)

    def _change_page(self, delta: int) -> None:
        if self.index >= len(self.map_ids):
            return
        candidates = self._candidates(self.map_ids[self.index])
        max_page = max(0, (len(candidates) - 1) // PAGE_SIZE)
        target = max(0, min(max_page, self.page + delta))
        if target != self.page:
            self.page = target
            self._render_map()

    def _select(self, item: dict, candidate_number: int) -> None:
        map_id = self.map_ids[self.index]
        payload = {
            "map_id": map_id,
            "candidate_number": candidate_number,
            "sample_dir": item["sample_dir"],
            "roi_path": item["roi_path"],
        }
        selection_path = (
            ROOT / "assets" / "debug" / "manual_scale_calibration" / map_id / "manual_roi_selection.json"
        )
        selection_path.parent.mkdir(parents=True, exist_ok=True)
        selection_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        queue_item = self.queue["scale_recalibration"][map_id]
        queue_item["selected_roi"] = item["roi_path"]
        queue_item["selected_candidate_number"] = candidate_number
        queue_item["status"] = "roi_selected"
        self._save_queue()
        self.index += 1
        self.page = 0
        self._render_map()

    def _save_queue(self) -> None:
        QUEUE_PATH.write_text(json.dumps(self.queue, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    RoiQueueSelector().mainloop()
