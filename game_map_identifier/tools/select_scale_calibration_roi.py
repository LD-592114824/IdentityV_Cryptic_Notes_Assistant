from __future__ import annotations

import json
import sys
import tkinter as tk
import argparse
from pathlib import Path
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from estimate_per_layout_scales import _index_candidates
from game_map_localizer.src.utils import imread_unicode


def _load_candidates(map_id: str, offset: int, limit: int) -> list[dict]:
    candidates = []
    for sample_dir in _index_candidates(200).get(map_id, []):
        roi_path = sample_dir / "original_roi.png"
        if not roi_path.exists():
            roi_path = sample_dir / "input_roi.png"
        if roi_path.exists():
            candidates.append({"sample_dir": str(sample_dir), "roi_path": str(roi_path)})
    return candidates[max(0, offset) : max(0, offset) + max(1, limit)]


class RoiSelector(tk.Tk):
    def __init__(self, map_id: str, offset: int, limit: int) -> None:
        super().__init__()
        self.title(f"{map_id} - 选择用于手动标定 scale 的 ROI ({offset + 1}-{offset + limit})")
        self.geometry("1320x920")
        self.minsize(980, 640)
        self.map_id = map_id
        self.offset = offset
        self.candidates = _load_candidates(map_id, offset, limit)
        self.selection_path = (
            ROOT / "assets" / "debug" / "manual_scale_calibration" / map_id / "manual_roi_selection.json"
        )
        self.photos: list[ImageTk.PhotoImage] = []
        self.status_var = tk.StringVar(value="点击一张 ROI 选用；选择会立即保存。")
        self._build()

    def _build(self) -> None:
        outer = ttk.Frame(self, padding=12)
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
        for index, item in enumerate(self.candidates):
            image = imread_unicode(Path(item["roi_path"]))
            if image is None:
                continue
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            preview = Image.fromarray(rgb)
            preview.thumbnail((350, 275), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(preview)
            self.photos.append(photo)
            candidate_number = self.offset + index + 1
            title = (
                f"候选 {candidate_number}: {Path(item['sample_dir']).name}\n"
                f"{Path(item['roi_path']).name}"
            )
            card = ttk.Frame(frame, padding=6, relief="solid")
            card.grid(row=index // 3, column=index % 3, padx=6, pady=6, sticky="nsew")
            button = tk.Button(card, image=photo, command=lambda i=item, n=candidate_number: self._select(i, n), cursor="hand2")
            button.pack()
            ttk.Label(card, text=title, justify="left", wraplength=350).pack(fill="x", pady=(5, 0))
        for column in range(3):
            frame.columnconfigure(column, weight=1)
        ttk.Label(self, textvariable=self.status_var, anchor="w", padding=(12, 8)).pack(fill="x")

    def _select(self, item: dict, candidate_number: int) -> None:
        payload = {
            "map_id": self.map_id,
            "candidate_number": candidate_number,
            "sample_dir": item["sample_dir"],
            "roi_path": item["roi_path"],
        }
        self.selection_path.parent.mkdir(parents=True, exist_ok=True)
        self.selection_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.status_var.set(f"已选候选 {candidate_number}: {Path(item['sample_dir']).name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--map-id", required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    RoiSelector(args.map_id, args.offset, args.limit).mainloop()
