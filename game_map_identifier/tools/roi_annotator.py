from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_raw_maps_json, resolve_project_path, save_maps_json
from src.utils import draw_roi, imread_unicode

ROI = Tuple[int, int, int, int]


class ROIAnnotator:
    def __init__(self, maps: Dict[str, Any], start_map_id: Optional[str] = None, roi_key: str = "door_1_corridor_roi") -> None:
        self.maps = maps
        self.roi_key = roi_key
        self.map_ids = list(maps.keys())
        if not self.map_ids:
            raise RuntimeError("maps.json 中没有地图配置")
        self.index = self.map_ids.index(start_map_id) if start_map_id in self.map_ids else 0
        self.window = "ROI Annotator - drag ROI, S save, N/P switch, Q quit"
        self.dragging = False
        self.start: Optional[tuple[int, int]] = None
        self.current_roi: Optional[ROI] = None
        self.image = None
        self.display = None

    @property
    def map_id(self) -> str:
        return self.map_ids[self.index]

    def load_current_image(self) -> None:
        item = self.maps[self.map_id]
        path = resolve_project_path(ROOT, item["full_image"])
        image = imread_unicode(path)
        if image is None:
            raise RuntimeError(f"无法读取地图图片：{path}")
        self.image = image
        raw_roi = (
            item.get(self.roi_key)
            or item.get("door_1_roi")
            or item.get("feature_roi")
            or [0, 0, 1, 1]
        )
        self.current_roi = tuple(int(v) for v in raw_roi)  # type: ignore[assignment]
        self.redraw()

    def redraw(self) -> None:
        if self.image is None:
            return
        out = self.image.copy()
        if self.current_roi is not None:
            out = draw_roi(out, self.current_roi)
            x, y, w, h = self.current_roi
            cv2.putText(out, f"{self.map_id} {self.roi_key}: [{x}, {y}, {w}, {h}]", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(out, "Drag corridor after 1-Door | S save | N next | P prev | Q quit", (20, out.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        self.display = out
        cv2.imshow(self.window, out)

    def on_mouse(self, event, x, y, flags, param) -> None:
        if self.image is None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
            self.start = (x, y)
            self.current_roi = (x, y, 1, 1)
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging and self.start is not None:
            sx, sy = self.start
            x1, y1 = min(sx, x), min(sy, y)
            x2, y2 = max(sx, x), max(sy, y)
            self.current_roi = (x1, y1, max(1, x2 - x1), max(1, y2 - y1))
            self.redraw()
        elif event == cv2.EVENT_LBUTTONUP and self.dragging and self.start is not None:
            self.dragging = False
            sx, sy = self.start
            x1, y1 = min(sx, x), min(sy, y)
            x2, y2 = max(sx, x), max(sy, y)
            self.current_roi = (x1, y1, max(1, x2 - x1), max(1, y2 - y1))
            self.redraw()

    def save(self) -> None:
        if self.current_roi is None:
            print("当前没有 ROI，未保存")
            return
        self.maps[self.map_id][self.roi_key] = list(self.current_roi)
        save_maps_json(ROOT, self.maps)
        print(f"已保存 {self.map_id}.{self.roi_key}: {self.current_roi}")

    def next(self, delta: int) -> None:
        self.index = (self.index + delta) % len(self.map_ids)
        self.load_current_image()

    def run(self) -> None:
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window, self.on_mouse)
        self.load_current_image()
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("s"), ord("S")):
                self.save()
            elif key in (ord("n"), ord("N"), 13, 32):
                self.next(1)
            elif key in (ord("p"), ord("P"), 8):
                self.next(-1)
        cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="在完整地图上手动框选入口/进门走廊 ROI，并保存到 config/maps.json。")
    parser.add_argument("--map-id", default=None, help="从指定地图开始，例如 map_01")
    parser.add_argument("--roi-key", default="door_1_corridor_roi", help="要标注的 ROI 字段，默认 door_1_corridor_roi；可改为 door_1_roi 或 feature_roi")
    args = parser.parse_args()
    maps = load_raw_maps_json(ROOT)
    annotator = ROIAnnotator(maps, args.map_id, args.roi_key)
    annotator.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
