from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import mss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import ensure_dir, imwrite_unicode

ROI = Tuple[int, int, int, int]


class RoiPicker:
    def __init__(self, image: np.ndarray, title: str) -> None:
        self.image = image
        self.title = title
        self.dragging = False
        self.start: Optional[tuple[int, int]] = None
        self.roi: Optional[ROI] = None

    def _draw(self) -> None:
        out = self.image.copy()
        cv2.rectangle(out, (0, 0), (out.shape[1], 82), (0, 0, 0), -1)
        cv2.putText(out, "Pick alignment/diff map capture area", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, "Drag mouse | Enter save | R reset | Esc cancel", (18, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
        if self.roi is not None:
            x, y, w, h = self.roi
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(out, f"alignment_screen_capture_roi = [{x}, {y}, {w}, {h}]", (18, out.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow(self.title, out)

    def _mouse(self, event, x, y, flags, param) -> None:
        h, w = self.image.shape[:2]
        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
            self.start = (x, y)
            self.roi = (x, y, 1, 1)
            self._draw()
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging and self.start is not None:
            sx, sy = self.start
            x1, y1 = min(sx, x), min(sy, y)
            x2, y2 = max(sx, x), max(sy, y)
            self.roi = (x1, y1, max(1, x2 - x1), max(1, y2 - y1))
            self._draw()
        elif event == cv2.EVENT_LBUTTONUP and self.dragging and self.start is not None:
            self.dragging = False
            sx, sy = self.start
            x1, y1 = min(sx, x), min(sy, y)
            x2, y2 = max(sx, x), max(sy, y)
            self.roi = (x1, y1, max(1, x2 - x1), max(1, y2 - y1))
            self._draw()

    def pick(self) -> Optional[ROI]:
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.title, self._mouse)
        self._draw()
        try:
            while True:
                key = cv2.waitKey(30) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    return None
                if key in (ord("r"), ord("R")):
                    self.roi = None
                    self._draw()
                if key in (13, 10, ord("s"), ord("S")):
                    return self.roi
        finally:
            cv2.destroyWindow(self.title)


def grab_fullscreen(monitor_index: int) -> np.ndarray:
    with mss.mss() as sct:
        if monitor_index >= len(sct.monitors):
            monitor_index = 1
        shot = sct.grab(sct.monitors[monitor_index])
        frame = np.array(shot, dtype=np.uint8)
    return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)


def main() -> int:
    parser = argparse.ArgumentParser(description="Pick and save alignment_screen_capture_roi without changing CNN recognition ROI.")
    parser.add_argument("--monitor", type=int, default=1)
    parser.add_argument("--config", default=str(ROOT / "config" / "config.json"))
    parser.add_argument("--output-image", default=str(ROOT / "assets" / "calibration_unknown" / "full_vision.png"))
    args = parser.parse_args()

    config_path = Path(args.config)
    with config_path.open("r", encoding="utf-8-sig") as f:
        config = json.load(f)

    full = grab_fullscreen(int(args.monitor))
    picked = RoiPicker(full, "Pick alignment ROI").pick()
    if picked is None:
        print("cancelled")
        return 1

    x, y, w, h = picked
    config["alignment_screen_capture_roi_key"] = "alignment_screen_capture_roi"
    config["alignment_screen_capture_roi"] = [x, y, w, h]
    config["alignment_map_roi_key"] = "alignment_map_roi"
    config["alignment_map_roi"] = [0, 0, w, h]
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
        f.write("\n")

    calibration_image = full[y : y + h, x : x + w].copy()
    output_path = Path(args.output_image)
    ensure_dir(output_path.parent)
    imwrite_unicode(output_path, calibration_image)
    print(f"alignment_screen_capture_roi = {[x, y, w, h]}")
    print(f"alignment_map_roi = {[0, 0, w, h]}")
    print(f"saved calibration image: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
