from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import cv2
import mss
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import ensure_dir, imwrite_unicode

ROI = tuple[int, int, int, int]


class ScreenRoiPicker:
    def __init__(self, image: np.ndarray, title: str, initial_roi: Optional[ROI] = None) -> None:
        self.image = image
        self.title = title
        self.initial_roi = initial_roi
        self.roi = initial_roi
        self.dragging = False
        self.start: Optional[tuple[int, int]] = None

    def _draw(self) -> None:
        out = self.image.copy()
        cv2.rectangle(out, (0, 0), (out.shape[1], 92), (0, 0, 0), -1)
        cv2.putText(out, "Pick ROI for game_map_localizer only", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.86, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, "Drag mouse | Enter/S save | R reset | Esc/Q cancel", (18, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
        if self.roi is not None:
            x, y, w, h = self.roi
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(out, f"map_roi = [{x}, {y}, {w}, {h}]", (18, out.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow(self.title, out)

    def _mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        h, w = self.image.shape[:2]
        x = max(0, min(w - 1, int(x)))
        y = max(0, min(h - 1, int(y)))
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
                    self.roi = self.initial_roi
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


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise RuntimeError(f"Invalid config yaml: {path}")
    return data


def save_config(path: Path, config: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Pick map_roi for the independent game_map_localizer project.")
    parser.add_argument("--monitor", type=int, default=1)
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--output-image", default=str(ROOT / "samples" / "latest_map_roi.png"))
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)
    current_roi = config.get("map_roi")
    initial_roi: Optional[ROI] = None
    if isinstance(current_roi, list) and len(current_roi) == 4:
        initial_roi = tuple(int(v) for v in current_roi)

    full = grab_fullscreen(int(args.monitor))
    picked = ScreenRoiPicker(full, "Pick map_roi - game_map_localizer only", initial_roi=initial_roi).pick()
    if picked is None:
        print("cancelled")
        return 1

    x, y, w, h = picked
    config["map_roi"] = [int(x), int(y), int(w), int(h)]
    save_config(config_path, config)

    cropped = full[y : y + h, x : x + w].copy()
    output_path = Path(args.output_image)
    ensure_dir(output_path.parent)
    imwrite_unicode(output_path, cropped)
    print(f"updated only: {config_path}")
    print(f"map_roi = {[int(x), int(y), int(w), int(h)]}")
    print(f"saved roi image: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
