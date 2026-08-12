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

ROI = Tuple[int, int, int, int]


class RoiPicker:
    def __init__(self, image: np.ndarray, title: str, help_text: str) -> None:
        self.image = image
        self.title = title
        self.help_text = help_text
        self.dragging = False
        self.start: Optional[tuple[int, int]] = None
        self.roi: Optional[ROI] = None

    def _draw(self) -> None:
        out = self.image.copy()
        cv2.putText(out, self.help_text, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, "Drag mouse | Enter/S save | R reset | Esc/Q cancel", (18, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        if self.roi is not None:
            x, y, w, h = self.roi
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(out, f"ROI: [{x}, {y}, {w}, {h}]", (18, out.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)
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


def grab_fullscreen(monitor_index: int = 1) -> np.ndarray:
    with mss.mss() as sct:
        if monitor_index >= len(sct.monitors):
            monitor_index = 1
        shot = sct.grab(sct.monitors[monitor_index])
        frame = np.array(shot, dtype=np.uint8)
    return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)


def crop(image: np.ndarray, roi: ROI) -> np.ndarray:
    x, y, w, h = roi
    return image[y : y + h, x : x + w].copy()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_config(path: Path, config: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
        f.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="鼠标框选游戏地图截图区域和当前侧门特征区域，并写入 config/config.json。")
    parser.add_argument("--monitor", type=int, default=1, help="mss 显示器编号，默认 1；多屏时可尝试 2、3。")
    parser.add_argument("--config", default=str(ROOT / "config" / "config.json"), help="配置文件路径。")
    parser.add_argument("--only-screen", action="store_true", help="只标注 screen_capture_roi。")
    parser.add_argument("--only-feature", action="store_true", help="只基于当前 screen_capture_roi 标注 current_map_feature_roi。")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)

    if args.only_feature:
        screen_roi = tuple(int(v) for v in config.get("screen_capture_roi", [0, 0, 1, 1]))  # type: ignore[assignment]
        full = grab_fullscreen(args.monitor)
        map_image = crop(full, screen_roi)
    else:
        full = grab_fullscreen(args.monitor)
        picked_screen = RoiPicker(
            full,
            "Step 1 - Pick screen_capture_roi",
            "Step 1: select the whole in-game map area",
        ).pick()
        if picked_screen is None:
            print("已取消，没有写入配置。")
            return 1
        config["capture_mode"] = "fixed_screen_roi"
        config["screen_capture_roi"] = list(picked_screen)
        map_image = crop(full, picked_screen)
        print(f"screen_capture_roi = {picked_screen}")

    if not args.only_screen:
        picked_feature = RoiPicker(
            map_image,
            "Step 2 - Pick current_map_feature_roi",
            "Step 2: select 1-Door + player + nearby corridor structure",
        ).pick()
        if picked_feature is None:
            print("已取消。screen_capture_roi 已保留在内存但未写入。")
            return 1
        config["current_map_feature_roi"] = list(picked_feature)
        print(f"current_map_feature_roi = {picked_feature}")

    save_config(config_path, config)
    print(f"已写入配置：{config_path}")
    print(f"screen_capture_roi = {config.get('screen_capture_roi')}")
    print(f"current_map_feature_roi = {config.get('current_map_feature_roi')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
