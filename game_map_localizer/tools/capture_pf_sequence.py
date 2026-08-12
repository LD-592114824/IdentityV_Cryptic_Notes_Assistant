from __future__ import annotations

import argparse
import ctypes
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import mss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.roi_extractor import extract_map_roi
from src.utils import ensure_dir, imread_unicode, imwrite_unicode, load_yaml

VK_ESCAPE = 0x1B
VK_F9 = 0x78


def _pressed_once(vk: int, state: dict[int, bool]) -> bool:
    down = bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
    was_down = state.get(vk, False)
    state[vk] = down
    return down and not was_down


def _grab_screen(monitor_index: int) -> np.ndarray:
    with mss.mss() as sct:
        if monitor_index >= len(sct.monitors):
            monitor_index = 1
        shot = sct.grab(sct.monitors[monitor_index])
        frame = np.array(shot, dtype=np.uint8)
    return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)


def _next_index(output_dir: Path, map_id: str) -> int:
    max_index = 0
    for path in output_dir.glob(f"{map_id}_*.png"):
        parts = path.stem.split("_")
        if len(parts) < 4:
            continue
        try:
            max_index = max(max_index, int(parts[-1]))
        except ValueError:
            continue
    return max_index + 1


def _draw_preview(roi: np.ndarray, map_id: str, count: int, output_dir: Path) -> np.ndarray:
    preview = roi.copy()
    h, w = preview.shape[:2]
    cv2.rectangle(preview, (0, 0), (w, 72), (0, 0, 0), -1)
    cv2.putText(preview, f"PF sequence capture: {map_id}", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(preview, f"F9 save | Esc quit | saved={count}", (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(preview, str(output_dir), (14, max(24, h - 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 220, 255), 1, cv2.LINE_AA)
    return preview


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture a continuous ROI sequence for particle-filter localization tests.")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--map-id", required=True, help="Example: map_05_2nd")
    parser.add_argument("--monitor", type=int, default=1)
    parser.add_argument("--output-dir", default=str(ROOT / "samples" / "pf_sequence"))
    parser.add_argument("--preview", action="store_true", help="Show a small live preview window.")
    parser.add_argument("--save-full", action="store_true", help="Also save the full screenshot next to each ROI.")
    parser.add_argument("--poll-ms", type=int, default=60)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    map_id = str(args.map_id)
    output_dir = ensure_dir(Path(args.output_dir) / map_id)
    full_dir = ensure_dir(output_dir / "full") if args.save_full else None
    index = _next_index(output_dir, map_id)
    saved_count = 0
    key_state: dict[int, bool] = {}

    print("Particle-filter ROI sequence capture")
    print(f"map_id: {map_id}")
    print(f"output: {output_dir}")
    print("F9: save current ROI")
    print("Esc: quit")
    print("If the game runs as administrator, run this PowerShell/Python as administrator too.")

    title = "PF ROI Capture"
    if args.preview:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)

    try:
        while True:
            frame = _grab_screen(int(args.monitor))
            roi, roi_rect = extract_map_roi(frame, cfg)

            if args.preview:
                cv2.imshow(title, _draw_preview(roi, map_id, saved_count, output_dir))
                cv2.waitKey(1)

            if _pressed_once(VK_F9, key_state):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                roi_name = f"{map_id}_{stamp}_{index:04d}.png"
                roi_path = output_dir / roi_name
                imwrite_unicode(roi_path, roi)
                if full_dir is not None:
                    imwrite_unicode(full_dir / roi_name, frame)
                print(f"saved #{index}: {roi_path} roi_rect={list(roi_rect)}")
                index += 1
                saved_count += 1

            if _pressed_once(VK_ESCAPE, key_state):
                print("quit")
                return 0

            time.sleep(max(10, int(args.poll_ms)) / 1000.0)
    finally:
        if args.preview:
            cv2.destroyWindow(title)


if __name__ == "__main__":
    raise SystemExit(main())
