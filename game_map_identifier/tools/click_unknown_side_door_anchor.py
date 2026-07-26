from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import imread_unicode


class UnknownAnchorClicker:
    def __init__(self, image_path: Path, map_id: str, output_path: Path, zoom: int) -> None:
        self.image_path = image_path
        self.map_id = map_id
        self.output_path = output_path
        self.zoom = max(1, int(zoom))
        self.window = "Click unknown side-door anchor"
        self.image = imread_unicode(image_path)
        if self.image is None:
            raise RuntimeError(f"Cannot read image: {image_path}")
        h, w = self.image.shape[:2]
        self.point: tuple[float, float] = (w / 2.0, h / 2.0)
        self.saved_data = self._load_existing()
        saved = self.saved_data.get("clicks", {}).get(self._click_key(), {})
        if isinstance(saved, dict):
            point = saved.get("point")
            if isinstance(point, list) and len(point) == 2:
                self.point = (float(point[0]), float(point[1]))

    def _click_key(self) -> str:
        return f"{self.map_id}|{self.image_path.name}"

    def _load_existing(self) -> dict:
        if not self.output_path.exists():
            return {
                "version": 1,
                "description": "Manual side-door anchor clicks in unknown/game screenshot ROI images.",
                "clicks": {},
            }
        with self.output_path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            data = {}
        data.setdefault("version", 1)
        data.setdefault("description", "Manual side-door anchor clicks in unknown/game screenshot ROI images.")
        data.setdefault("clicks", {})
        return data

    @staticmethod
    def _path_for_json(path: Path) -> str:
        resolved = path.resolve()
        try:
            return str(resolved.relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            return str(resolved)

    def save(self) -> None:
        clicks = self.saved_data.setdefault("clicks", {})
        clicks[self._click_key()] = {
            "map_id": self.map_id,
            "image": self._path_for_json(self.image_path),
            "point": [round(float(self.point[0]), 2), round(float(self.point[1]), 2)],
            "source": "manual_click",
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", encoding="utf-8") as f:
            json.dump(self.saved_data, f, ensure_ascii=False, indent=2)
            f.write("\n")

    def render(self) -> np.ndarray:
        view = cv2.resize(
            self.image,
            (self.image.shape[1] * self.zoom, self.image.shape[0] * self.zoom),
            interpolation=cv2.INTER_NEAREST if self.zoom >= 2 else cv2.INTER_AREA,
        )
        px = int(round(self.point[0] * self.zoom))
        py = int(round(self.point[1] * self.zoom))
        cv2.drawMarker(view, (px, py), (0, 255, 255), cv2.MARKER_CROSS, 28, 2, cv2.LINE_AA)
        cv2.circle(view, (px, py), 10, (0, 255, 255), 2, cv2.LINE_AA)
        overlay = view.copy()
        cv2.rectangle(overlay, (0, 0), (view.shape[1], 78), (0, 0, 0), -1)
        view = cv2.addWeighted(overlay, 0.62, view, 0.38, 0)
        cv2.putText(
            view,
            f"{self.map_id}  point=({self.point[0]:.1f}, {self.point[1]:.1f})",
            (14, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            view,
            "Click side-door icon center | S/Enter save | +/- zoom | Esc quit",
            (14, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return view

    def mouse(self, event, x, y, _flags, _param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        h, w = self.image.shape[:2]
        self.point = (
            max(0.0, min(float(w - 1), x / max(self.zoom, 1))),
            max(0.0, min(float(h - 1), y / max(self.zoom, 1))),
        )

    def run(self) -> None:
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window, self.mouse)
        try:
            while True:
                cv2.imshow(self.window, self.render())
                key = cv2.waitKey(30) & 0xFF
                if key in (255,):
                    continue
                if key in (27, ord("q"), ord("Q")):
                    break
                if key in (13, 10, ord("s"), ord("S")):
                    self.save()
                    print(f"saved {self._click_key()} point={self.point}")
                    break
                if key in (ord("+"), ord("=")):
                    self.zoom = min(8, self.zoom + 1)
                elif key in (ord("-"), ord("_")):
                    self.zoom = max(1, self.zoom - 1)
        finally:
            cv2.destroyWindow(self.window)


def main() -> int:
    parser = argparse.ArgumentParser(description="Click the side-door anchor in an unknown/game screenshot ROI.")
    parser.add_argument("--image", required=True, help="Unknown/game screenshot ROI image path.")
    parser.add_argument("--map-id", required=True, help="Map id, for example map_01_1st.")
    parser.add_argument("--output", default=str(ROOT / "config" / "unknown_side_door_clicks.json"))
    parser.add_argument("--zoom", type=int, default=1)
    args = parser.parse_args()

    clicker = UnknownAnchorClicker(
        image_path=Path(args.image),
        map_id=str(args.map_id),
        output_path=Path(args.output),
        zoom=int(args.zoom),
    )
    clicker.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
