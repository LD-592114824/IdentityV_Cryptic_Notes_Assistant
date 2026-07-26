from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.alignment import load_known_anchor, load_scale_config
from src.capture import capture_fixed_roi
from src.config import roi_from_app
from src.utils import ensure_dir, imread_unicode, imwrite_unicode, timestamp


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise RuntimeError(f"Invalid JSON object: {path}")
    return data


def path_from_saved(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return ROOT / path


def load_unknown_anchor(clicks_path: Path, map_id: str, image_path: Path) -> tuple[float, float]:
    data = read_json(clicks_path)
    clicks = data.get("clicks", {})
    if not isinstance(clicks, Mapping):
        raise RuntimeError(f"Missing clicks in {clicks_path}")
    key = f"{map_id}|{image_path.name}"
    item = clicks.get(key)
    if not isinstance(item, Mapping):
        candidates = [
            value
            for value in clicks.values()
            if isinstance(value, Mapping)
            and value.get("map_id") == map_id
            and Path(str(value.get("image", ""))).name == image_path.name
        ]
        if candidates:
            item = candidates[-1]
    if not isinstance(item, Mapping):
        raise RuntimeError(f"Missing unknown side-door click: {key}")
    point = item.get("point")
    if not isinstance(point, list) or len(point) != 2:
        raise RuntimeError(f"Invalid unknown side-door point: {key}")
    return float(point[0]), float(point[1])


def fit_with_title(image: np.ndarray, title: str, size: tuple[int, int]) -> np.ndarray:
    target_w, target_h = size
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    body_h = max(1, target_h - 34)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h, w = image.shape[:2]
    scale = min(target_w / max(1, w), body_h / max(1, h))
    resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    x = (target_w - resized.shape[1]) // 2
    y = 34 + (body_h - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    cv2.rectangle(canvas, (0, 0), (target_w, 34), (18, 24, 32), -1)
    cv2.putText(canvas, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


class PlayerMarkerDebugger:
    def __init__(
        self,
        map_id: str,
        unknown_image_path: Path,
        known_anchor: tuple[float, float],
        unknown_anchor: tuple[float, float],
        scale: float,
        extra_offset: tuple[float, float],
        full_map: np.ndarray,
        app_config: dict[str, Any],
        output_dir: Path,
    ) -> None:
        self.map_id = map_id
        self.unknown_image_path = unknown_image_path
        self.known_anchor = known_anchor
        self.unknown_anchor = unknown_anchor
        self.scale = scale
        self.extra_offset = extra_offset
        self.full_map = full_map
        self.app_config = app_config
        self.output_dir = output_dir
        self.window = "Debug player marker locator"
        self.unknown = self._load_unknown_image()
        self.selected_point: Optional[tuple[float, float]] = None
        self.candidates: list[dict[str, Any]] = []
        self.click_scale = 1.0
        self.click_offset = (0, 0)
        self.view_size = (900, 620)

    def _load_unknown_image(self) -> np.ndarray:
        image = imread_unicode(self.unknown_image_path)
        if image is None:
            raise RuntimeError(f"Cannot read unknown image: {self.unknown_image_path}")
        return image

    def refresh_from_screen(self) -> None:
        capture_key = str(self.app_config.get("alignment_screen_capture_roi_key", "alignment_screen_capture_roi"))
        map_roi_key = str(self.app_config.get("alignment_map_roi_key", "alignment_map_roi"))
        capture = capture_fixed_roi(self.app_config, capture_key, message="alignment capture")
        x, y, w, h = roi_from_app(self.app_config, map_roi_key)
        self.unknown = capture.image[y : y + h, x : x + w].copy()

    def trackbar(self, name: str) -> int:
        return int(cv2.getTrackbarPos(name, self.window))

    def ensure_trackbars(self) -> None:
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window, 1400, 760)
        defaults = {
            "H min": 15,
            "H max": 45,
            "S min": 80,
            "S max": 255,
            "V min": 80,
            "V max": 255,
            "Min area": 40,
            "Max area": 400,
            "Morph": 1,
        }
        for name, value in defaults.items():
            max_value = 179 if name.startswith("H") else 255
            if name in {"Min area", "Max area"}:
                max_value = 5000
            if name == "Morph":
                max_value = 8
            cv2.createTrackbar(name, self.window, value, max_value, lambda _v: None)

    def find_candidates(self) -> tuple[np.ndarray, np.ndarray]:
        hsv = cv2.cvtColor(self.unknown, cv2.COLOR_BGR2HSV)
        lower = np.array([self.trackbar("H min"), self.trackbar("S min"), self.trackbar("V min")], dtype=np.uint8)
        upper = np.array([self.trackbar("H max"), self.trackbar("S max"), self.trackbar("V max")], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        morph = self.trackbar("Morph")
        if morph > 0:
            k = 2 * morph + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        min_area = float(self.trackbar("Min area"))
        max_area = float(max(self.trackbar("Max area"), min_area + 1))
        contours, _hier = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        self.candidates = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w <= 0 or h <= 0:
                continue
            ratio = w / h
            if ratio < 0.25 or ratio > 4.0:
                continue
            moments = cv2.moments(contour)
            if abs(moments["m00"]) < 1e-6:
                cx, cy = x + w / 2.0, y + h / 2.0
            else:
                cx = moments["m10"] / moments["m00"]
                cy = moments["m01"] / moments["m00"]
            self.candidates.append({"point": (float(cx), float(cy)), "rect": (x, y, w, h), "area": area})
        self.candidates.sort(key=lambda item: float(item["area"]), reverse=True)
        return mask, self.draw_unknown(mask)

    def unknown_to_template(self, point: tuple[float, float]) -> tuple[float, float]:
        return (
            self.known_anchor[0] + (point[0] - self.unknown_anchor[0]) * self.scale,
            self.known_anchor[1] + (point[1] - self.unknown_anchor[1]) * self.scale,
        )

    def draw_unknown(self, mask: np.ndarray) -> np.ndarray:
        out = self.unknown.copy()
        for idx, item in enumerate(self.candidates[:12], 1):
            x, y, w, h = item["rect"]
            cx, cy = item["point"]
            color = (0, 255, 0) if idx == 1 else (0, 200, 255)
            cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
            cv2.circle(out, (int(round(cx)), int(round(cy))), 5, color, -1, cv2.LINE_AA)
            cv2.putText(out, str(idx), (x, max(18, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        if self.selected_point is not None:
            sx, sy = self.selected_point
            cv2.drawMarker(out, (int(round(sx)), int(round(sy))), (0, 0, 255), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
        return out

    def draw_template(self) -> np.ndarray:
        out = self.full_map.copy()
        if self.candidates:
            px, py = self.candidates[0]["point"]
            tx, ty = self.unknown_to_template((px, py))
            cv2.circle(out, (int(round(tx)), int(round(ty))), 10, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.putText(out, "auto", (int(round(tx)) + 12, int(round(ty)) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        if self.selected_point is not None:
            tx, ty = self.unknown_to_template(self.selected_point)
            cv2.circle(out, (int(round(tx)), int(round(ty))), 11, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(out, "selected", (int(round(tx)) + 12, int(round(ty)) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        return out

    def render(self) -> np.ndarray:
        mask, unknown_vis = self.find_candidates()
        template_vis = self.draw_template()
        left = fit_with_title(unknown_vis, "unknown screenshot candidates", self.view_size)
        right = fit_with_title(template_vis, f"{self.map_id} template mapped point", self.view_size)
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        mask_tile = fit_with_title(mask_bgr, "HSV mask", (420, 310))
        info = np.zeros((310, 420, 3), dtype=np.uint8)
        lines = [
            f"map={self.map_id}",
            f"scale={self.scale:.4f} offset ignored for anchor lock",
            f"known_anchor=({self.known_anchor[0]:.1f},{self.known_anchor[1]:.1f})",
            f"unknown_anchor=({self.unknown_anchor[0]:.1f},{self.unknown_anchor[1]:.1f})",
            "Click unknown panel to select point",
            "R realtime capture | P save preview | Q/Esc quit",
        ]
        if self.candidates:
            px, py = self.candidates[0]["point"]
            tx, ty = self.unknown_to_template((px, py))
            lines.append(f"auto unknown=({px:.1f},{py:.1f})")
            lines.append(f"auto template=({tx:.1f},{ty:.1f})")
        if self.selected_point is not None:
            tx, ty = self.unknown_to_template(self.selected_point)
            lines.append(f"selected template=({tx:.1f},{ty:.1f})")
        for idx, line in enumerate(lines):
            cv2.putText(info, line, (12, 28 + idx * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        side = np.vstack([mask_tile, info])
        return np.hstack([left, right, side])

    def on_mouse(self, event, x, y, flags, param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        panel_w, panel_h = self.view_size
        if not (0 <= x < panel_w and 34 <= y < panel_h):
            return
        body_h = panel_h - 34
        h, w = self.unknown.shape[:2]
        scale = min(panel_w / max(1, w), body_h / max(1, h))
        disp_w, disp_h = int(w * scale), int(h * scale)
        ox = (panel_w - disp_w) // 2
        oy = 34 + (body_h - disp_h) // 2
        if x < ox or y < oy or x >= ox + disp_w or y >= oy + disp_h:
            return
        self.selected_point = ((x - ox) / scale, (y - oy) / scale)

    def save_preview(self) -> Path:
        ensure_dir(self.output_dir)
        path = self.output_dir / f"player_marker_{self.map_id}_{timestamp()}.png"
        imwrite_unicode(path, self.render())
        return path

    def run(self) -> None:
        self.ensure_trackbars()
        cv2.setMouseCallback(self.window, self.on_mouse)
        while True:
            cv2.imshow(self.window, self.render())
            key = cv2.waitKey(40) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("r"), ord("R")):
                self.refresh_from_screen()
            elif key in (ord("p"), ord("P")):
                print(f"saved preview to {self.save_preview()}")
            elif key in (ord("c"), ord("C")):
                self.selected_point = None
        cv2.destroyWindow(self.window)


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune HSV detection for player marker and map it to the known first-floor template.")
    parser.add_argument("--map-id", default="map_08_1st")
    parser.add_argument("--image", default=str(ROOT / "assets" / "calibration_unknown" / "full_vision.png"))
    parser.add_argument("--config", default=str(ROOT / "config" / "config.json"))
    parser.add_argument("--known-anchors", default=str(ROOT / "config" / "side_door_anchors_1st.json"))
    parser.add_argument("--unknown-clicks", default=str(ROOT / "config" / "unknown_side_door_clicks.json"))
    parser.add_argument("--scales", default=str(ROOT / "config" / "screenshot_scale_calibration.json"))
    parser.add_argument("--output-dir", default=str(ROOT / "assets" / "debug" / "player_marker"))
    args = parser.parse_args()

    map_id = str(args.map_id)
    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = ROOT / image_path
    app_config = read_json(Path(args.config))
    known_anchor, full_map_path = load_known_anchor(ROOT, Path(args.known_anchors), map_id)
    unknown_anchor = load_unknown_anchor(Path(args.unknown_clicks), map_id, image_path)
    scale, extra_offset = load_scale_config(Path(args.scales), map_id, float(app_config.get("alignment_default_scale", 1.0)))
    full_map = imread_unicode(full_map_path)
    if full_map is None:
        raise RuntimeError(f"Cannot read full map: {full_map_path}")
    debugger = PlayerMarkerDebugger(
        map_id=map_id,
        unknown_image_path=image_path,
        known_anchor=known_anchor,
        unknown_anchor=unknown_anchor,
        scale=scale,
        extra_offset=extra_offset,
        full_map=full_map,
        app_config=app_config,
        output_dir=Path(args.output_dir),
    )
    debugger.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
