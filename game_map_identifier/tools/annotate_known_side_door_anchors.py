from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import imread_unicode


@dataclass
class MapAnchorItem:
    map_id: str
    full_image: Path
    template_image: Path | None
    seed_point: tuple[float, float]


class KnownSideDoorAnchorAnnotator:
    def __init__(self, items: list[MapAnchorItem], output_path: Path, crop_radius: int, zoom: int) -> None:
        self.items = items
        self.output_path = output_path
        self.crop_radius = crop_radius
        self.zoom = zoom
        self.index = 0
        self.window = "Known side-door anchor annotator"
        self.image: np.ndarray | None = None
        self.current_point = items[0].seed_point if items else (0.0, 0.0)
        self.view_center = self.current_point
        self.saved_data = self._load_existing()

    def _load_existing(self) -> dict:
        if not self.output_path.exists():
            return {
                "version": 1,
                "description": "Manual full-map side-door anchor points. Points are full-map image pixel coordinates.",
                "anchors": {},
            }
        with self.output_path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            data = {}
        data.setdefault("version", 1)
        data.setdefault("description", "Manual full-map side-door anchor points. Points are full-map image pixel coordinates.")
        data.setdefault("anchors", {})
        return data

    @staticmethod
    def _path_for_json(path: Path) -> str:
        resolved = path.resolve()
        try:
            return str(resolved.relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            return str(resolved)

    def _save_current(self) -> None:
        item = self.items[self.index]
        anchors = self.saved_data.setdefault("anchors", {})
        anchors[item.map_id] = {
            "point": [round(float(self.current_point[0]), 2), round(float(self.current_point[1]), 2)],
            "full_image": self._path_for_json(item.full_image),
            "template_image": None if item.template_image is None else self._path_for_json(item.template_image),
            "source": "manual_click",
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", encoding="utf-8") as f:
            json.dump(self.saved_data, f, ensure_ascii=False, indent=2)
            f.write("\n")

    def _load_item(self) -> None:
        item = self.items[self.index]
        image = imread_unicode(item.full_image)
        if image is None:
            raise RuntimeError(f"Cannot read image: {item.full_image}")
        self.image = image
        saved = self.saved_data.get("anchors", {}).get(item.map_id, {})
        point = saved.get("point") if isinstance(saved, dict) else None
        if isinstance(point, list) and len(point) == 2:
            self.current_point = (float(point[0]), float(point[1]))
        else:
            self.current_point = item.seed_point
        self.view_center = self.current_point

    def _crop_bounds(self) -> tuple[int, int, int, int]:
        assert self.image is not None
        h, w = self.image.shape[:2]
        cx, cy = self.view_center
        r = self.crop_radius
        x1 = max(0, int(round(cx - r)))
        y1 = max(0, int(round(cy - r)))
        x2 = min(w, int(round(cx + r)))
        y2 = min(h, int(round(cy + r)))
        return x1, y1, x2, y2

    def _render(self) -> np.ndarray:
        assert self.image is not None
        item = self.items[self.index]
        x1, y1, x2, y2 = self._crop_bounds()
        crop = self.image[y1:y2, x1:x2].copy()
        if crop.size == 0:
            crop = np.zeros((64, 64, 3), dtype=np.uint8)
        view = cv2.resize(crop, (crop.shape[1] * self.zoom, crop.shape[0] * self.zoom), interpolation=cv2.INTER_NEAREST)

        for gx in range(0, crop.shape[1] + 1, 10):
            full_x = x1 + gx
            color = (105, 105, 105) if full_x % 50 else (155, 155, 155)
            cv2.line(view, (gx * self.zoom, 0), (gx * self.zoom, view.shape[0]), color, 1)
        for gy in range(0, crop.shape[0] + 1, 10):
            full_y = y1 + gy
            color = (105, 105, 105) if full_y % 50 else (155, 155, 155)
            cv2.line(view, (0, gy * self.zoom), (view.shape[1], gy * self.zoom), color, 1)

        px = int(round((self.current_point[0] - x1) * self.zoom))
        py = int(round((self.current_point[1] - y1) * self.zoom))
        if 0 <= px < view.shape[1] and 0 <= py < view.shape[0]:
            cv2.drawMarker(view, (px, py), (0, 255, 255), cv2.MARKER_CROSS, 28, 2, cv2.LINE_AA)
            cv2.circle(view, (px, py), 10, (0, 255, 255), 2, cv2.LINE_AA)

        overlay = view.copy()
        cv2.rectangle(overlay, (0, 0), (view.shape[1], 86), (0, 0, 0), -1)
        view = cv2.addWeighted(overlay, 0.62, view, 0.38, 0)
        total = len(self.items)
        text1 = f"{item.map_id}  {self.index + 1}/{total}  point=({self.current_point[0]:.1f}, {self.current_point[1]:.1f})"
        text2 = "Click door icon center | S/Enter save+next | A/D or arrows prev/next | WASD pan | +/- zoom | R reset | Esc quit"
        cv2.putText(view, text1, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(view, text2, (14, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        return view

    def _mouse(self, event, x, y, _flags, _param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN or self.image is None:
            return
        x1, y1, _x2, _y2 = self._crop_bounds()
        full_x = x1 + x / max(self.zoom, 1)
        full_y = y1 + y / max(self.zoom, 1)
        h, w = self.image.shape[:2]
        full_x = max(0.0, min(float(w - 1), full_x))
        full_y = max(0.0, min(float(h - 1), full_y))
        self.current_point = (full_x, full_y)
        self.view_center = self.current_point

    def _move_index(self, delta: int) -> None:
        self.index = max(0, min(len(self.items) - 1, self.index + delta))
        self._load_item()

    def _pan(self, dx: float, dy: float) -> None:
        assert self.image is not None
        h, w = self.image.shape[:2]
        cx = max(0.0, min(float(w - 1), self.view_center[0] + dx))
        cy = max(0.0, min(float(h - 1), self.view_center[1] + dy))
        self.view_center = (cx, cy)

    def run(self) -> None:
        if not self.items:
            raise RuntimeError("No maps to annotate")
        self._load_item()
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window, self._mouse)
        try:
            while True:
                cv2.imshow(self.window, self._render())
                key = cv2.waitKey(30) & 0xFF
                if key in (255,):
                    continue
                if key in (27, ord("q"), ord("Q")):
                    break
                if key in (13, 10, ord("s"), ord("S")):
                    self._save_current()
                    if self.index < len(self.items) - 1:
                        self._move_index(1)
                    continue
                if key in (ord("d"), ord("D"), 83):
                    self._move_index(1)
                    continue
                if key in (ord("a"), ord("A"), 81):
                    self._move_index(-1)
                    continue
                if key in (ord("r"), ord("R")):
                    self.current_point = self.items[self.index].seed_point
                    self.view_center = self.current_point
                    continue
                if key in (ord("+"), ord("=")):
                    self.zoom = min(10, self.zoom + 1)
                    continue
                if key in (ord("-"), ord("_")):
                    self.zoom = max(1, self.zoom - 1)
                    continue
                step = max(5, self.crop_radius // 6)
                if key in (ord("w"), ord("W"), 82):
                    self._pan(0, -step)
                elif key in (ord("x"), ord("X")):
                    self._pan(0, step)
                elif key in (ord("z"), ord("Z")):
                    self._pan(-step, 0)
                elif key in (ord("c"), ord("C")):
                    self._pan(step, 0)
        finally:
            cv2.destroyWindow(self.window)


def load_items(manifest_path: Path) -> list[MapAnchorItem]:
    with manifest_path.open("r", encoding="utf-8-sig") as f:
        manifest = json.load(f)
    templates = manifest.get("templates", {})
    if not isinstance(templates, dict):
        raise RuntimeError(f"Invalid known-set manifest: {manifest_path}")
    items: list[MapAnchorItem] = []
    for map_id, data in sorted(templates.items()):
        if not isinstance(data, dict):
            continue
        full_image = ROOT / str(data.get("source_image", ""))
        template_value = data.get("template_image")
        template_image = ROOT / str(template_value) if template_value else None
        center = data.get("center", [0, 0])
        if not isinstance(center, list) or len(center) != 2:
            continue
        items.append(
            MapAnchorItem(
                map_id=str(map_id),
                full_image=full_image,
                template_image=template_image,
                seed_point=(float(center[0]), float(center[1])),
            )
        )
    return items


def guess_seed_point(image: np.ndarray) -> tuple[float, float]:
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (45, 80, 80), (90, 255, 255))
    # Ignore the bottom legend where the "start" sample icon lives.
    green[int(h * 0.78) :, :] = 0
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    contours, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    start_candidates: list[tuple[float, float, float]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 40 or area > 2500:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 6 or bh < 6 or bw > 90 or bh > 90:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.05 * peri, True) if peri else contour
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            cx, cy = x + bw / 2.0, y + bh / 2.0
        else:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
        extent = area / max(bw * bh, 1)
        triangle_score = 1.0 if len(approx) == 3 else 0.3 if len(approx) <= 5 else 0.0
        extent_score = max(0.0, 1.0 - abs(extent - 0.52) / 0.30)
        edge_score = 1.0 - min(cx, cy, w - cx, h - cy) / max(min(w, h), 1)
        score = 2.2 * triangle_score + extent_score + 0.3 * edge_score
        start_candidates.append((score, float(cx), float(cy)))

    if not start_candidates:
        return float(w / 2), float(h / 2)
    _score, sx, sy = max(start_candidates, key=lambda item: item[0])

    # If possible, snap the seed to the nearby white/gray door glyph rather than
    # the green start marker.
    radius = 70
    x1 = max(0, int(round(sx - radius)))
    y1 = max(0, int(round(sy - radius)))
    x2 = min(w, int(round(sx + radius)))
    y2 = min(h, int(round(sy + radius)))
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return sx, sy
    crop_hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mask = np.where((crop_hsv[:, :, 1] <= 95) & (gray >= 110), 255, 0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=1)
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    door_candidates: list[tuple[float, float, float]] = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 8 or area > 900 or bw < 3 or bh < 3 or bw > 45 or bh > 45:
            continue
        cx, cy = cents[i]
        gx, gy = x1 + float(cx), y1 + float(cy)
        dist = float(np.hypot(gx - sx, gy - sy))
        if dist < 8 or dist > 80:
            continue
        aspect = bw / max(bh, 1)
        if aspect < 0.2 or aspect > 5.0:
            continue
        density = area / max(bw * bh, 1)
        dist_score = float(np.exp(-((dist - 30.0) / 35.0) ** 2))
        direction_score = 1.0 if gy <= sy + 12 else 0.55
        score = 0.45 * density + 0.35 * dist_score + 0.20 * direction_score
        door_candidates.append((score, gx, gy))
    if door_candidates:
        _door_score, dx, dy = max(door_candidates, key=lambda item: item[0])
        return dx, dy
    return sx, sy


def map_id_from_image_path(path: Path) -> str:
    match = re.search(r"(map_\d+.*?)(?:\.[^.]+)?$", path.name, flags=re.IGNORECASE)
    if match:
        return path.stem
    return path.stem


def load_items_from_image_dir(image_dir: Path, name_contains: str) -> list[MapAnchorItem]:
    if not image_dir.exists():
        raise RuntimeError(f"Image directory does not exist: {image_dir}")
    suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    files = [
        path
        for path in sorted(image_dir.iterdir())
        if path.is_file()
        and path.suffix.lower() in suffixes
        and (not name_contains or name_contains.lower() in path.name.lower())
    ]
    items: list[MapAnchorItem] = []
    for path in files:
        image = imread_unicode(path)
        if image is None:
            continue
        items.append(
            MapAnchorItem(
                map_id=map_id_from_image_path(path),
                full_image=path,
                template_image=None,
                seed_point=guess_seed_point(image),
            )
        )
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description="Manually annotate full-map side-door anchor points for the known set.")
    parser.add_argument("--manifest", default=str(ROOT / "assets" / "icons" / "side_door_templates" / "manifest.json"))
    parser.add_argument("--image-dir", default="", help="Optional image directory. When set, images are loaded directly instead of from --manifest.")
    parser.add_argument("--name-contains", default="1st", help="Only used with --image-dir; keeps files whose names contain this text.")
    parser.add_argument("--output", default=str(ROOT / "config" / "side_door_anchors.json"))
    parser.add_argument("--crop-radius", type=int, default=90)
    parser.add_argument("--zoom", type=int, default=4)
    args = parser.parse_args()

    if args.image_dir:
        items = load_items_from_image_dir(Path(args.image_dir), str(args.name_contains))
    else:
        items = load_items(Path(args.manifest))
    annotator = KnownSideDoorAnchorAnnotator(
        items=items,
        output_path=Path(args.output),
        crop_radius=max(30, int(args.crop_radius)),
        zoom=max(1, int(args.zoom)),
    )
    annotator.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
