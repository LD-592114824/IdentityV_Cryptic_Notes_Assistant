from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np


PANEL_WIDTH = 720
MIN_ZOOM = 1.0
MAX_ZOOM = 24.0

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.capture import capture_fixed_roi
from src.config import load_project_config, roi_from_app
from src.utils import crop_roi, ensure_dir, imread_unicode, imwrite_unicode, timestamp


class PointPairCalibrator:
    def __init__(
        self,
        unknown: np.ndarray,
        template: np.ndarray,
        map_id: str,
        window_title: str = "",
        *,
        unknown_points: Optional[list[tuple[float, float]]] = None,
        template_points: Optional[list[tuple[float, float]]] = None,
        regions: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        self.unknown = unknown
        self.template = template
        self.map_id = map_id
        self.window = window_title or "ROI to template affine calibrator"
        self.unknown_points = list(unknown_points or [])
        self.template_points = list(template_points or [])
        self.selected_panel = "unknown"
        self.view_h = 760
        self.left_rect: tuple[int, int, int, int] = (0, 0, 1, 1)
        self.right_rect: tuple[int, int, int, int] = (0, 0, 1, 1)
        self.preview_matrix: Optional[np.ndarray] = None
        self.zoom = {"unknown": 1.0, "template": 1.0}
        self.center = {
            "unknown": [self.unknown.shape[1] / 2.0, self.unknown.shape[0] / 2.0],
            "template": [self.template.shape[1] / 2.0, self.template.shape[0] / 2.0],
        }
        self.display_crops = {
            "unknown": (0.0, 0.0, float(self.unknown.shape[1]), float(self.unknown.shape[0])),
            "template": (0.0, 0.0, float(self.template.shape[1]), float(self.template.shape[0])),
        }
        self.hover: Optional[tuple[int, int, str]] = None
        self.pan_start: Optional[tuple[int, int, str, float, float]] = None
        self.region_drag_start: Optional[tuple[int, int]] = None
        self.region_drag_end: Optional[tuple[int, int]] = None
        self.freehand_region_points: list[tuple[float, float]] = []
        self.regions: list[dict[str, Any]] = []
        for region in regions or []:
            rect = region.get("template_rect") if isinstance(region, dict) else None
            if isinstance(rect, list) and len(rect) == 4 and all(isinstance(value, (int, float)) for value in rect):
                self.regions.append({"template_rect": [float(value) for value in rect]})
                continue
            polygon = region.get("template_polygon") if isinstance(region, dict) else None
            if (
                isinstance(polygon, list)
                and len(polygon) >= 3
                and all(isinstance(point, list) and len(point) >= 2 for point in polygon)
            ):
                self.regions.append(
                    {
                        "template_polygon": [
                            [float(point[0]), float(point[1])]
                            for point in polygon
                            if isinstance(point[0], (int, float)) and isinstance(point[1], (int, float))
                        ]
                    }
                )

    def _fit(self, image: np.ndarray, target_w: int, target_h: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        if image.ndim == 2:
            src = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            src = image
        h, w = src.shape[:2]
        scale = min(target_w / max(w, 1), target_h / max(h, 1))
        resized = cv2.resize(src, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        x = (target_w - resized.shape[1]) // 2
        y = (target_h - resized.shape[0]) // 2
        canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        return canvas, (x, y, resized.shape[1], resized.shape[0])

    def _view_crop(self, panel: str) -> tuple[float, float, float, float]:
        image = self.unknown if panel == "unknown" else self.template
        height, width = image.shape[:2]
        zoom = self.zoom[panel]
        view_w = width / zoom
        view_h = height / zoom
        center_x, center_y = self.center[panel]
        center_x = max(view_w / 2.0, min(width - view_w / 2.0, center_x))
        center_y = max(view_h / 2.0, min(height - view_h / 2.0, center_y))
        self.center[panel] = [center_x, center_y]
        return center_x - view_w / 2.0, center_y - view_h / 2.0, view_w, view_h

    def _render_panel(self, panel: str, target_w: int, target_h: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        image = self.unknown if panel == "unknown" else self.template
        x, y, width, height = self._view_crop(panel)
        x0 = max(0, int(np.floor(x)))
        y0 = max(0, int(np.floor(y)))
        x1 = min(image.shape[1], int(np.ceil(x + width)))
        y1 = min(image.shape[0], int(np.ceil(y + height)))
        self.display_crops[panel] = (float(x0), float(y0), float(x1 - x0), float(y1 - y0))
        return self._fit(image[y0:y1, x0:x1], target_w, target_h)

    def _point_to_view(self, point: tuple[float, float], panel: str) -> Optional[tuple[int, int]]:
        rect = self.left_rect if panel == "unknown" else self.right_rect
        rx, ry, rw, rh = rect
        x, y, width, height = self.display_crops[panel]
        px, py = point
        if px < x or py < y or px > x + width or py > y + height:
            return None
        panel_offset = 0 if panel == "unknown" else PANEL_WIDTH
        return (
            int(round(panel_offset + rx + (px - x) * rw / max(width, 1e-9))),
            int(round(ry + (py - y) * rh / max(height, 1e-9))),
        )

    def _draw_points(self, image: np.ndarray, panel: str, points: list[tuple[float, float]], color: tuple[int, int, int]) -> None:
        for idx, (px, py) in enumerate(points, 1):
            position = self._point_to_view((px, py), panel)
            if position is None:
                continue
            vx, vy = position
            cv2.circle(image, (vx, vy), 6, color, -1, cv2.LINE_AA)
            cv2.putText(image, str(idx), (vx + 8, vy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)

    def _region_indices(self, region: dict[str, Any]) -> list[int]:
        rect = region.get("template_rect")
        polygon = region.get("template_polygon")
        count = min(len(self.unknown_points), len(self.template_points))
        if isinstance(rect, list) and len(rect) == 4:
            x, y, width, height = (float(value) for value in rect)
            return [
                index
                for index, point in enumerate(self.unknown_points[:count])
                if x <= point[0] <= x + width and y <= point[1] <= y + height
            ]
        if not isinstance(polygon, list) or len(polygon) < 3:
            return []
        try:
            contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
        except (TypeError, ValueError):
            return []
        return [
            index
            for index, point in enumerate(self.unknown_points[:count])
            if cv2.pointPolygonTest(contour, point, False) >= 0
        ]

    def _draw_regions(self, image: np.ndarray) -> None:
        colors = ((255, 255, 0), (255, 0, 255), (0, 165, 255), (0, 255, 128))
        for index, region in enumerate(self.regions, 1):
            rect = region.get("template_rect")
            color = colors[(index - 1) % len(colors)]
            top_left: Optional[tuple[int, int]] = None
            if isinstance(rect, list) and len(rect) == 4:
                x, y, width, height = (float(value) for value in rect)
                top_left = self._point_to_view((x, y), "unknown")
                bottom_right = self._point_to_view((x + width, y + height), "unknown")
                if top_left is None or bottom_right is None:
                    continue
                cv2.rectangle(image, top_left, bottom_right, color, 2, cv2.LINE_AA)
            else:
                polygon = region.get("template_polygon")
                if not isinstance(polygon, list) or len(polygon) < 3:
                    continue
                displayed = [self._point_to_view((float(point[0]), float(point[1])), "unknown") for point in polygon]
                if any(point is None for point in displayed):
                    continue
                contour = np.asarray(displayed, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(image, [contour], True, color, 2, cv2.LINE_AA)
                top_left = tuple(contour.reshape(-1, 2)[np.argmin(contour.reshape(-1, 2)[:, 1])])
                top_left = (int(top_left[0]), int(top_left[1]))
            cv2.putText(
                image,
                f"R{index} ({len(self._region_indices(region))})",
                (top_left[0] + 5, max(18, top_left[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                color,
                2,
                cv2.LINE_AA,
            )
        if self.region_drag_start is not None and self.region_drag_end is not None:
            cv2.rectangle(image, self.region_drag_start, self.region_drag_end, (0, 255, 255), 1, cv2.LINE_AA)
        if self.freehand_region_points:
            displayed = [self._point_to_view(point, "unknown") for point in self.freehand_region_points]
            displayed = [point for point in displayed if point is not None]
            if len(displayed) >= 2:
                cv2.polylines(image, [np.asarray(displayed, dtype=np.int32).reshape(-1, 1, 2)], False, (0, 255, 255), 1, cv2.LINE_AA)

    def render(self) -> np.ndarray:
        panel_w = PANEL_WIDTH
        panel_h = self.view_h - 96
        left, self.left_rect = self._render_panel("unknown", panel_w, panel_h)
        right, self.right_rect = self._render_panel("template", panel_w, panel_h)
        out = np.zeros((self.view_h, panel_w * 2, 3), dtype=np.uint8)
        out[:panel_h, :panel_w] = left
        out[:panel_h, panel_w:] = right
        self._draw_points(out, "unknown", self.unknown_points, (0, 255, 255))
        self._draw_points(out, "template", self.template_points, (0, 255, 0))
        self._draw_regions(out)
        if self.hover is not None:
            hx, hy, panel = self.hover
            if hy < panel_h:
                color = (0, 255, 255) if panel == "unknown" else (0, 255, 0)
                cv2.line(out, (hx - 16, hy), (hx + 16, hy), color, 1, cv2.LINE_AA)
                cv2.line(out, (hx, hy - 16), (hx, hy + 16), color, 1, cv2.LINE_AA)
        footer_y = panel_h
        cv2.rectangle(out, (0, footer_y), (out.shape[1], out.shape[0]), (0, 0, 0), -1)
        cv2.putText(out, f"map={self.map_id}  pairs={min(len(self.unknown_points), len(self.template_points))}  regions={len(self.regions)}  active={self.selected_panel}  zoom L={self.zoom['unknown']:.2f}x R={self.zoom['template']:.2f}x", (16, footer_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, "Left click add | Ctrl+left delete pair | Shift+right drag rectangle | Shift+left drag polygon | R remove region | X cancel polygon | Wheel zoom | Right drag pan | Z undo | C clear | Enter save", (16, footer_y + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        if self.preview_matrix is not None:
            cv2.putText(out, "affine ready", (16, footer_y + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 0), 1, cv2.LINE_AA)
        else:
            cv2.putText(out, "need at least 3 point pairs", (16, footer_y + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.line(out, (panel_w, 0), (panel_w, panel_h), (90, 90, 90), 1)
        return out

    def _view_to_image(self, x: int, y: int, panel: str) -> Optional[tuple[float, float]]:
        panel_w = PANEL_WIDTH
        if panel == "unknown":
            rx, ry, rw, rh = self.left_rect
            local_x = x
        else:
            rx, ry, rw, rh = self.right_rect
            local_x = x - panel_w
        crop_x, crop_y, crop_w, crop_h = self.display_crops[panel]
        if local_x < rx or y < ry or local_x >= rx + rw or y >= ry + rh:
            return None
        return (
            float(crop_x + (local_x - rx) * crop_w / max(rw, 1)),
            float(crop_y + (y - ry) * crop_h / max(rh, 1)),
        )

    def _set_zoom(self, panel: str, value: float, anchor: Optional[tuple[int, int]] = None) -> None:
        before = self._view_to_image(anchor[0], anchor[1], panel) if anchor is not None else None
        self.zoom[panel] = max(MIN_ZOOM, min(MAX_ZOOM, value))
        self._view_crop(panel)
        rendered, rect = self._render_panel(panel, PANEL_WIDTH, self.view_h - 96)
        del rendered
        if panel == "unknown":
            self.left_rect = rect
        else:
            self.right_rect = rect
        if before is not None and anchor is not None:
            after = self._view_to_image(anchor[0], anchor[1], panel)
            if after is not None:
                self.center[panel][0] += before[0] - after[0]
                self.center[panel][1] += before[1] - after[1]
                self._view_crop(panel)
                rendered, rect = self._render_panel(panel, PANEL_WIDTH, self.view_h - 96)
                del rendered
                if panel == "unknown":
                    self.left_rect = rect
                else:
                    self.right_rect = rect

    def _reset_view(self, panel: str) -> None:
        image = self.unknown if panel == "unknown" else self.template
        self.zoom[panel] = 1.0
        self.center[panel] = [image.shape[1] / 2.0, image.shape[0] / 2.0]

    def on_mouse(self, event, x, y, flags, param) -> None:
        panel = "unknown" if x < PANEL_WIDTH else "template"
        self.hover = (x, y, panel)
        if event == cv2.EVENT_MOUSEWHEEL:
            factor = 1.35 if flags > 0 else 1.0 / 1.35
            self._set_zoom(panel, self.zoom[panel] * factor, (x, y))
            self.selected_panel = panel
            return
        if event == cv2.EVENT_LBUTTONDOWN and panel == "unknown" and flags & cv2.EVENT_FLAG_SHIFTKEY:
            point = self._view_to_image(x, y, "unknown")
            if point is not None:
                self.freehand_region_points = [point]
            self.selected_panel = "unknown"
            return
        if event == cv2.EVENT_MOUSEMOVE and self.freehand_region_points:
            point = self._view_to_image(x, y, "unknown")
            if point is not None:
                last = self.freehand_region_points[-1]
                if np.hypot(point[0] - last[0], point[1] - last[1]) >= 2.0:
                    self.freehand_region_points.append(point)
            return
        if event == cv2.EVENT_LBUTTONUP and self.freehand_region_points:
            points = self.freehand_region_points
            self.freehand_region_points = []
            if len(points) >= 3:
                contour = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
                perimeter = cv2.arcLength(contour, True)
                simplified = cv2.approxPolyDP(contour, max(1.5, perimeter * 0.004), True).reshape(-1, 2)
                if len(simplified) >= 3 and abs(cv2.contourArea(simplified.reshape(-1, 1, 2))) >= 144.0:
                    self.regions.append({"template_polygon": [[float(px), float(py)] for px, py in simplified]})
            return
        if event == cv2.EVENT_RBUTTONDOWN and panel == "unknown" and flags & cv2.EVENT_FLAG_SHIFTKEY:
            self.region_drag_start = (x, y)
            self.region_drag_end = (x, y)
            self.selected_panel = "unknown"
            return
        if event == cv2.EVENT_RBUTTONDOWN:
            center_x, center_y = self.center[panel]
            self.pan_start = (x, y, panel, center_x, center_y)
            self.selected_panel = panel
            return
        if event == cv2.EVENT_MOUSEMOVE and self.region_drag_start is not None:
            self.region_drag_end = (x, y)
            return
        if event == cv2.EVENT_MOUSEMOVE and self.pan_start is not None:
            start_x, start_y, drag_panel, center_x, center_y = self.pan_start
            if panel == drag_panel:
                rect = self.left_rect if panel == "unknown" else self.right_rect
                _rx, _ry, rw, rh = rect
                _cx, _cy, crop_w, crop_h = self.display_crops[panel]
                self.center[panel] = [
                    center_x - (x - start_x) * crop_w / max(rw, 1),
                    center_y - (y - start_y) * crop_h / max(rh, 1),
                ]
                self._view_crop(panel)
            return
        if event == cv2.EVENT_RBUTTONUP and self.region_drag_start is not None:
            start = self._view_to_image(*self.region_drag_start, "unknown")
            end = self._view_to_image(x, y, "unknown")
            self.region_drag_start = None
            self.region_drag_end = None
            if start is not None and end is not None:
                x0, x1 = sorted((start[0], end[0]))
                y0, y1 = sorted((start[1], end[1]))
                if x1 - x0 >= 12 and y1 - y0 >= 12:
                    self.regions.append({"template_rect": [x0, y0, x1 - x0, y1 - y0]})
            return
        if event == cv2.EVENT_RBUTTONUP:
            self.pan_start = None
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        point = self._view_to_image(x, y, panel)
        if point is None:
            return
        if flags & cv2.EVENT_FLAG_CTRLKEY:
            self.delete_pair_at(x, y, panel)
            return
        if panel == "unknown":
            self.unknown_points.append(point)
            self.selected_panel = "template"
        else:
            self.template_points.append(point)
            self.selected_panel = "unknown"
        self.update_preview_matrix()

    def delete_pair_at(self, x: int, y: int, panel: str) -> bool:
        """Remove the nearest matched pair when Ctrl+left-click hits a displayed marker."""
        points = self.unknown_points if panel == "unknown" else self.template_points
        best: tuple[float, int] | None = None
        for index, point in enumerate(points):
            displayed = self._point_to_view(point, panel)
            if displayed is None:
                continue
            distance = float(np.hypot(displayed[0] - x, displayed[1] - y))
            if distance <= 18.0 and (best is None or distance < best[0]):
                best = (distance, index)
        if best is None:
            return False
        index = best[1]
        matched_count = min(len(self.unknown_points), len(self.template_points))
        if index < matched_count:
            del self.unknown_points[index]
            del self.template_points[index]
        elif panel == "unknown":
            del self.unknown_points[index]
        else:
            del self.template_points[index]
        self.selected_panel = panel
        self.update_preview_matrix()
        return True

    def update_preview_matrix(self) -> None:
        if min(len(self.unknown_points), len(self.template_points)) < 3:
            self.preview_matrix = None
            return
        src = np.array(self.unknown_points[: len(self.template_points)], dtype=np.float32)
        dst = np.array(self.template_points[: len(self.unknown_points)], dtype=np.float32)
        count = min(len(src), len(dst))
        src = src[:count]
        dst = dst[:count]
        if count == 3:
            self.preview_matrix = cv2.getAffineTransform(src, dst)
        else:
            matrix, _inliers = cv2.estimateAffine2D(src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2), method=cv2.RANSAC, ransacReprojThreshold=4.0)
            self.preview_matrix = matrix

    def undo(self) -> None:
        if len(self.unknown_points) > len(self.template_points):
            self.unknown_points.pop()
            self.selected_panel = "unknown"
        elif self.template_points:
            self.template_points.pop()
            self.selected_panel = "template"
        elif self.unknown_points:
            self.unknown_points.pop()
            self.selected_panel = "unknown"
        self.update_preview_matrix()

    def clear(self) -> None:
        self.unknown_points.clear()
        self.template_points.clear()
        self.selected_panel = "unknown"
        self.preview_matrix = None

    def remove_last_region(self) -> None:
        if self.regions:
            self.regions.pop()

    def cancel_polygon_region(self) -> None:
        self.freehand_region_points = []

    def region_transforms(self) -> list[dict[str, Any]]:
        transforms: list[dict[str, Any]] = []
        for region in self.regions:
            indices = self._region_indices(region)
            if len(indices) < 3:
                continue
            source = np.asarray([self.unknown_points[index] for index in indices], dtype=np.float32)
            target = np.asarray([self.template_points[index] for index in indices], dtype=np.float32)
            if len(indices) == 3:
                matrix = cv2.getAffineTransform(source, target)
            else:
                matrix, _inliers = cv2.estimateAffine2D(
                    source.reshape(-1, 1, 2),
                    target.reshape(-1, 1, 2),
                    method=cv2.RANSAC,
                    ransacReprojThreshold=4.0,
                )
            if matrix is None:
                continue
            transformed = {
                "pair_indices": indices,
                "matrix": np.asarray(matrix, dtype=float).tolist(),
            }
            if "template_rect" in region:
                transformed["template_rect"] = list(region["template_rect"])
            elif "template_polygon" in region:
                transformed["template_polygon"] = [list(point) for point in region["template_polygon"]]
            else:
                continue
            transforms.append(transformed)
        return transforms

    def run(self) -> Optional[np.ndarray]:
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window, 1440, 760)
        cv2.setMouseCallback(self.window, self.on_mouse)
        try:
            while True:
                cv2.imshow(self.window, self.render())
                key = cv2.waitKey(30) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    return None
                if key in (ord("u"), ord("U")):
                    self.selected_panel = "unknown"
                elif key in (ord("t"), ord("T")):
                    self.selected_panel = "template"
                elif key in (ord("z"), ord("Z"), 8):
                    self.undo()
                elif key in (ord("c"), ord("C")):
                    self.clear()
                elif key in (ord("r"), ord("R")):
                    self.remove_last_region()
                elif key in (ord("x"), ord("X")):
                    self.cancel_polygon_region()
                elif key in (ord("+"), ord("=")):
                    self._set_zoom(self.selected_panel, self.zoom[self.selected_panel] * 1.35)
                elif key in (ord("-"), ord("_")):
                    self._set_zoom(self.selected_panel, self.zoom[self.selected_panel] / 1.35)
                elif key == ord("0"):
                    self._reset_view(self.selected_panel)
                elif key in (13, 10, ord("s"), ord("S")):
                    self.update_preview_matrix()
                    if self.preview_matrix is not None:
                        return self.preview_matrix
        finally:
            cv2.destroyWindow(self.window)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def path_from_config(root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return root / path


def save_transform(
    output_path: Path,
    *,
    matrix: np.ndarray,
    map_id: str,
    unknown_points: list[tuple[float, float]],
    template_points: list[tuple[float, float]],
    unknown_image_path: Optional[Path],
    source_size: tuple[int, int] | None,
    template_path: Path,
    app_config_path: Path,
    key: str = "global",
    description: str = "Global affine transform from fixed full-view game ROI coordinates to clean template map coordinates.",
) -> None:
    data = read_json(output_path)
    data.setdefault("version", 1)
    data["description"] = description
    item = {
        "type": "affine_2x3",
        "matrix": [[float(v) for v in row] for row in matrix],
        "source_map_id": map_id,
        "source_size": [int(source_size[0]), int(source_size[1])] if source_size is not None else None,
        "unknown_points": [[round(float(x), 3), round(float(y), 3)] for x, y in unknown_points],
        "template_points": [[round(float(x), 3), round(float(y), 3)] for x, y in template_points],
        "unknown_image": str(unknown_image_path) if unknown_image_path is not None else None,
        "template_image": str(template_path),
        "app_config": str(app_config_path),
        "created_at": timestamp(),
    }
    if key == "global":
        data["global"] = item
    else:
        transforms = data.setdefault("transforms", {})
        transforms[key] = item
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate ROI-to-template affine transform from point pairs.")
    parser.add_argument("--map-id", required=True, help="template map id, e.g. map_17_2nd")
    parser.add_argument("--config", default=str(ROOT / "config" / "config.json"))
    parser.add_argument("--template", default="", help="clean template image path; defaults to configured template directory/map-id")
    parser.add_argument("--unknown-image", default="", help="use an existing fixed ROI screenshot instead of capturing the screen")
    parser.add_argument("--output", default=str(ROOT / "config" / "roi_to_template_transform.json"))
    parser.add_argument("--capture-output", default=str(ROOT / "assets" / "calibration_unknown" / "roi_to_template_unknown.png"))
    parser.add_argument("--template-dir", default="", help="template directory used when --template is omitted")
    parser.add_argument("--per-map", action="store_true", help="save under transforms[map-id] instead of replacing global")
    parser.add_argument("--save-key", default="", help="explicit key under transforms; implies per-map style")
    parser.add_argument("--window-title", default="", help="custom OpenCV window title when running multiple calibration sessions")
    args = parser.parse_args()

    config_path = Path(args.config)
    project = load_project_config(app_config_path=config_path)
    app = project.app
    if args.unknown_image:
        unknown_path = Path(args.unknown_image)
        unknown = imread_unicode(unknown_path)
        if unknown is None:
            raise RuntimeError(f"Cannot read unknown image: {unknown_path}")
    else:
        capture_key = str(app.get("alignment_screen_capture_roi_key", "alignment_screen_capture_roi"))
        map_roi_key = str(app.get("alignment_map_roi_key", "alignment_map_roi"))
        capture = capture_fixed_roi(app, capture_key, message="roi-to-template calibration capture")
        unknown = crop_roi(capture.image, roi_from_app(app, map_roi_key), map_roi_key)
        unknown_path = Path(args.capture_output)
        ensure_dir(unknown_path.parent)
        imwrite_unicode(unknown_path, unknown)

    if args.template:
        template_path = Path(args.template)
    else:
        if args.template_dir:
            templates_dir = Path(args.template_dir)
        elif str(args.map_id).endswith("_2nd"):
            templates_dir = path_from_config(
                project.root_dir,
                str(app.get("second_floor_template_maps_dir", app.get("second_floor_structure_templates_dir", r"C:\Users\LD\Desktop\????\????\??"))),
            )
        else:
            templates_dir = path_from_config(
                project.root_dir,
                str(app.get("structure_registration_templates_dir", r"C:\Users\LD\Desktop\????\????\??")),
            )
        candidates = [templates_dir / f"{args.map_id}{ext}" for ext in (".png", ".jpg", ".jpeg")]
        template_path = next((path for path in candidates if path.exists()), candidates[0])
    template = imread_unicode(template_path)
    if template is None:
        raise RuntimeError(f"Cannot read template image: {template_path}")

    calibrator = PointPairCalibrator(unknown, template, str(args.map_id), args.window_title)
    matrix = calibrator.run()
    if matrix is None:
        print("cancelled")
        return 1
    pair_count = min(len(calibrator.unknown_points), len(calibrator.template_points))
    save_key = args.save_key.strip() or (str(args.map_id) if args.per_map else "global")
    save_transform(
        Path(args.output),
        matrix=matrix,
        map_id=str(args.map_id),
        unknown_points=calibrator.unknown_points[:pair_count],
        template_points=calibrator.template_points[:pair_count],
        unknown_image_path=unknown_path,
        source_size=(int(unknown.shape[1]), int(unknown.shape[0])),
        template_path=template_path,
        app_config_path=config_path,
        key=save_key,
        description="Affine transform from fixed full-view game ROI coordinates to template map coordinates.",
    )
    print(f"saved: {args.output} key={save_key}")
    print("matrix:")
    print(matrix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
