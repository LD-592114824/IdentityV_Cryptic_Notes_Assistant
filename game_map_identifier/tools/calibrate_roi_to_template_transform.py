from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.capture import capture_fixed_roi
from src.config import load_project_config, roi_from_app
from src.utils import crop_roi, ensure_dir, imread_unicode, imwrite_unicode, timestamp


class PointPairCalibrator:
    def __init__(self, unknown: np.ndarray, template: np.ndarray, map_id: str) -> None:
        self.unknown = unknown
        self.template = template
        self.map_id = map_id
        self.window = "ROI to template affine calibrator"
        self.unknown_points: list[tuple[float, float]] = []
        self.template_points: list[tuple[float, float]] = []
        self.selected_panel = "unknown"
        self.view_h = 760
        self.left_rect: tuple[int, int, int, int] = (0, 0, 1, 1)
        self.right_rect: tuple[int, int, int, int] = (0, 0, 1, 1)
        self.preview_matrix: Optional[np.ndarray] = None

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

    def _draw_points(self, image: np.ndarray, rect: tuple[int, int, int, int], points: list[tuple[float, float]], color: tuple[int, int, int]) -> None:
        x, y, w, h = rect
        src_w = self.unknown.shape[1] if color == (0, 255, 255) else self.template.shape[1]
        src_h = self.unknown.shape[0] if color == (0, 255, 255) else self.template.shape[0]
        for idx, (px, py) in enumerate(points, 1):
            vx = int(round(x + px * w / max(src_w, 1)))
            vy = int(round(y + py * h / max(src_h, 1)))
            cv2.circle(image, (vx, vy), 6, color, -1, cv2.LINE_AA)
            cv2.putText(image, str(idx), (vx + 8, vy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)

    def render(self) -> np.ndarray:
        panel_w = 720
        panel_h = self.view_h - 96
        left, self.left_rect = self._fit(self.unknown, panel_w, panel_h)
        right, self.right_rect = self._fit(self.template, panel_w, panel_h)
        out = np.zeros((self.view_h, panel_w * 2, 3), dtype=np.uint8)
        out[:panel_h, :panel_w] = left
        out[:panel_h, panel_w:] = right
        self._draw_points(out[:, :panel_w], self.left_rect, self.unknown_points, (0, 255, 255))
        right_rect_shifted = (self.right_rect[0] + panel_w, self.right_rect[1], self.right_rect[2], self.right_rect[3])
        self._draw_points(out, right_rect_shifted, self.template_points, (0, 255, 0))
        footer_y = panel_h
        cv2.rectangle(out, (0, footer_y), (out.shape[1], out.shape[0]), (0, 0, 0), -1)
        cv2.putText(out, f"map={self.map_id}  pairs={min(len(self.unknown_points), len(self.template_points))}  active={self.selected_panel}", (16, footer_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, "Click LEFT unknown ROI, then RIGHT template for each pair.  U/T switch panel | Z undo | C clear | Enter save | Esc quit", (16, footer_y + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
        if self.preview_matrix is not None:
            cv2.putText(out, "affine ready", (16, footer_y + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 0), 1, cv2.LINE_AA)
        else:
            cv2.putText(out, "need at least 3 point pairs", (16, footer_y + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.line(out, (panel_w, 0), (panel_w, panel_h), (90, 90, 90), 1)
        return out

    def _view_to_image(self, x: int, y: int, panel: str) -> Optional[tuple[float, float]]:
        panel_w = 720
        if panel == "unknown":
            rx, ry, rw, rh = self.left_rect
            local_x = x
            src_w, src_h = self.unknown.shape[1], self.unknown.shape[0]
        else:
            rx, ry, rw, rh = self.right_rect
            local_x = x - panel_w
            src_w, src_h = self.template.shape[1], self.template.shape[0]
        if local_x < rx or y < ry or local_x >= rx + rw or y >= ry + rh:
            return None
        return (
            float((local_x - rx) * src_w / max(rw, 1)),
            float((y - ry) * src_h / max(rh, 1)),
        )

    def on_mouse(self, event, x, y, flags, param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        panel = "unknown" if x < 720 else "template"
        point = self._view_to_image(x, y, panel)
        if point is None:
            return
        if panel == "unknown":
            self.unknown_points.append(point)
            self.selected_panel = "template"
        else:
            self.template_points.append(point)
            self.selected_panel = "unknown"
        self.update_preview_matrix()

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

    calibrator = PointPairCalibrator(unknown, template, str(args.map_id))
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
