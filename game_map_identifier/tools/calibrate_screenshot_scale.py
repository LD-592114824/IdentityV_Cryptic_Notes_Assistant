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

from src.utils import imread_unicode, imwrite_unicode, timestamp


def path_from_json(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return ROOT / path


def load_known_anchor(path: Path, map_id: str) -> dict:
    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    anchors = data.get("anchors", {})
    item = anchors.get(map_id)
    if not isinstance(item, dict):
        raise RuntimeError(f"No known anchor for {map_id} in {path}")
    point = item.get("point")
    if not isinstance(point, list) or len(point) != 2:
        raise RuntimeError(f"Invalid known anchor point for {map_id}")
    return item


def load_unknown_click(path: Path, map_id: str, image_path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    clicks = data.get("clicks", {})
    exact_key = f"{map_id}|{image_path.name}"
    item = clicks.get(exact_key)
    if isinstance(item, dict):
        return item
    candidates = [
        value
        for value in clicks.values()
        if isinstance(value, dict)
        and value.get("map_id") == map_id
        and Path(str(value.get("image", ""))).name == image_path.name
    ]
    if not candidates:
        raise RuntimeError(f"No unknown click for {map_id} and {image_path.name} in {path}")
    return candidates[-1]


def alpha_overlay(base: np.ndarray, overlay: np.ndarray, top_left: tuple[int, int], alpha: float) -> np.ndarray:
    out = base.copy()
    x, y = top_left
    h, w = overlay.shape[:2]
    base_h, base_w = out.shape[:2]
    dst_x1 = max(0, x)
    dst_y1 = max(0, y)
    dst_x2 = min(base_w, x + w)
    dst_y2 = min(base_h, y + h)
    if dst_x2 <= dst_x1 or dst_y2 <= dst_y1:
        return out
    src_x1 = dst_x1 - x
    src_y1 = dst_y1 - y
    src_x2 = src_x1 + (dst_x2 - dst_x1)
    src_y2 = src_y1 + (dst_y2 - dst_y1)
    roi = out[dst_y1:dst_y2, dst_x1:dst_x2]
    src = overlay[src_y1:src_y2, src_x1:src_x2]
    cv2.addWeighted(src, alpha, roi, 1.0 - alpha, 0, roi)
    return out


class ScaleCalibrator:
    def __init__(
        self,
        map_id: str,
        full_map: np.ndarray,
        unknown_image: np.ndarray,
        known_point: tuple[float, float],
        unknown_point: tuple[float, float],
        output_path: Path,
        preview_dir: Path,
        initial_scale: float,
        alpha: float,
    ) -> None:
        self.map_id = map_id
        self.full_map = full_map
        self.unknown_image = unknown_image
        self.known_point = known_point
        self.unknown_point = unknown_point
        self.output_path = output_path
        self.preview_dir = preview_dir
        self.scale = float(initial_scale)
        self.alpha = float(alpha)
        self.extra_offset = np.array([0.0, 0.0], dtype=np.float32)
        self.window = "Calibrate screenshot scale"
        self.preview_zoom = 1.0
        self.show_anchor_marker = False
        self.saved_data = self._load_existing()
        existing = self.saved_data.get("scales", {}).get(map_id, {})
        if isinstance(existing, dict):
            if "scale" in existing:
                self.scale = float(existing["scale"])
            if "extra_offset" in existing and isinstance(existing["extra_offset"], list) and len(existing["extra_offset"]) == 2:
                self.extra_offset = np.array([float(existing["extra_offset"][0]), float(existing["extra_offset"][1])], dtype=np.float32)

    def _load_existing(self) -> dict:
        if not self.output_path.exists():
            return {
                "version": 1,
                "description": "Scale calibration for aligning fixed-scale unknown/game map screenshots to known full-map images.",
                "scales": {},
            }
        with self.output_path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            data = {}
        data.setdefault("version", 1)
        data.setdefault("description", "Scale calibration for aligning fixed-scale unknown/game map screenshots to known full-map images.")
        data.setdefault("scales", {})
        return data

    def transformed_unknown(self) -> tuple[np.ndarray, tuple[int, int], tuple[float, float]]:
        scale = max(0.05, self.scale)
        resized = cv2.resize(
            self.unknown_image,
            (max(1, int(round(self.unknown_image.shape[1] * scale))), max(1, int(round(self.unknown_image.shape[0] * scale)))),
            interpolation=cv2.INTER_LINEAR,
        )
        scaled_unknown_point = (self.unknown_point[0] * scale, self.unknown_point[1] * scale)
        top_left_float = (
            self.known_point[0] - scaled_unknown_point[0] + float(self.extra_offset[0]),
            self.known_point[1] - scaled_unknown_point[1] + float(self.extra_offset[1]),
        )
        top_left = (int(round(top_left_float[0])), int(round(top_left_float[1])))
        return resized, top_left, top_left_float

    def render(self) -> np.ndarray:
        resized, top_left, _top_left_float = self.transformed_unknown()
        view = alpha_overlay(self.full_map, resized, top_left, self.alpha)
        if self.show_anchor_marker:
            kx, ky = int(round(self.known_point[0])), int(round(self.known_point[1]))
            cv2.drawMarker(view, (kx, ky), (0, 255, 255), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
            cv2.circle(view, (kx, ky), 5, (0, 255, 255), 1, cv2.LINE_AA)

        overlay = view.copy()
        cv2.rectangle(overlay, (0, 0), (view.shape[1], 92), (0, 0, 0), -1)
        view = cv2.addWeighted(overlay, 0.66, view, 0.34, 0)
        cv2.putText(
            view,
            f"{self.map_id} scale={self.scale:.4f} alpha={self.alpha:.2f} offset=({self.extra_offset[0]:.1f}, {self.extra_offset[1]:.1f})",
            (14, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            view,
            "+/- coarse scale | [/] fine scale | WASD/arrows offset | 1/2 alpha | Enter save | H marker | Esc quit",
            (14, 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        if self.preview_zoom != 1.0:
            view = cv2.resize(view, (int(view.shape[1] * self.preview_zoom), int(view.shape[0] * self.preview_zoom)), interpolation=cv2.INTER_AREA)
        return view

    @staticmethod
    def _path_for_json(path: Path) -> str:
        resolved = path.resolve()
        try:
            return str(resolved.relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            return str(resolved)

    def save(self, full_image_path: Path, unknown_image_path: Path) -> Path:
        _resized, _top_left, top_left_float = self.transformed_unknown()
        scales = self.saved_data.setdefault("scales", {})
        scales[self.map_id] = {
            "scale": round(float(self.scale), 6),
            "extra_offset": [round(float(self.extra_offset[0]), 3), round(float(self.extra_offset[1]), 3)],
            "known_anchor": [round(float(self.known_point[0]), 3), round(float(self.known_point[1]), 3)],
            "unknown_anchor": [round(float(self.unknown_point[0]), 3), round(float(self.unknown_point[1]), 3)],
            "aligned_unknown_top_left": [round(float(top_left_float[0]), 3), round(float(top_left_float[1]), 3)],
            "full_image": self._path_for_json(full_image_path),
            "unknown_image": self._path_for_json(unknown_image_path),
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", encoding="utf-8") as f:
            json.dump(self.saved_data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        return self.save_preview()

    def save_preview(self) -> Path:
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        path = self.preview_dir / f"alignment_{self.map_id}_{timestamp()}.png"
        imwrite_unicode(path, self.render())
        return path

    def run(self, full_image_path: Path, unknown_image_path: Path) -> None:
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        try:
            while True:
                cv2.imshow(self.window, self.render())
                key = cv2.waitKey(30) & 0xFF
                if key in (255,):
                    continue
                if key in (27, ord("q"), ord("Q")):
                    break
                if key in (ord("+"), ord("=")):
                    self.scale += 0.01
                elif key in (ord("-"), ord("_")):
                    self.scale = max(0.05, self.scale - 0.01)
                elif key == ord("["):
                    self.scale = max(0.05, self.scale - 0.002)
                elif key == ord("]"):
                    self.scale += 0.002
                elif key in (ord("1"),):
                    self.alpha = max(0.05, self.alpha - 0.05)
                elif key in (ord("2"),):
                    self.alpha = min(0.95, self.alpha + 0.05)
                elif key in (ord("w"), ord("W"), 82):
                    self.extra_offset[1] -= 1
                elif key in (ord("s"), ord("S"), ord("x"), ord("X"), 84):
                    self.extra_offset[1] += 1
                elif key in (ord("a"), ord("A"), 81):
                    self.extra_offset[0] -= 1
                elif key in (ord("d"), ord("D"), 83):
                    self.extra_offset[0] += 1
                elif key in (13, 10):
                    preview = self.save(full_image_path, unknown_image_path)
                    print(f"saved calibration to {self.output_path}")
                    print(f"saved preview to {preview}")
                elif key in (ord("h"), ord("H")):
                    self.show_anchor_marker = not self.show_anchor_marker
                elif key in (ord("p"), ord("P")):
                    print(f"saved preview to {self.save_preview()}")
                elif key in (ord("z"), ord("Z")):
                    self.preview_zoom = max(0.25, self.preview_zoom - 0.1)
                elif key in (ord("c"), ord("C")):
                    self.preview_zoom = min(2.0, self.preview_zoom + 0.1)
        finally:
            cv2.destroyWindow(self.window)


def main() -> int:
    parser = argparse.ArgumentParser(description="Interactively calibrate locked-aspect scale for aligning an unknown screenshot ROI to a known full map.")
    parser.add_argument("--map-id", required=True, help="Known map key, for example map_01_1st.")
    parser.add_argument("--unknown-image", required=True, help="Unknown/game screenshot ROI image path.")
    parser.add_argument("--known-anchors", default=str(ROOT / "config" / "side_door_anchors_1st.json"))
    parser.add_argument("--unknown-clicks", default=str(ROOT / "config" / "unknown_side_door_clicks.json"))
    parser.add_argument("--output", default=str(ROOT / "config" / "screenshot_scale_calibration.json"))
    parser.add_argument("--preview-dir", default=str(ROOT / "assets" / "debug" / "alignment_preview"))
    parser.add_argument("--initial-scale", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=0.45)
    args = parser.parse_args()

    unknown_image_path = Path(args.unknown_image)
    known_anchor = load_known_anchor(Path(args.known_anchors), str(args.map_id))
    unknown_click = load_unknown_click(Path(args.unknown_clicks), str(args.map_id), unknown_image_path)

    full_image_path = path_from_json(str(known_anchor["full_image"]))
    full_map = imread_unicode(full_image_path)
    unknown_image = imread_unicode(unknown_image_path)
    if full_map is None:
        raise RuntimeError(f"Cannot read full map: {full_image_path}")
    if unknown_image is None:
        raise RuntimeError(f"Cannot read unknown image: {unknown_image_path}")

    kp = known_anchor["point"]
    up = unknown_click["point"]
    calibrator = ScaleCalibrator(
        map_id=str(args.map_id),
        full_map=full_map,
        unknown_image=unknown_image,
        known_point=(float(kp[0]), float(kp[1])),
        unknown_point=(float(up[0]), float(up[1])),
        output_path=Path(args.output),
        preview_dir=Path(args.preview_dir),
        initial_scale=float(args.initial_scale),
        alpha=float(args.alpha),
    )
    calibrator.run(full_image_path, unknown_image_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
