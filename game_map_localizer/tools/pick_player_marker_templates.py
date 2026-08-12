from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IDENTIFIER_ROOT = ROOT.parent / "game_map_identifier"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import ensure_dir, imread_unicode, imwrite_unicode

DEFAULT_PATCH_WIDTH = 15
DEFAULT_PATCH_HEIGHT = 18
MIN_PATCH_DIMENSION = 5
MAX_PATCH_DIMENSION = 401
WINDOW_TITLE = "Player Marker Template Picker"
YOLO_CLASS_IDS = {"1": 0, "2": 1, "3": 2, "4": 3}


def all_original_rois() -> list[Path]:
    debug_root = IDENTIFIER_ROOT / "assets" / "debug" / "semantic_cv_location"
    candidates = list(debug_root.glob("*/original_roi.png"))
    if not candidates:
        raise FileNotFoundError(f"No original ROI found under: {debug_root}")
    return sorted(candidates, key=lambda path: path.parent.name, reverse=True)


class MarkerTemplatePicker:
    def __init__(self, source_paths: list[Path], output_dir: Path, start_in_gallery: bool) -> None:
        self.source_paths = source_paths
        self.output_dir = output_dir
        self.source_index = 0
        self.image = self._read_source(self.source_paths[self.source_index])
        self.center: Optional[tuple[int, int]] = None
        self.patch_width = DEFAULT_PATCH_WIDTH
        self.patch_height = DEFAULT_PATCH_HEIGHT
        self.size_input: Optional[str] = None
        self.pending_label_confirmation = False
        self.scale = 0.58
        self.show_gallery = start_in_gallery
        self.gallery_page = 0
        self._display_origin = (16, 72)
        self._display_scale = self.scale
        self._display_size = (1, 1)
        self._gallery_hitboxes: list[tuple[int, int, int, int, int]] = []

    @property
    def source_path(self) -> Path:
        return self.source_paths[self.source_index]

    @staticmethod
    def _read_source(path: Path) -> np.ndarray:
        image = imread_unicode(path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        return image

    def _set_source(self, index: int) -> None:
        self.source_index = max(0, min(len(self.source_paths) - 1, index))
        self.image = self._read_source(self.source_path)
        self.center = None

    def _source_crop(self) -> Optional[np.ndarray]:
        if self.center is None:
            return None
        half_w = self.patch_width // 2
        half_h = self.patch_height // 2
        padded = cv2.copyMakeBorder(self.image, half_h, half_h, half_w, half_w, cv2.BORDER_REPLICATE)
        x, y = self.center
        return padded[y : y + self.patch_height, x : x + self.patch_width].copy()

    def _picker_canvas(self) -> np.ndarray:
        image_h, image_w = self.image.shape[:2]
        max_preview_h = 760
        max_preview_w = 1000
        self._display_scale = min(self.scale, max_preview_w / image_w, max_preview_h / image_h)
        shown_w = max(1, int(round(image_w * self._display_scale)))
        shown_h = max(1, int(round(image_h * self._display_scale)))
        self._display_size = (shown_w, shown_h)
        self._display_origin = (16, 72)

        canvas_w = shown_w + 340
        canvas_h = max(shown_h + 88, 520)
        canvas = np.full((canvas_h, canvas_w, 3), (28, 31, 36), dtype=np.uint8)
        shown = cv2.resize(self.image, (shown_w, shown_h), interpolation=cv2.INTER_AREA)
        ox, oy = self._display_origin
        canvas[oy : oy + shown_h, ox : ox + shown_w] = shown

        source_name = self.source_path.parent.name
        cv2.putText(canvas, f"ROI {self.source_index + 1}/{len(self.source_paths)}: {source_name}", (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 1, cv2.LINE_AA)
        size_text = self.size_input if self.size_input is not None else f"{self.patch_width}x{self.patch_height}"
        cv2.putText(canvas, f"Click: coarse center | Arrows: move 1px | S: confirm player number | Z: size [{size_text}] | N/B: next/previous | G: gallery", (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 220, 255), 1, cv2.LINE_AA)

        side_x = shown_w + 44
        cv2.putText(canvas, "Player: pending", (side_x, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"{self.patch_width} x {self.patch_height} template", (side_x, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (190, 190, 190), 1, cv2.LINE_AA)
        if self.size_input is not None:
            cv2.putText(canvas, "Type width x height then Enter", (side_x, 462), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        elif self.pending_label_confirmation:
            cv2.putText(canvas, "Press 1/2/3/4 to save", (side_x, 462), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA)

        crop = self._source_crop()
        if crop is not None:
            preview = cv2.resize(crop, (250, 250), interpolation=cv2.INTER_NEAREST)
            canvas[154:404, side_x : side_x + 250] = preview
            cv2.rectangle(canvas, (side_x, 154), (side_x + 249, 403), (0, 255, 255), 1)
            x, y = self.center
            cv2.putText(canvas, f"center: ({x}, {y})", (side_x, 436), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)

            cx = ox + int(round(x * self._display_scale))
            cy = oy + int(round(y * self._display_scale))
            half_w = self.patch_width * self._display_scale / 2.0
            half_h = self.patch_height * self._display_scale / 2.0
            cv2.rectangle(canvas, (int(round(cx - half_w)), int(round(cy - half_h))), (int(round(cx + half_w)), int(round(cy + half_h))), (0, 255, 255), 2)
            cv2.drawMarker(canvas, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 12, 1)
        else:
            cv2.putText(canvas, "Select a marker", (side_x, 196), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (170, 170, 170), 1, cv2.LINE_AA)
        return canvas

    def _gallery_canvas(self) -> np.ndarray:
        columns, rows = 4, 3
        tile_w, tile_h = 260, 190
        page_size = columns * rows
        max_page = max(0, (len(self.source_paths) - 1) // page_size)
        self.gallery_page = max(0, min(max_page, self.gallery_page))
        start = self.gallery_page * page_size
        canvas = np.full((rows * tile_h + 74, columns * tile_w + 20, 3), (28, 31, 36), dtype=np.uint8)
        cv2.putText(canvas, f"ROI gallery: {len(self.source_paths)} images | page {self.gallery_page + 1}/{max_page + 1}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Click thumbnail: open | N/B: page | G: return | Esc/Q: close", (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1, cv2.LINE_AA)
        self._gallery_hitboxes = []
        for tile_index, source_index in enumerate(range(start, min(start + page_size, len(self.source_paths)))):
            col, row = tile_index % columns, tile_index // columns
            x, y = 8 + col * tile_w, 68 + row * tile_h
            image = self._read_source(self.source_paths[source_index])
            preview = cv2.resize(image, (tile_w - 12, tile_h - 42), interpolation=cv2.INTER_AREA)
            canvas[y : y + preview.shape[0], x : x + preview.shape[1]] = preview
            selected = source_index == self.source_index
            border = (0, 255, 255) if selected else (90, 90, 90)
            cv2.rectangle(canvas, (x, y), (x + tile_w - 13, y + tile_h - 43), border, 2 if selected else 1)
            label = f"{source_index + 1}: {self.source_paths[source_index].parent.name}"
            cv2.putText(canvas, label[:36], (x, y + tile_h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
            self._gallery_hitboxes.append((x, y, tile_w - 12, tile_h - 42, source_index))
        return canvas

    def _draw(self) -> None:
        cv2.imshow(WINDOW_TITLE, self._gallery_canvas() if self.show_gallery else self._picker_canvas())

    def _set_center_from_mouse(self, x: int, y: int) -> None:
        ox, oy = self._display_origin
        shown_w, shown_h = self._display_size
        if not (ox <= x < ox + shown_w and oy <= y < oy + shown_h):
            return
        source_x = int(round((x - ox) / self._display_scale))
        source_y = int(round((y - oy) / self._display_scale))
        image_h, image_w = self.image.shape[:2]
        self.center = (max(0, min(image_w - 1, source_x)), max(0, min(image_h - 1, source_y)))

    def _mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if self.show_gallery:
            for left, top, width, height, source_index in self._gallery_hitboxes:
                if left <= x < left + width and top <= y < top + height:
                    self._set_source(source_index)
                    self.show_gallery = False
                    break
        else:
            self._set_center_from_mouse(x, y)
        self._draw()

    def _nudge(self, dx: int, dy: int) -> None:
        if self.center is None:
            return
        image_h, image_w = self.image.shape[:2]
        x, y = self.center
        self.center = (max(0, min(image_w - 1, x + dx)), max(0, min(image_h - 1, y + dy)))

    def _yolo_bbox(self) -> tuple[float, float, float, float]:
        if self.center is None:
            raise RuntimeError("No marker center selected")
        image_h, image_w = self.image.shape[:2]
        x, y = self.center
        left = max(0.0, x - self.patch_width // 2)
        top = max(0.0, y - self.patch_height // 2)
        right = min(float(image_w), left + self.patch_width)
        bottom = min(float(image_h), top + self.patch_height)
        width = max(1.0, right - left)
        height = max(1.0, bottom - top)
        return ((left + right) / 2.0 / image_w, (top + bottom) / 2.0 / image_h, width / image_w, height / image_h)

    def _save_yolo_sample(self, player_id: str) -> tuple[Path, Path]:
        dataset_root = ensure_dir(ROOT / "player_marker_yolo_dataset")
        images_dir = ensure_dir(dataset_root / "images")
        labels_dir = ensure_dir(dataset_root / "labels")
        classes_path = dataset_root / "classes.txt"
        if not classes_path.exists():
            classes_path.write_text("player_1\nplayer_2\nplayer_3\nplayer_4\n", encoding="utf-8")
        dataset_yaml = dataset_root / "dataset.yaml"
        if not dataset_yaml.exists():
            dataset_yaml.write_text(
                "path: .\ntrain: images\nval: images\nnames:\n  0: player_1\n  1: player_2\n  2: player_3\n  3: player_4\n",
                encoding="utf-8",
            )
        source_id = self.source_path.parent.name
        image_path = images_dir / f"{source_id}.png"
        label_path = labels_dir / f"{source_id}.txt"
        if not image_path.exists():
            imwrite_unicode(image_path, self.image)
        x_center, y_center, width, height = self._yolo_bbox()
        class_id = YOLO_CLASS_IDS[player_id]
        with label_path.open("a", encoding="utf-8") as f:
            f.write(f"{class_id} {x_center:.8f} {y_center:.8f} {width:.8f} {height:.8f}\n")
        manifest_path = dataset_root / "annotations.jsonl"
        with manifest_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"class_id": class_id, "player_id": player_id, "source_image": str(self.source_path), "dataset_image": str(image_path), "dataset_label": str(label_path), "center": list(self.center or ()), "size": [self.patch_width, self.patch_height], "yolo_bbox": [x_center, y_center, width, height]}, ensure_ascii=False) + "\n")
        return image_path, label_path

    def _save(self, player_id: str) -> None:
        crop = self._source_crop()
        if crop is None or self.center is None:
            return
        player_dir = ensure_dir(self.output_dir / f"player_{player_id}")
        x, y = self.center
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        image_path = player_dir / f"{stamp}_{self.patch_width}x{self.patch_height}px_x{x}_y{y}.png"
        metadata_path = image_path.with_suffix(".json")
        imwrite_unicode(image_path, crop)
        yolo_image_path, yolo_label_path = self._save_yolo_sample(player_id)
        metadata_path.write_text(json.dumps({"player_id": player_id, "source_image": str(self.source_path), "center": [x, y], "size": [self.patch_width, self.patch_height], "yolo_image": str(yolo_image_path), "yolo_label": str(yolo_label_path)}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved template: {image_path}")
        print(f"saved yolo label: {yolo_label_path}")

    def _apply_size_input(self) -> None:
        if self.size_input:
            values = self.size_input.lower().replace("x", ",").replace("*", ",").split(",")
            try:
                if len(values) == 1:
                    width = height = int(values[0])
                elif len(values) == 2:
                    width, height = (int(value) for value in values)
                else:
                    raise ValueError
                self.patch_width = max(MIN_PATCH_DIMENSION, min(MAX_PATCH_DIMENSION, width))
                self.patch_height = max(MIN_PATCH_DIMENSION, min(MAX_PATCH_DIMENSION, height))
            except ValueError:
                pass
        self.size_input = None

    def _handle_picker_key(self, key: int) -> bool:
        if self.size_input is not None:
            if ord("0") <= key <= ord("9") and len(self.size_input) < 7:
                self.size_input += chr(key)
            elif key in (ord("x"), ord("X"), ord("*"), ord(",")) and not any(separator in self.size_input.lower() for separator in ("x", "*", ",")):
                self.size_input += "x"
            elif key in (8, 3014656):
                self.size_input = self.size_input[:-1]
            elif key in (13, 10):
                self._apply_size_input()
            elif key == 27:
                self.size_input = None
            return False
        if self.pending_label_confirmation:
            if key in (ord("1"), ord("2"), ord("3"), ord("4")):
                self._save(chr(key))
                self.pending_label_confirmation = False
            elif key == 27:
                self.pending_label_confirmation = False
            return False
        if key in (ord("s"), ord("S")) and self.center is not None:
            self.pending_label_confirmation = True
        elif key in (ord("z"), ord("Z")):
            self.size_input = ""
        elif key in (ord("g"), ord("G")):
            self.show_gallery = True
        elif key in (ord("n"), ord("N"), ord("]")):
            self._set_source(self.source_index + 1)
        elif key in (ord("b"), ord("B"), ord("[")):
            self._set_source(self.source_index - 1)
        elif key in (ord("+"), ord("=")):
            self.scale = min(1.0, self.scale + 0.08)
        elif key in (ord("-"), ord("_")):
            self.scale = max(0.2, self.scale - 0.08)
        elif key == 2424832:
            self._nudge(-1, 0)
        elif key == 2555904:
            self._nudge(1, 0)
        elif key == 2490368:
            self._nudge(0, -1)
        elif key == 2621440:
            self._nudge(0, 1)
        return False

    def run(self) -> None:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW_TITLE, self._mouse)
        self._draw()
        try:
            while True:
                key = cv2.waitKeyEx(30)
                if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key < 0:
                    continue
                if key in (ord("q"), ord("Q")) and self.size_input is None:
                    break
                if key == 27 and self.size_input is None and not self.pending_label_confirmation:
                    break
                if self.show_gallery:
                    if key in (ord("n"), ord("N"), ord("]")):
                        self.gallery_page += 1
                    elif key in (ord("b"), ord("B"), ord("[")):
                        self.gallery_page -= 1
                    elif key in (ord("g"), ord("G")):
                        self.show_gallery = False
                else:
                    self._handle_picker_key(key)
                self._draw()
        finally:
            cv2.destroyWindow(WINDOW_TITLE)


def main() -> int:
    parser = argparse.ArgumentParser(description="Pick player-marker templates from localization ROI images.")
    parser.add_argument("--image", type=Path, default=None, help="ROI image path. If omitted, browse all saved localization ROIs.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "player_marker_templates")
    args = parser.parse_args()

    source_paths = [args.image] if args.image is not None else all_original_rois()
    print(f"sources: {len(source_paths)}")
    print(f"output: {args.output_dir}")
    MarkerTemplatePicker(source_paths, args.output_dir, start_in_gallery=len(source_paths) > 1).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
