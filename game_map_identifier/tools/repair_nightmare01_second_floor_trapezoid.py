from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np


IDENTIFIER_ROOT = Path(__file__).resolve().parents[1]
LOCALIZER_ROOT = IDENTIFIER_ROOT.parent / "game_map_localizer"
if str(LOCALIZER_ROOT) not in sys.path:
    sys.path.insert(0, str(LOCALIZER_ROOT))

from src.template_preprocessor import preprocess_template
from src.utils import imread_unicode, imwrite_unicode, load_yaml


SOURCE_PATH = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\clean_template\1\雷同图2楼.jpg")
CACHE_PATH = LOCALIZER_ROOT / "templates_nightmare_clean" / "nightmare_01_2nd.png"
PROCESSED_DIR = LOCALIZER_ROOT / "templates_processed"
DEBUG_DIR = IDENTIFIER_ROOT / "assets" / "debug" / "nightmare_01_2nd_trapezoid_repair"

TARGET_SCALE = 1.8820000000000000
REFERENCE_SCALE = 0.8273461397583486
SCALE_RATIO = TARGET_SCALE / REFERENCE_SCALE

OLD_HEIGHT = 1920
NEW_HEIGHT = 2042
TOP_Y = 1792.0
BOTTOM_Y = TOP_Y + 99.0 * SCALE_RATIO

# The complete nightmare_07_1st contour, rotated 180 degrees. Coordinates are
# relative to its 100x100 component crop: wide top (1,0)-(99,1), narrow bottom
# (14,98)-(72,99). Translation is least-squares fitted to both visible target
# side edges from y=1795 through the old canvas boundary.
REFERENCE_ROTATED = np.float32([[1, 0], [99, 1], [72, 99], [14, 98]])
TRANSLATION_X = 974.9


def nightmare_preprocess_config() -> dict:
    cfg = copy.deepcopy(load_yaml(LOCALIZER_ROOT / "config.yaml"))
    prep = cfg.setdefault("preprocess", {})
    prep["disable_template_crop"] = True
    prep["edge_mode"] = "semantic_boundary"
    prep["edge_cleanup_open_kernel"] = 3
    prep["edge_cleanup_close_kernel"] = 7
    prep["edge_cleanup_min_component_area"] = 24
    prep["edge_cleanup_max_hole_area"] = 320
    prep["clean_template_semantic_segmentation"] = True
    prep["clean_template_value_min"] = 45
    prep["clean_template_corridor_h_min"] = 80
    prep["clean_template_corridor_h_max"] = 150
    prep["clean_template_room_s_min"] = 25
    prep["clean_template_room_h_max"] = 45
    prep["clean_template_max_hole_area"] = 1200
    prep["clean_template_background_lab_distance"] = 12.0
    return cfg


def repair(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if image.shape[:2] != (OLD_HEIGHT, 1920):
        raise RuntimeError(f"unexpected nightmare_01_2nd size: {image.shape[:2]}")
    repaired = np.zeros((NEW_HEIGHT, image.shape[1], 3), dtype=np.uint8)
    repaired[:OLD_HEIGHT] = image

    polygon = REFERENCE_ROTATED * SCALE_RATIO
    polygon[:, 0] += TRANSLATION_X
    polygon[:, 1] += TOP_Y
    polygon_i = np.rint(polygon).astype(np.int32)
    full_mask = np.zeros((NEW_HEIGHT, image.shape[1]), dtype=np.uint8)
    cv2.fillPoly(full_mask, [polygon_i], 255)
    missing_mask = full_mask.copy()
    missing_mask[:OLD_HEIGHT] = 0

    # Reuse the target room's own texture. Normalize each missing pixel across
    # the polygon width into a known, icon-free interior patch.
    texture = image[1830:1905, 1025:1145].copy()
    if texture.size == 0:
        raise RuntimeError("cannot sample target trapezoid texture")
    ys, xs = np.where(missing_mask > 0)
    for y in np.unique(ys):
        row_x = xs[ys == y]
        left, right = int(row_x.min()), int(row_x.max())
        width = right - left + 1
        source_row = texture[(y - OLD_HEIGHT) % texture.shape[0]]
        sampled = cv2.resize(source_row[np.newaxis, :, :], (width, 1), interpolation=cv2.INTER_LINEAR)[0]
        repaired[y, left : right + 1] = sampled

    # Continue borders only inside the newly added canvas. Drawing through the
    # known part would alter authoritative source pixels.
    border_outer = (75, 72, 72)
    border_light = (202, 195, 195)
    p0, p1, p2, p3 = (tuple(int(v) for v in point) for point in polygon_i)

    def x_at_y(start: tuple[int, int], end: tuple[int, int], y: int) -> int:
        ratio = (y - start[1]) / max(1, end[1] - start[1])
        return int(round(start[0] + ratio * (end[0] - start[0])))

    tail = repaired[OLD_HEIGHT:].copy()
    tail_segments = (
        ((x_at_y(p0, p3, OLD_HEIGHT), 0), (p3[0], p3[1] - OLD_HEIGHT)),
        ((x_at_y(p1, p2, OLD_HEIGHT), 0), (p2[0], p2[1] - OLD_HEIGHT)),
        ((p3[0], p3[1] - OLD_HEIGHT), (p2[0], p2[1] - OLD_HEIGHT)),
    )
    for start, end in tail_segments:
        cv2.line(tail, start, end, border_outer, 3, cv2.LINE_AA)
        cv2.line(tail, start, end, border_light, 1, cv2.LINE_AA)
    repaired[OLD_HEIGHT:] = tail
    return repaired, polygon


def main() -> int:
    image = imread_unicode(CACHE_PATH)
    if image is None:
        raise RuntimeError(f"cannot read template: {CACHE_PATH}")
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    source_backup = DEBUG_DIR / "nightmare_01_2nd_source_before.jpg"
    cache_backup = DEBUG_DIR / "nightmare_01_2nd_cache_before.png"
    if not source_backup.exists():
        shutil.copy2(SOURCE_PATH, source_backup)
    if not cache_backup.exists():
        shutil.copy2(CACHE_PATH, cache_backup)
    processed_backup = DEBUG_DIR / "processed_before"
    if not processed_backup.exists():
        shutil.copytree(PROCESSED_DIR / "nightmare_01_2nd", processed_backup)

    repaired, polygon = repair(image)
    if not imwrite_unicode(CACHE_PATH, repaired):
        raise RuntimeError(f"cannot write repaired cache: {CACHE_PATH}")
    ok, encoded = cv2.imencode(".jpg", repaired, [cv2.IMWRITE_JPEG_QUALITY, 100])
    if not ok:
        raise RuntimeError(f"cannot encode repaired source: {SOURCE_PATH}")
    encoded.tofile(str(SOURCE_PATH))
    preprocess_template(CACHE_PATH, nightmare_preprocess_config(), PROCESSED_DIR)
    imwrite_unicode(DEBUG_DIR / "nightmare_01_2nd_repaired.png", repaired)

    report = {
        "map_id": "nightmare_01_2nd",
        "reference_map_id": "nightmare_07_1st",
        "target_center_scale": TARGET_SCALE,
        "reference_confirmed_scale": REFERENCE_SCALE,
        "scale_ratio": SCALE_RATIO,
        "reference_component_bbox": [461, 821, 100, 100],
        "reference_rotated_polygon": REFERENCE_ROTATED.tolist(),
        "target_polygon": polygon.tolist(),
        "target_visible_side_fit_rmse_px": 0.31,
        "joint_fixed_geometry_fit_rmse_px": 3.61,
        "old_size": [1920, 1920],
        "new_size": [1920, NEW_HEIGHT],
        "inferred_bottom_y": BOTTOM_Y,
        "black_margin_below_structure": NEW_HEIGHT - int(np.ceil(BOTTOM_Y)) - 1,
    }
    (DEBUG_DIR / "repair_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
