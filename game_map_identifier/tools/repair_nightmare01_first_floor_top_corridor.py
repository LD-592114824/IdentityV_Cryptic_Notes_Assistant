from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LOCALIZER = ROOT.parent / "game_map_localizer"
if str(LOCALIZER) not in sys.path:
    sys.path.insert(0, str(LOCALIZER))

from src.color_segmenter import segment_map
from src.ignore_regions import build_static_ignore_mask
from src.template_preprocessor import preprocess_template
from src.utils import imread_unicode, imwrite_unicode, load_yaml


WORKSPACE = Path(r"C:\Users\LD\Desktop\摸金工具")
SOURCE_PATH = WORKSPACE / "nightmare_maps" / "clean_template" / "1" / "雷同图1楼.jpg"
CACHE_PATH = LOCALIZER / "templates_nightmare_clean" / "nightmare_01_1st.png"
PROCESSED_DIR = LOCALIZER / "templates_processed" / "nightmare_01_1st"
DEBUG_DIR = ROOT / "assets" / "debug" / "nightmare_01_1st_top_corridor_repair"
ROI_DIR = ROOT / "assets" / "debug" / "semantic_cv_location" / "20260822_212325_327_nightmare_01_1st"
CONFIRMED_SCALE = 1.6045745611190796
ROI_CORRIDOR_SEED = (543, 527)
TEMPLATE_CORRIDOR_SEED = (180, 80)
TOP_MARGIN = 16


def nightmare_preprocess_config() -> dict:
    config = copy.deepcopy(load_yaml(LOCALIZER / "config.yaml"))
    config.setdefault("preprocess", {}).update(
        {
            "disable_template_crop": True,
            "edge_mode": "semantic_boundary",
            "edge_cleanup_open_kernel": 3,
            "edge_cleanup_close_kernel": 7,
            "edge_cleanup_min_component_area": 24,
            "edge_cleanup_max_hole_area": 320,
            "clean_template_semantic_segmentation": True,
            "clean_template_value_min": 45,
            "clean_template_corridor_h_min": 80,
            "clean_template_corridor_h_max": 150,
            "clean_template_room_s_min": 25,
            "clean_template_room_h_max": 45,
            "clean_template_max_hole_area": 1200,
            "clean_template_background_lab_distance": 12.0,
        }
    )
    return config


def component_at(mask: np.ndarray, seed: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int, int, int, int]]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    x, y = seed
    label = int(labels[y, x])
    if label <= 0 or label >= count:
        raise RuntimeError(f"seed {seed} is not inside a corridor component")
    left, top, width, height, area = (int(value) for value in stats[label])
    return np.uint8(labels[top : top + height, left : left + width] == label) * 255, (left, top, width, height, area)


def corridor_mask(image: np.ndarray) -> np.ndarray:
    return cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (80, 10, 45), (150, 120, 225))


def paste_mask(shape: tuple[int, int], mask: np.ndarray, x: int, y: int) -> np.ndarray:
    height, width = shape
    result = np.zeros((height, width), dtype=np.uint8)
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + mask.shape[1]), min(height, y + mask.shape[0])
    if left < right and top < bottom:
        result[top:bottom, left:right] = mask[top - y : bottom - y, left - x : right - x]
    return result


def best_vertical_placement(source: np.ndarray, existing: np.ndarray, fixed_x: int) -> tuple[int, int, float, float]:
    best: tuple[int, int, float, float] | None = None
    existing_pixels = int(np.count_nonzero(existing))
    for y in range(-25, 18):
        candidate = paste_mask(existing.shape, source, fixed_x, y) > 0
        intersection = int(np.count_nonzero(candidate & (existing > 0)))
        candidate_pixels = int(np.count_nonzero(candidate))
        dice = 2.0 * intersection / max(1, candidate_pixels + existing_pixels)
        coverage = intersection / max(1, existing_pixels)
        item = (fixed_x, y, dice, coverage)
        if best is None or (dice, coverage) > (best[2], best[3]):
            best = item
    if best is None:
        raise RuntimeError("no overlap placement found")
    return best


def backup_once(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    if source.is_dir():
        shutil.copytree(source, destination)
    else:
        shutil.copy2(source, destination)


def restore_baseline() -> None:
    shutil.copy2(DEBUG_DIR / "nightmare_01_1st_source_before.jpg", SOURCE_PATH)
    shutil.copy2(DEBUG_DIR / "nightmare_01_1st_cache_before.png", CACHE_PATH)
    shutil.copytree(DEBUG_DIR / "processed_before", PROCESSED_DIR, dirs_exist_ok=True)


def update_first_floor_coordinates(y_offset: int) -> None:
    path = ROOT / "config" / "nightmare_floor_transition_links.json"
    data = json.loads((DEBUG_DIR / "nightmare_floor_transition_links.json.before").read_text(encoding="utf-8"))
    links = data["maps"]["nightmare_01"]
    for pair in links.get("b1_1st", []):
        pair["1st"][1] += y_offset
    for pair in links.get("1st_2nd", []):
        pair["1st"][1] += y_offset
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    backup_once(SOURCE_PATH, DEBUG_DIR / "nightmare_01_1st_source_before.jpg")
    backup_once(CACHE_PATH, DEBUG_DIR / "nightmare_01_1st_cache_before.png")
    backup_once(PROCESSED_DIR, DEBUG_DIR / "processed_before")
    backup_once(ROOT / "config" / "nightmare_floor_transition_links.json", DEBUG_DIR / "nightmare_floor_transition_links.json.before")
    restore_baseline()

    template = imread_unicode(CACHE_PATH)
    roi = imread_unicode(ROI_DIR / "input_roi.png")
    if template is None or roi is None:
        raise RuntimeError("cannot read template or latest ROI")
    runtime_config = json.loads((ROI_DIR / "config_runtime.json").read_text(encoding="utf-8"))
    segmentation = segment_map(roi, runtime_config, ignore_mask=build_static_ignore_mask(roi.shape, runtime_config), infer_known_background=False)
    roi_component, roi_bounds = component_at(segmentation.corridor_mask, ROI_CORRIDOR_SEED)
    template_component, template_bounds = component_at(corridor_mask(template), TEMPLATE_CORRIDOR_SEED)
    # The template's visible side walls determine the corridor width exactly.
    # The ROI component supplies the previously clipped vertical extent only;
    # its colour segmentation includes antialiased wall pixels and is wider.
    scaled = cv2.resize(
        roi_component,
        (
            template_bounds[2],
            max(1, int(round(roi_component.shape[0] * CONFIRMED_SCALE))),
        ),
        interpolation=cv2.INTER_NEAREST,
    )
    existing = np.zeros(template.shape[:2], dtype=np.uint8)
    x, y, width, height, _ = template_bounds
    existing[y : y + height, x : x + width] = template_component
    placement_x, placement_y, dice, coverage = best_vertical_placement(scaled, existing, template_bounds[0])
    if placement_y >= 0:
        raise RuntimeError(f"geometry does not require top extension: y={placement_y}")

    y_offset = -placement_y + TOP_MARGIN
    old_height, old_width = template.shape[:2]
    repaired = np.zeros((old_height + y_offset, old_width, 3), dtype=np.uint8)
    repaired[y_offset : y_offset + old_height] = template
    full = paste_mask(repaired.shape[:2], scaled, placement_x, placement_y + y_offset)
    added_canvas = np.zeros_like(full)
    added_canvas[:y_offset, :] = 255
    new_pixels = (full > 0) & (added_canvas > 0)
    seam_band = np.zeros_like(full)
    seam_band[max(0, y_offset - 2) : y_offset + 3, :] = 255
    seam_corrections = (full > 0) & (seam_band > 0) & ~new_pixels

    existing_full = np.zeros_like(full)
    existing_full[y_offset + y : y_offset + y + height, x : x + width] = template_component
    fill = np.median(repaired[existing_full > 0], axis=0).astype(np.uint8)
    repaired[new_pixels | seam_corrections] = fill

    outline = np.zeros_like(full)
    contours, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(outline, contours, -1, 255, 1, cv2.LINE_8)
    outline[(added_canvas == 0) & (seam_band == 0)] = 0
    outline[max(0, y_offset - 1) : y_offset + 2, :] = 0
    repaired[outline > 0] = (198, 190, 188)

    old_region = repaired[y_offset : y_offset + old_height]
    allowed = seam_corrections[y_offset : y_offset + old_height]
    unexpected = np.any(old_region != template, axis=2) & ~allowed
    if np.any(unexpected):
        raise RuntimeError(f"unexpected existing-pixel changes: {int(np.count_nonzero(unexpected))}")

    if not imwrite_unicode(CACHE_PATH, repaired):
        raise RuntimeError(f"cannot write {CACHE_PATH}")
    ok, encoded = cv2.imencode(".jpg", repaired, [cv2.IMWRITE_JPEG_QUALITY, 100])
    if not ok:
        raise RuntimeError(f"cannot encode {SOURCE_PATH}")
    encoded.tofile(str(SOURCE_PATH))
    preprocess_template(CACHE_PATH, nightmare_preprocess_config(), PROCESSED_DIR.parent)
    update_first_floor_coordinates(y_offset)

    report = {
        "version": 1,
        "method": "latest_roi_fixed_scale_corridor_geometry",
        "map_id": "nightmare_01_1st",
        "confirmed_scale": CONFIRMED_SCALE,
        "source_roi": str(ROI_DIR / "input_roi.png"),
        "roi_corridor_bounds": list(roi_bounds),
        "scaled_corridor_size": [scaled.shape[1], scaled.shape[0]],
        "horizontal_constraint": "template_visible_corridor_side_walls",
        "template_visible_bounds": list(template_bounds),
        "placement_before_canvas_offset": [placement_x, placement_y],
        "canvas_offset": [0, y_offset],
        "old_size": [old_width, old_height],
        "new_size": [old_width, repaired.shape[0]],
        "overlap_dice": dice,
        "visible_template_coverage": coverage,
        "new_corridor_pixels": int(np.count_nonzero(new_pixels)),
        "seam_correction_pixels": int(np.count_nonzero(seam_corrections)),
        "unexpected_old_template_changes": int(np.count_nonzero(unexpected)),
    }
    (DEBUG_DIR / "repair_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
