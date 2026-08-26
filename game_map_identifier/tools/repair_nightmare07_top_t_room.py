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


SOURCE_PATH = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\clean_template\7\1楼.jpg")
CACHE_PATH = LOCALIZER / "templates_nightmare_clean" / "nightmare_07_1st.png"
PROCESSED_DIR = LOCALIZER / "templates_processed" / "nightmare_07_1st"
DEBUG_DIR = ROOT / "assets" / "debug" / "nightmare_07_1st_top_t_repair"
ROI_DIR = ROOT / "assets" / "debug" / "semantic_cv_location" / "20260822_175610_762_nightmare_07_1st"
CONFIRMED_SCALE = 0.8273461397583486

# Seeds select the fully exposed T room in the newest ROI and its clipped
# counterpart at the top of the clean template.
ROI_T_ROOM_SEED = (736, 480)
TEMPLATE_T_ROOM_SEED = (300, 60)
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


def brown_room_mask(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (5, 25, 35), (30, 210, 220))


def component_at(mask: np.ndarray, seed: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int, int, int, int]]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    x, y = seed
    label = int(labels[y, x])
    if label <= 0 or label >= count:
        raise RuntimeError(f"seed {seed} is not inside a room component")
    left, top, width, height, area = (int(value) for value in stats[label])
    return np.uint8(labels[top : top + height, left : left + width] == label) * 255, (left, top, width, height, area)


def paste_mask(shape: tuple[int, int], room: np.ndarray, x: int, y: int) -> np.ndarray:
    height, width = shape
    result = np.zeros((height, width), dtype=np.uint8)
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + room.shape[1]), min(height, y + room.shape[0])
    if left < right and top < bottom:
        result[top:bottom, left:right] = room[top - y : bottom - y, left - x : right - x]
    return result


def best_placement(room: np.ndarray, existing: np.ndarray, target_bounds: tuple[int, int, int, int, int]) -> tuple[int, int, float, float]:
    target_x, target_y, target_w, _target_h, _target_area = target_bounds
    best: tuple[int, int, float, float] | None = None
    target_pixels = int(np.count_nonzero(existing))
    for x in range(target_x - 12, target_x + 13):
        for y in range(-32, 13):
            candidate = paste_mask(existing.shape, room, x, y) > 0
            intersection = int(np.count_nonzero(candidate & (existing > 0)))
            candidate_pixels = int(np.count_nonzero(candidate))
            dice = 2.0 * intersection / max(1, candidate_pixels + target_pixels)
            coverage = intersection / max(1, target_pixels)
            item = (x, y, dice, coverage)
            if best is None or (dice, coverage) > (best[2], best[3]):
                best = item
    if best is None:
        raise RuntimeError("no room placement candidate")
    return best


def restore_baseline() -> None:
    shutil.copy2(DEBUG_DIR / "nightmare_07_1st_source_before.jpg", SOURCE_PATH)
    shutil.copy2(DEBUG_DIR / "nightmare_07_1st_cache_before.png", CACHE_PATH)
    shutil.copytree(DEBUG_DIR / "processed_before", PROCESSED_DIR, dirs_exist_ok=True)


def backup_baseline() -> None:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    source_backup = DEBUG_DIR / "nightmare_07_1st_source_before.jpg"
    cache_backup = DEBUG_DIR / "nightmare_07_1st_cache_before.png"
    processed_backup = DEBUG_DIR / "processed_before"
    transition_backup = DEBUG_DIR / "nightmare_floor_transition_links.json.before"
    if not source_backup.exists():
        shutil.copy2(SOURCE_PATH, source_backup)
    if not cache_backup.exists():
        shutil.copy2(CACHE_PATH, cache_backup)
    if not processed_backup.exists():
        shutil.copytree(PROCESSED_DIR, processed_backup)
    if not transition_backup.exists():
        shutil.copy2(ROOT / "config" / "nightmare_floor_transition_links.json", transition_backup)


def update_transition_coordinates(y_offset: int) -> None:
    path = ROOT / "config" / "nightmare_floor_transition_links.json"
    transitions = json.loads((DEBUG_DIR / "nightmare_floor_transition_links.json.before").read_text(encoding="utf-8"))
    links = transitions["maps"]["nightmare_07"]
    for pair in links.get("b1_1st", []):
        pair["1st"][1] += y_offset
    for pair in links.get("1st_2nd", []):
        pair["1st"][1] += y_offset
    path.write_text(json.dumps(transitions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    backup_baseline()
    restore_baseline()
    template = imread_unicode(CACHE_PATH)
    roi = imread_unicode(ROI_DIR / "input_roi.png")
    if template is None or roi is None:
        raise RuntimeError("cannot read the current template or latest localization ROI")

    runtime_config = json.loads((ROI_DIR / "config_runtime.json").read_text(encoding="utf-8"))
    segmentation = segment_map(
        roi,
        runtime_config,
        ignore_mask=build_static_ignore_mask(roi.shape, runtime_config),
        infer_known_background=False,
    )
    roi_room, roi_stats = component_at(segmentation.room_mask, ROI_T_ROOM_SEED)
    scaled_size = (
        max(1, int(round(roi_room.shape[1] * CONFIRMED_SCALE))),
        max(1, int(round(roi_room.shape[0] * CONFIRMED_SCALE))),
    )
    scaled_room = cv2.resize(roi_room, scaled_size, interpolation=cv2.INTER_NEAREST)

    template_room, template_stats = component_at(brown_room_mask(template), TEMPLATE_T_ROOM_SEED)
    observed = np.zeros(template.shape[:2], dtype=np.uint8)
    tx, ty, tw, th, _ = template_stats
    observed[ty : ty + th, tx : tx + tw] = template_room
    room_x, room_y, dice, coverage = best_placement(scaled_room, observed, template_stats)
    if room_y >= 0:
        raise RuntimeError(f"ROI geometry does not require a top expansion (best y={room_y})")

    y_offset = -room_y + TOP_MARGIN
    height, width = template.shape[:2]
    repaired = np.zeros((height + y_offset, width, 3), dtype=np.uint8)
    repaired[y_offset : y_offset + height] = template
    full_room = paste_mask(repaired.shape[:2], scaled_room, room_x, room_y + y_offset)
    new_canvas = np.zeros_like(full_room)
    new_canvas[:y_offset, :] = 255
    new_pixels = (full_room > 0) & (new_canvas > 0)

    seam_band = np.zeros_like(full_room)
    seam_band[max(0, y_offset - 2) : y_offset + 3, :] = 255
    seam_corrections = (full_room > 0) & (seam_band > 0) & ~new_pixels
    existing_full = paste_mask(repaired.shape[:2], template_room, tx, ty + y_offset)
    fill = np.median(repaired[existing_full > 0], axis=0).astype(np.uint8)
    repaired[new_pixels | seam_corrections] = fill

    outline = np.zeros_like(full_room)
    contours, _ = cv2.findContours(full_room, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(outline, contours, -1, 255, 1, cv2.LINE_8)
    outline[(new_canvas == 0) & (seam_band == 0)] = 0
    outline[max(0, y_offset - 1) : y_offset + 2, :] = 0
    repaired[outline > 0] = (198, 190, 188)

    old_region = repaired[y_offset : y_offset + height]
    allowed_changes = seam_corrections[y_offset : y_offset + height]
    unexpected_changes = np.any(old_region != template, axis=2) & ~allowed_changes
    if np.any(unexpected_changes):
        raise RuntimeError(f"unexpected changes in {int(np.count_nonzero(unexpected_changes))} existing template pixels")

    if not imwrite_unicode(CACHE_PATH, repaired):
        raise RuntimeError(f"cannot write {CACHE_PATH}")
    encoded_ok, encoded = cv2.imencode(".jpg", repaired, [cv2.IMWRITE_JPEG_QUALITY, 100])
    if not encoded_ok:
        raise RuntimeError(f"cannot encode {SOURCE_PATH}")
    encoded.tofile(str(SOURCE_PATH))
    preprocess_template(CACHE_PATH, nightmare_preprocess_config(), PROCESSED_DIR.parent)
    update_transition_coordinates(y_offset)

    report = {
        "version": 1,
        "method": "latest_roi_fixed_scale_geometry",
        "map_id": "nightmare_07_1st",
        "confirmed_scale": CONFIRMED_SCALE,
        "source_roi": str(ROI_DIR / "input_roi.png"),
        "roi_room_bounds": list(roi_stats),
        "scaled_room_size": [scaled_room.shape[1], scaled_room.shape[0]],
        "template_visible_bounds": list(template_stats),
        "placement_before_canvas_offset": [room_x, room_y],
        "canvas_offset": [0, y_offset],
        "old_size": [width, height],
        "new_size": [width, repaired.shape[0]],
        "overlap_dice": dice,
        "visible_template_coverage": coverage,
        "new_room_pixels": int(np.count_nonzero(new_pixels)),
        "seam_correction_pixels": int(np.count_nonzero(seam_corrections)),
        "unexpected_old_template_changes": int(np.count_nonzero(unexpected_changes)),
    }
    (DEBUG_DIR / "repair_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
