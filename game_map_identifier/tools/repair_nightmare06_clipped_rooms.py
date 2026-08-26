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

from src.template_preprocessor import preprocess_template
from src.utils import imread_unicode, imwrite_unicode, load_yaml


SOURCE_ROOT = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\clean_template\6")
CACHE_ROOT = LOCALIZER / "templates_nightmare_clean"
PROCESSED_ROOT = LOCALIZER / "templates_processed"
DEBUG_ROOT = ROOT / "assets" / "debug" / "nightmare_06_clipped_room_repair"

CASES = {
    "2nd": {
        "scale": 0.815700113773346,
        "roi_dir": ROOT / "assets/debug/semantic_cv_location/20260822_154534_879_nightmare_06_2nd",
        "roi_component_rank": 2,
        "target_xy": (-7, 642),
        "offset": (23, 0),
        "source": SOURCE_ROOT / "2楼.jpg",
    },
    "1st": {
        "scale": 0.8075999617576599,
        "roi_dir": ROOT / "assets/debug/semantic_cv_location/20260822_154926_133_nightmare_06_1st",
        "roi_component_rank": 1,
        "target_xy": (430, -15),
        "offset": (0, 31),
        "source": SOURCE_ROOT / "1楼.jpg",
    },
}


def nightmare_preprocess_config() -> dict:
    cfg = copy.deepcopy(load_yaml(LOCALIZER / "config.yaml"))
    prep = cfg.setdefault("preprocess", {})
    prep.update(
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
    return cfg


def roi_room(case: dict) -> tuple[np.ndarray, np.ndarray]:
    roi = imread_unicode(case["roi_dir"] / "input_roi.png")
    config = json.loads((case["roi_dir"] / "config_runtime.json").read_text(encoding="utf-8"))
    from src.color_segmenter import segment_map
    from src.ignore_regions import build_static_ignore_mask

    segmentation = segment_map(
        roi,
        config,
        ignore_mask=build_static_ignore_mask(roi.shape, config),
        infer_known_background=False,
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(segmentation.room_mask, 8)
    order = sorted(range(1, count), key=lambda index: int(stats[index, cv2.CC_STAT_AREA]), reverse=True)
    label = order[int(case["roi_component_rank"])]
    x, y, width, height = (int(value) for value in stats[label, :4])
    mask = np.uint8(labels[y : y + height, x : x + width] == label) * 255
    color = roi[y : y + height, x : x + width].copy()
    scaled_size = (
        max(1, int(round(width * float(case["scale"])))),
        max(1, int(round(height * float(case["scale"])))),
    )
    return (
        cv2.resize(mask, scaled_size, interpolation=cv2.INTER_NEAREST),
        cv2.resize(color, scaled_size, interpolation=cv2.INTER_LINEAR),
    )


def repair_one(floor: str, case: dict) -> dict:
    map_id = f"nightmare_06_{floor}"
    cache = CACHE_ROOT / f"{map_id}.png"
    image = imread_unicode(cache)
    if image is None:
        raise RuntimeError(f"cannot read {cache}")
    offset_x, offset_y = case["offset"]
    new_height = image.shape[0] + offset_y
    new_width = image.shape[1] + offset_x
    repaired = np.zeros((new_height, new_width, 3), dtype=np.uint8)
    repaired[offset_y : offset_y + image.shape[0], offset_x : offset_x + image.shape[1]] = image

    mask, roi_color = roi_room(case)
    target_x, target_y = case["target_xy"]
    paste_x, paste_y = target_x + offset_x, target_y + offset_y
    full_mask = np.zeros((new_height, new_width), dtype=np.uint8)
    full_color = np.zeros_like(repaired)
    full_mask[paste_y : paste_y + mask.shape[0], paste_x : paste_x + mask.shape[1]] = mask
    full_color[paste_y : paste_y + mask.shape[0], paste_x : paste_x + mask.shape[1]] = roi_color

    # Only synthesize pixels in the newly added canvas. Existing source pixels
    # are shifted verbatim and remain authoritative.
    added_canvas = np.zeros_like(full_mask)
    if offset_x:
        added_canvas[:, :offset_x] = 255
    if offset_y:
        added_canvas[:offset_y, :] = 255
    missing = (full_mask > 0) & (added_canvas > 0)

    # Use a clean texture sampled from the same target template room rather
    # than fog-shaded ROI colors; the ROI supplies geometry only.
    old_room_mask = imread_unicode(PROCESSED_ROOT / map_id / "room_mask.png", cv2.IMREAD_GRAYSCALE)
    known = (old_room_mask > 0) & (np.max(image, axis=2) > 45)
    texture_pixels = image[known]
    fill = np.median(texture_pixels, axis=0).astype(np.uint8) if len(texture_pixels) else np.array([95, 82, 76], np.uint8)
    repaired[missing] = fill

    contour_mask = np.uint8(missing) * 255
    contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Draw only missing outer boundaries. Do not draw the canvas seam where
    # the synthesized shape joins authoritative old pixels.
    for contour in contours:
        outline = np.zeros_like(contour_mask)
        cv2.drawContours(outline, [contour], -1, 255, 1, cv2.LINE_8)
        if offset_x:
            outline[:, offset_x - 1 : offset_x + 2] = 0
        if offset_y:
            outline[offset_y - 1 : offset_y + 2, :] = 0
        repaired[outline > 0] = (198, 190, 188)

    if not imwrite_unicode(cache, repaired):
        raise RuntimeError(f"cannot write {cache}")
    ok, encoded = cv2.imencode(".jpg", repaired, [cv2.IMWRITE_JPEG_QUALITY, 100])
    if not ok:
        raise RuntimeError(f"cannot encode {case['source']}")
    encoded.tofile(str(case["source"]))
    preprocess_template(cache, nightmare_preprocess_config(), PROCESSED_ROOT)
    return {
        "map_id": map_id,
        "confirmed_scale": case["scale"],
        "source_roi": str(case["roi_dir"] / "input_roi.png"),
        "roi_component_rank": case["roi_component_rank"],
        "inferred_target_xy_before_canvas_offset": list(case["target_xy"]),
        "canvas_offset": list(case["offset"]),
        "old_size": [image.shape[1], image.shape[0]],
        "new_size": [new_width, new_height],
        "scaled_room_size": [mask.shape[1], mask.shape[0]],
        "newly_synthesized_pixels": int(np.count_nonzero(missing)),
    }


def update_coordinates() -> None:
    transitions_path = ROOT / "config" / "nightmare_floor_transition_links.json"
    transitions = json.loads(transitions_path.read_text(encoding="utf-8"))
    map_data = transitions["maps"]["nightmare_06"]
    for pair in map_data.get("b1_1st", []):
        pair["1st"][1] += 31
    for pair in map_data.get("1st_2nd", []):
        pair["1st"][1] += 31
        pair["2nd"][0] += 23
    transitions_path.write_text(json.dumps(transitions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    side_path = ROOT / "config" / "nightmare_second_floor_side_door_entry_points.json"
    side = json.loads(side_path.read_text(encoding="utf-8"))
    for point in side["maps"]["nightmare_06"]:
        point[0] += 23
    side_path.write_text(json.dumps(side, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    DEBUG_ROOT.mkdir(parents=True, exist_ok=True)
    for floor, case in CASES.items():
        map_id = f"nightmare_06_{floor}"
        source_backup = DEBUG_ROOT / f"{map_id}_source_before.jpg"
        cache_backup = DEBUG_ROOT / f"{map_id}_cache_before.png"
        processed_backup = DEBUG_ROOT / f"{map_id}_processed_before"
        if not source_backup.exists():
            shutil.copy2(case["source"], source_backup)
        if not cache_backup.exists():
            shutil.copy2(CACHE_ROOT / f"{map_id}.png", cache_backup)
        if not processed_backup.exists():
            shutil.copytree(PROCESSED_ROOT / map_id, processed_backup)
    for name in ("nightmare_floor_transition_links.json", "nightmare_second_floor_side_door_entry_points.json"):
        backup = DEBUG_ROOT / f"{name}.before"
        if not backup.exists():
            shutil.copy2(ROOT / "config" / name, backup)

    reports = [repair_one(floor, case) for floor, case in CASES.items()]
    update_coordinates()
    (DEBUG_ROOT / "repair_report.json").write_text(
        json.dumps({"version": 1, "repairs": reports}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(reports, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
