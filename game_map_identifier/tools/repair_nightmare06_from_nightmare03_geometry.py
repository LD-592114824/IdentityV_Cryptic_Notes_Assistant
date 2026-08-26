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


WORKSPACE = Path(r"C:\Users\LD\Desktop\摸金工具")
SOURCE_TEMPLATE = WORKSPACE / "nightmare_maps" / "clean_template" / "3" / "1楼.jpg"
TARGET_TEMPLATE_ROOT = WORKSPACE / "nightmare_maps" / "clean_template" / "6"
CACHE_ROOT = LOCALIZER / "templates_nightmare_clean"
PROCESSED_ROOT = LOCALIZER / "templates_processed"
DEBUG_ROOT = ROOT / "assets" / "debug" / "nightmare_06_clipped_room_repair"

SOURCE_SCALE = 0.830425024032593
CASES = {
    "1st": {
        "target_scale": 0.80759996175766,
        "source_seed": (578, 195),
        "target_seed": (512, 60),
        "flip_horizontal": False,
        "x_range": range(422, 438),
        "y_range": range(-42, -12),
        "margin": 16,
        "source_file": TARGET_TEMPLATE_ROOT / "1楼.jpg",
    },
    "2nd": {
        "target_scale": 0.815700113773346,
        "source_seed": (206, 404),
        "target_seed": (49, 690),
        "flip_horizontal": True,
        "x_range": range(-20, 7),
        # At the old canvas edge, the visible six-layout upper and lower
        # slopes meet at y=655 and y=715. The corresponding column of the
        # scaled, mirrored source spans local y=26..86, fixing y at 629.
        # This is a boundary-to-boundary constraint, not an area fit.
        "y_range": range(629, 630),
        "margin": 16,
        "source_file": TARGET_TEMPLATE_ROOT / "2楼.jpg",
    },
}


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


def room_mask(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (5, 25, 35), (30, 210, 220))


def component_at(mask: np.ndarray, seed: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int, int, int, int]]:
    label_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    x, y = seed
    label = int(labels[y, x])
    if label <= 0 or label >= label_count:
        raise RuntimeError(f"room seed {seed} is not in a room component")
    left, top, width, height, area = (int(value) for value in stats[label])
    return (
        np.uint8(labels[top : top + height, left : left + width] == label) * 255,
        (left, top, width, height, area),
    )


def paste_mask(canvas_shape: tuple[int, int], mask: np.ndarray, x: int, y: int) -> np.ndarray:
    height, width = canvas_shape
    result = np.zeros((height, width), dtype=np.uint8)
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + mask.shape[1]), min(height, y + mask.shape[0])
    if left < right and top < bottom:
        result[top:bottom, left:right] = mask[top - y : bottom - y, left - x : right - x]
    return result


def best_placement(
    reference: np.ndarray,
    observed: np.ndarray,
    x_range: range,
    y_range: range,
) -> tuple[int, int, float, float]:
    target_pixels = int(np.count_nonzero(observed))
    best: tuple[int, int, float, float] | None = None
    for x in x_range:
        for y in y_range:
            candidate = paste_mask(observed.shape, reference, x, y) > 0
            target = observed > 0
            intersection = int(np.count_nonzero(candidate & target))
            candidate_pixels = int(np.count_nonzero(candidate))
            dice = 2.0 * intersection / max(1, candidate_pixels + target_pixels)
            coverage = intersection / max(1, target_pixels)
            item = (x, y, dice, coverage)
            if best is None or (dice, coverage) > (best[2], best[3]):
                best = item
    if best is None:
        raise RuntimeError("no feasible reference-room placement")
    return best


def restore_originals(floor: str, source_file: Path, cache: Path, processed: Path) -> None:
    map_id = f"nightmare_06_{floor}"
    shutil.copy2(DEBUG_ROOT / f"{map_id}_source_before.jpg", source_file)
    shutil.copy2(DEBUG_ROOT / f"{map_id}_cache_before.png", cache)
    shutil.copytree(DEBUG_ROOT / f"{map_id}_processed_before", processed, dirs_exist_ok=True)


def repair_floor(floor: str, case: dict, source_room: np.ndarray) -> dict:
    map_id = f"nightmare_06_{floor}"
    cache = CACHE_ROOT / f"{map_id}.png"
    processed = PROCESSED_ROOT / map_id
    restore_originals(floor, case["source_file"], cache, processed)
    target = imread_unicode(cache)
    if target is None:
        raise RuntimeError(f"cannot read {cache}")

    scale_ratio = float(case["target_scale"]) / SOURCE_SCALE
    if case["flip_horizontal"]:
        source_room = cv2.flip(source_room, 1)
    scaled_size = (
        max(1, int(round(source_room.shape[1] * scale_ratio))),
        max(1, int(round(source_room.shape[0] * scale_ratio))),
    )
    scaled_room = cv2.resize(source_room, scaled_size, interpolation=cv2.INTER_NEAREST)
    observed_room, observed_stats = component_at(room_mask(target), case["target_seed"])
    placement_x, placement_y, dice, coverage = best_placement(
        scaled_room,
        paste_mask(target.shape[:2], observed_room, observed_stats[0], observed_stats[1]),
        case["x_range"],
        case["y_range"],
    )

    offset_x = max(0, -placement_x)
    offset_y = max(0, -placement_y)
    if offset_x:
        offset_x += int(case["margin"])
    if offset_y:
        offset_y += int(case["margin"])
    height, width = target.shape[:2]
    repaired = np.zeros((height + offset_y, width + offset_x, 3), dtype=np.uint8)
    repaired[offset_y : offset_y + height, offset_x : offset_x + width] = target

    full_room = paste_mask(repaired.shape[:2], scaled_room, placement_x + offset_x, placement_y + offset_y)
    added_canvas = np.zeros_like(full_room)
    if offset_x:
        added_canvas[:, :offset_x] = 255
    if offset_y:
        added_canvas[:offset_y, :] = 255
    new_pixels = (full_room > 0) & (added_canvas > 0)
    # The clipped template retains a 1px-3px outline on the old canvas edge.
    # Once the source room proves that edge is interior, replace only this
    # narrow seam band; it removes the artificial divider without touching
    # any unrelated source geometry.
    seam_band = np.zeros_like(full_room)
    if offset_x:
        seam_band[:, max(0, offset_x - 2) : offset_x + 3] = 255
    if offset_y:
        seam_band[max(0, offset_y - 2) : offset_y + 3, :] = 255
    seam_corrections = (full_room > 0) & (seam_band > 0) & ~new_pixels

    observed_full = paste_mask(repaired.shape[:2], observed_room, observed_stats[0] + offset_x, observed_stats[1] + offset_y)
    fill_pixels = repaired[observed_full > 0]
    fill = np.median(fill_pixels, axis=0).astype(np.uint8)
    repaired[new_pixels | seam_corrections] = fill

    # The source-room mask supplies the boundary geometry; only draw the part
    # which was outside the old canvas, so every old source pixel stays intact.
    missing_outline = np.zeros_like(full_room)
    contours, _ = cv2.findContours(full_room, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(missing_outline, contours, -1, 255, 1, cv2.LINE_8)
    missing_outline[(added_canvas == 0) & (seam_band == 0)] = 0
    if offset_x:
        missing_outline[:, offset_x - 1 : offset_x + 2] = 0
    if offset_y:
        missing_outline[offset_y - 1 : offset_y + 2, :] = 0
    repaired[missing_outline > 0] = (198, 190, 188)

    if not imwrite_unicode(cache, repaired):
        raise RuntimeError(f"cannot write {cache}")
    encoded_ok, encoded = cv2.imencode(".jpg", repaired, [cv2.IMWRITE_JPEG_QUALITY, 100])
    if not encoded_ok:
        raise RuntimeError(f"cannot encode {case['source_file']}")
    encoded.tofile(str(case["source_file"]))
    preprocess_template(cache, nightmare_preprocess_config(), PROCESSED_ROOT)

    restored_region = repaired[offset_y : offset_y + height, offset_x : offset_x + width]
    allowed_old_changes = seam_corrections[offset_y : offset_y + height, offset_x : offset_x + width]
    unexpected_old_changes = np.any(restored_region != target, axis=2) & ~allowed_old_changes
    return {
        "map_id": map_id,
        "source_scale": SOURCE_SCALE,
        "target_scale": case["target_scale"],
        "scale_ratio": scale_ratio,
        "source_room_size": [source_room.shape[1], source_room.shape[0]],
        "scaled_room_size": [scaled_room.shape[1], scaled_room.shape[0]],
        "placement_before_canvas_offset": [placement_x, placement_y],
        "canvas_offset": [offset_x, offset_y],
        "old_size": [width, height],
        "new_size": [repaired.shape[1], repaired.shape[0]],
        "new_room_pixels": int(np.count_nonzero(new_pixels)),
        "seam_correction_pixels": int(np.count_nonzero(seam_corrections)),
        "overlap_dice": dice,
        "unexpected_old_template_changes": int(np.count_nonzero(unexpected_old_changes)),
    }


def restore_and_update_coordinates(repairs: dict[str, dict]) -> None:
    transitions_path = ROOT / "config" / "nightmare_floor_transition_links.json"
    side_door_path = ROOT / "config" / "nightmare_second_floor_side_door_entry_points.json"
    transitions = json.loads((DEBUG_ROOT / "nightmare_floor_transition_links.json.before").read_text(encoding="utf-8"))
    side_doors = json.loads((DEBUG_ROOT / "nightmare_second_floor_side_door_entry_points.json.before").read_text(encoding="utf-8"))
    first_y = repairs["1st"]["canvas_offset"][1]
    second_x = repairs["2nd"]["canvas_offset"][0]
    links = transitions["maps"]["nightmare_06"]
    for pair in links.get("b1_1st", []):
        pair["1st"][1] += first_y
    for pair in links.get("1st_2nd", []):
        pair["1st"][1] += first_y
        pair["2nd"][0] += second_x
    for point in side_doors["maps"]["nightmare_06"]:
        point[0] += second_x
    transitions_path.write_text(json.dumps(transitions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    side_door_path.write_text(json.dumps(side_doors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    source_image = imread_unicode(SOURCE_TEMPLATE)
    if source_image is None:
        raise RuntimeError(f"cannot read {SOURCE_TEMPLATE}")
    source_mask = room_mask(source_image)
    source_rooms = {
        floor: component_at(source_mask, case["source_seed"])[0]
        for floor, case in CASES.items()
    }
    repairs = {floor: repair_floor(floor, case, source_rooms[floor]) for floor, case in CASES.items()}
    restore_and_update_coordinates(repairs)
    report = {"version": 2, "method": "scaled_layout_03_geometry", "repairs": list(repairs.values())}
    (DEBUG_ROOT / "repair_report_layout03_geometry.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
