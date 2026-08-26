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
CACHE_ROOT = LOCALIZER / "templates_nightmare_clean"
PROCESSED_ROOT = LOCALIZER / "templates_processed"
DEBUG_ROOT = ROOT / "assets" / "debug" / "canvas_boundary_edge_repairs_20260822"
PADDING = 16
OUTLINE = (198, 190, 188)

CASES = {
    "nightmare_10_1st": {
        "raw_path": WORKSPACE / "nightmare_maps" / "clean_template" / "10" / "1楼.jpg",
        "side": "bottom",
        "span": (325, 378),
        "coordinate_shift": None,
    },
    "nightmare_05_2nd": {
        "raw_path": WORKSPACE / "nightmare_maps" / "clean_template" / "5" / "2楼.png",
        "side": "top",
        "span": (295, 494),
        "coordinate_shift": "nightmare_05",
    },
    "nightmare_03_2nd": {
        "raw_path": WORKSPACE / "nightmare_maps" / "clean_template" / "3" / "2楼.jpg",
        "side": "top",
        "span": (287, 463),
        "coordinate_shift": "nightmare_03",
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


def backup_once(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    if source.is_dir():
        shutil.copytree(source, destination)
    else:
        shutil.copy2(source, destination)


def backup_and_restore_baseline(map_id: str, case: dict) -> None:
    cache = CACHE_ROOT / f"{map_id}.png"
    processed = PROCESSED_ROOT / map_id
    backup_once(case["raw_path"], DEBUG_ROOT / f"{map_id}_source_before{case['raw_path'].suffix}")
    backup_once(cache, DEBUG_ROOT / f"{map_id}_cache_before.png")
    backup_once(processed, DEBUG_ROOT / f"{map_id}_processed_before")
    source_backup = DEBUG_ROOT / f"{map_id}_source_before{case['raw_path'].suffix}"
    shutil.copy2(source_backup, case["raw_path"])
    shutil.copy2(DEBUG_ROOT / f"{map_id}_cache_before.png", cache)
    shutil.copytree(DEBUG_ROOT / f"{map_id}_processed_before", processed, dirs_exist_ok=True)


def expand_and_restore_edge(image: np.ndarray, side: str, span: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    height, width = image.shape[:2]
    left, right = span
    if side == "top":
        repaired = np.zeros((height + PADDING, width, 3), dtype=np.uint8)
        repaired[PADDING:] = image
        boundary_y = PADDING
        repaired[boundary_y, left : right + 1] = OUTLINE
        return repaired, (0, PADDING)
    if side == "bottom":
        repaired = np.zeros((height + PADDING, width, 3), dtype=np.uint8)
        repaired[:height] = image
        boundary_y = height - 1
        repaired[boundary_y, left : right + 1] = OUTLINE
        return repaired, (0, 0)
    raise ValueError(f"unsupported side: {side}")


def update_second_floor_coordinates(map_ids: set[str]) -> None:
    transitions_path = ROOT / "config" / "nightmare_floor_transition_links.json"
    side_door_path = ROOT / "config" / "nightmare_second_floor_side_door_entry_points.json"
    transition_backup = DEBUG_ROOT / "nightmare_floor_transition_links.json.before"
    side_backup = DEBUG_ROOT / "nightmare_second_floor_side_door_entry_points.json.before"
    backup_once(transitions_path, transition_backup)
    backup_once(side_door_path, side_backup)
    transitions = json.loads(transition_backup.read_text(encoding="utf-8"))
    side_doors = json.loads(side_backup.read_text(encoding="utf-8"))
    for map_id in map_ids:
        for pair in transitions["maps"][map_id].get("1st_2nd", []):
            pair["2nd"][1] += PADDING
        for point in side_doors["maps"].get(map_id, []):
            point[1] += PADDING
    transitions_path.write_text(json.dumps(transitions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    side_door_path.write_text(json.dumps(side_doors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    DEBUG_ROOT.mkdir(parents=True, exist_ok=True)
    config = nightmare_preprocess_config()
    reports = []
    shifted_second_floor_maps: set[str] = set()
    for map_id, case in CASES.items():
        backup_and_restore_baseline(map_id, case)
        cache = CACHE_ROOT / f"{map_id}.png"
        image = imread_unicode(cache)
        if image is None:
            raise RuntimeError(f"cannot read {cache}")
        repaired, offset = expand_and_restore_edge(image, case["side"], case["span"])
        if not imwrite_unicode(cache, repaired):
            raise RuntimeError(f"cannot write {cache}")
        if case["raw_path"].suffix.lower() in {".jpg", ".jpeg"}:
            ok, encoded = cv2.imencode(".jpg", repaired, [cv2.IMWRITE_JPEG_QUALITY, 100])
        else:
            ok, encoded = cv2.imencode(".png", repaired)
        if not ok:
            raise RuntimeError(f"cannot encode {case['raw_path']}")
        encoded.tofile(str(case["raw_path"]))
        preprocess_template(cache, config, PROCESSED_ROOT)
        if case["coordinate_shift"]:
            shifted_second_floor_maps.add(case["coordinate_shift"])
        reports.append(
            {
                "map_id": map_id,
                "side": case["side"],
                "boundary_span": list(case["span"]),
                "canvas_offset": list(offset),
                "old_size": [image.shape[1], image.shape[0]],
                "new_size": [repaired.shape[1], repaired.shape[0]],
                "scale_changed": False,
            }
        )
    update_second_floor_coordinates(shifted_second_floor_maps)
    report = {"version": 1, "padding": PADDING, "repairs": reports}
    (DEBUG_ROOT / "repair_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
