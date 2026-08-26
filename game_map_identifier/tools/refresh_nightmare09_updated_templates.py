from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path


IDENTIFIER_ROOT = Path(__file__).resolve().parents[1]
LOCALIZER_ROOT = IDENTIFIER_ROOT.parent / "game_map_localizer"
if str(LOCALIZER_ROOT) not in sys.path:
    sys.path.insert(0, str(LOCALIZER_ROOT))

from src.template_preprocessor import preprocess_template
from src.utils import imread_unicode, imwrite_unicode, load_yaml

WORKSPACE = Path(r"C:\Users\LD\Desktop\摸金工具")
CACHE_ROOT = LOCALIZER_ROOT / "templates_nightmare_clean"
RAW_ROOT = WORKSPACE / "nightmare_maps" / "clean_template" / "9"
PROCESSED_ROOT = LOCALIZER_ROOT / "templates_processed"
DEBUG_ROOT = IDENTIFIER_ROOT / "assets" / "debug" / "nightmare_09_template_refresh_20260822"

FLOORS = {
    "b1": ("nightmare_09_b1.png", "F-1.png"),
    "1st": ("nightmare_09_1st.png", "F1.png"),
    "2nd": ("nightmare_09_2nd.png", "F2.png"),
}


def nightmare_preprocess_config() -> dict:
    config = copy.deepcopy(load_yaml(LOCALIZER_ROOT / "config.yaml"))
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


def main() -> int:
    DEBUG_ROOT.mkdir(parents=True, exist_ok=True)
    transitions_path = IDENTIFIER_ROOT / "config" / "nightmare_floor_transition_links.json"
    side_doors_path = IDENTIFIER_ROOT / "config" / "nightmare_second_floor_side_door_entry_points.json"
    backup_once(RAW_ROOT, DEBUG_ROOT / "raw_templates_before")
    backup_once(PROCESSED_ROOT / "nightmare_09_b1", DEBUG_ROOT / "processed_b1_before")
    backup_once(PROCESSED_ROOT / "nightmare_09_1st", DEBUG_ROOT / "processed_1st_before")
    backup_once(PROCESSED_ROOT / "nightmare_09_2nd", DEBUG_ROOT / "processed_2nd_before")
    backup_once(transitions_path, DEBUG_ROOT / "nightmare_floor_transition_links.before.json")
    backup_once(side_doors_path, DEBUG_ROOT / "nightmare_second_floor_side_door_entry_points.before.json")

    config = nightmare_preprocess_config()
    report: dict[str, object] = {"map_id": "nightmare_09", "floors": {}, "bindings_cleared": False}
    for floor, (cache_name, raw_name) in FLOORS.items():
        cache_path = CACHE_ROOT / cache_name
        image = imread_unicode(cache_path)
        if image is None:
            raise RuntimeError(f"cannot read updated template: {cache_path}")
        raw_path = RAW_ROOT / raw_name
        if not imwrite_unicode(raw_path, image):
            raise RuntimeError(f"cannot write runtime template: {raw_path}")
        preprocess_template(cache_path, config, PROCESSED_ROOT)
        report["floors"][floor] = {
            "cache_path": str(cache_path),
            "runtime_template_path": str(raw_path),
            "size": [int(image.shape[1]), int(image.shape[0])],
        }

    transitions = json.loads(transitions_path.read_text(encoding="utf-8"))
    side_doors = json.loads(side_doors_path.read_text(encoding="utf-8"))
    transitions.setdefault("maps", {})["nightmare_09"] = {"b1_1st": [], "1st_2nd": []}
    side_doors.setdefault("maps", {})["nightmare_09"] = []
    transitions_path.write_text(json.dumps(transitions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    side_doors_path.write_text(json.dumps(side_doors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report["bindings_cleared"] = True
    (DEBUG_ROOT / "refresh_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
