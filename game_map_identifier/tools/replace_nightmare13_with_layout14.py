from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCALIZER = ROOT.parent / "game_map_localizer"
if str(LOCALIZER) not in sys.path:
    sys.path.insert(0, str(LOCALIZER))

from src.template_preprocessor import preprocess_template
from src.utils import imread_unicode, imwrite_unicode, load_yaml


WORKSPACE = Path(r"C:\Users\LD\Desktop\摸金工具")
RAW_ROOT = WORKSPACE / "nightmare_maps" / "clean_template"
OLD_RAW_DIR = RAW_ROOT / "13"
REPLACEMENT_RAW_DIR = RAW_ROOT / "14_TBD"
CACHE_ROOT = LOCALIZER / "templates_nightmare_clean"
PROCESSED_ROOT = LOCALIZER / "templates_processed"
DEBUG_ROOT = ROOT / "assets" / "debug" / "nightmare_13_replaced_by_14_20260822"

FLOORS = {
    "b1": ("负一楼.jpg", "F-1.png"),
    "1st": ("1楼.jpg", "F1.png"),
    "2nd": ("2楼.jpg", "F2.png"),
}
CONFIG_FILES = (
    "nightmare_floor_transition_links.json",
    "nightmare_second_floor_side_door_entry_points.json",
    "nightmare_confirmed_semantic_cv_scales.json",
    "nightmare_per_layout_semantic_cv_scales.json",
    "nightmare_estimated_semantic_cv_scale_ranges.json",
    "nightmare_screenshot_samples.json",
    "nightmare_entry_examples.lock.json",
)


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
    if destination.exists() or not source.exists():
        return
    if source.is_dir():
        shutil.copytree(source, destination)
    else:
        shutil.copy2(source, destination)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def refresh_runtime_templates() -> dict[str, list[int]]:
    config = nightmare_preprocess_config()
    output: dict[str, list[int]] = {}
    for floor, (source_name, runtime_name) in FLOORS.items():
        source = REPLACEMENT_RAW_DIR / source_name
        image = imread_unicode(source)
        if image is None:
            raise RuntimeError(f"cannot read replacement layout-14 template: {source}")
        if not imwrite_unicode(OLD_RAW_DIR / runtime_name, image):
            raise RuntimeError(f"cannot write logical-13 template: {OLD_RAW_DIR / runtime_name}")
        map_id = f"nightmare_13_{floor}"
        cache = CACHE_ROOT / f"{map_id}.png"
        if not imwrite_unicode(cache, image):
            raise RuntimeError(f"cannot write runtime template: {cache}")
        preprocess_template(cache, config, PROCESSED_ROOT)
        output[floor] = [int(image.shape[1]), int(image.shape[0])]
    return output


def replace_map_configurations() -> dict[str, object]:
    config_dir = ROOT / "config"
    transitions_path = config_dir / "nightmare_floor_transition_links.json"
    transitions = load_json(transitions_path)
    maps = transitions.setdefault("maps", {})
    maps["nightmare_13"] = copy.deepcopy(maps.pop("nightmare_14", maps["nightmare_13"]))
    save_json(transitions_path, transitions)

    side_path = config_dir / "nightmare_second_floor_side_door_entry_points.json"
    side_doors = load_json(side_path)
    maps = side_doors.setdefault("maps", {})
    maps["nightmare_13"] = copy.deepcopy(maps.pop("nightmare_14", maps["nightmare_13"]))
    save_json(side_path, side_doors)

    ranges_path = config_dir / "nightmare_estimated_semantic_cv_scale_ranges.json"
    ranges = load_json(ranges_path)
    layouts = ranges.setdefault("layouts", {})
    for floor in FLOORS:
        replacement = f"nightmare_14_{floor}"
        target = f"nightmare_13_{floor}"
        item = copy.deepcopy(layouts.pop(replacement, layouts[target]))
        item["source"] = "nightmare_14_replaces_removed_nightmare_13_template"
        item["replaced_map_id"] = replacement
        layouts[target] = item
    ranges["nightmare_13_replacement"] = {
        "source_layout": "nightmare_14",
        "target_runtime_label": "nightmare_13",
        "reason": "layout 13 clean templates were removed and superseded by layout 14",
    }
    save_json(ranges_path, ranges)

    confirmed_path = config_dir / "nightmare_confirmed_semantic_cv_scales.json"
    confirmed = load_json(confirmed_path)
    confirmed_layouts = confirmed.setdefault("layouts", {})
    removed_confirmed = {
        key: confirmed_layouts.pop(key)
        for key in list(confirmed_layouts)
        if key.startswith("nightmare_13_") or key.startswith("nightmare_14_")
    }
    save_json(confirmed_path, confirmed)

    per_layout_path = config_dir / "nightmare_per_layout_semantic_cv_scales.json"
    per_layout = load_json(per_layout_path)
    per_layout_layouts = per_layout.setdefault("layouts", {})
    for key in list(per_layout_layouts):
        if key.startswith("nightmare_13_") or key.startswith("nightmare_14_"):
            per_layout_layouts.pop(key)
    save_json(per_layout_path, per_layout)

    samples_path = config_dir / "nightmare_screenshot_samples.json"
    samples = load_json(samples_path)
    old_samples = [sample for sample in samples.get("samples", []) if sample.get("map_id") == "nightmare_13"]
    samples["samples"] = [sample for sample in samples.get("samples", []) if sample.get("map_id") != "nightmare_13"]
    save_json(samples_path, samples)

    return {
        "removed_confirmed_entries": list(removed_confirmed),
        "removed_old_sample_records": len(old_samples),
        "retained_entry_example": "nightmare_13.png",
    }


def main() -> int:
    DEBUG_ROOT.mkdir(parents=True, exist_ok=True)
    backup_once(OLD_RAW_DIR, DEBUG_ROOT / "old_layout_13_raw_templates")
    backup_once(CACHE_ROOT / "nightmare_13_b1.png", DEBUG_ROOT / "nightmare_13_b1_cache_before.png")
    backup_once(CACHE_ROOT / "nightmare_13_1st.png", DEBUG_ROOT / "nightmare_13_1st_cache_before.png")
    backup_once(CACHE_ROOT / "nightmare_13_2nd.png", DEBUG_ROOT / "nightmare_13_2nd_cache_before.png")
    for floor in FLOORS:
        backup_once(PROCESSED_ROOT / f"nightmare_13_{floor}", DEBUG_ROOT / f"nightmare_13_{floor}_processed_before")
    for name in CONFIG_FILES:
        backup_once(ROOT / "config" / name, DEBUG_ROOT / f"{name}.before")

    sizes = refresh_runtime_templates()
    config_report = replace_map_configurations()
    report = {
        "version": 1,
        "runtime_label": "nightmare_13",
        "replacement_source": "nightmare_14",
        "template_sizes": sizes,
        **config_report,
    }
    save_json(DEBUG_ROOT / "migration_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
