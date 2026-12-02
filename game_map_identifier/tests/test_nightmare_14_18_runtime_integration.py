from __future__ import annotations

import json
from pathlib import Path

from src.recognition_profiles import NIGHTMARE_PROFILE, canonical_profile_label
from src.gui import resolve_floor_template_path


ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = range(14, 19)
FLOORS = ("b1", "1st", "2nd")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def test_new_nightmare_templates_are_available_to_runtime() -> None:
    app = read_json(ROOT / "config" / "config.json")
    for layout in LAYOUTS:
        for floor in FLOORS:
            assert resolve_floor_template_path(app, f"nightmare_{layout:02d}_{floor}", floor).is_file()


def test_new_nightmare_routes_use_rebuilt_runtime_assets() -> None:
    app = read_json(ROOT / "config" / "config.json")
    route_configs = (
        ("nightmare_zhanshi_fast_route_maps_dir", "nightmare_zhanshi_route_map_affines.json"),
        ("nightmare_zhanshi_full_coffin_route_maps_dir", "nightmare_zhanshi_full_coffin_route_map_affines.json"),
        ("nightmare_lianghapi_route_maps_dir", "nightmare_lianghapi_route_map_affines.json"),
    )
    for directory_key, config_name in route_configs:
        assert "_rebuilt" in app[directory_key]
        maps = read_json(ROOT / "config" / config_name)["maps"]
        for layout in LAYOUTS:
            expected_route = ROOT / app[directory_key] / f"{layout}.png"
            assert expected_route.is_file()
            for floor in FLOORS:
                record = maps[f"nightmare_{layout:02d}_{floor}"]
                assert (ROOT / record["route_image"]).resolve() == expected_route.resolve()


def test_new_nightmare_cnn_covers_formal_layouts_14_to_18() -> None:
    info = read_json(ROOT / NIGHTMARE_PROFILE.info_relative_path)
    labels = {canonical_profile_label(NIGHTMARE_PROFILE, label) for label in info["labels"]}
    assert set(NIGHTMARE_PROFILE.labels).issubset(labels)
    assert {f"nightmare_{layout:02d}" for layout in LAYOUTS}.issubset(labels)
