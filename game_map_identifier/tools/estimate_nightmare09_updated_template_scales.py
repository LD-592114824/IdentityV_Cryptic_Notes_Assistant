from __future__ import annotations

import json
import math
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RANGES_PATH = ROOT / "config" / "nightmare_estimated_semantic_cv_scale_ranges.json"
CONFIRMED_PATH = ROOT / "config" / "nightmare_confirmed_semantic_cv_scales.json"
DEBUG_DIR = ROOT / "assets" / "debug" / "nightmare_09_updated_scale_estimation_20260822"

# The selected rooms are the three user-marked corresponding rooms. B1 uses
# only the common rectangular body: 07's right spur and 09's upper stem are
# different connectors, not part of the shared room footprint.
MEASUREMENTS = {
    "nightmare_09_1st": {
        "reference_map_id": "nightmare_07_1st",
        "reference_scale": 0.8273461397583486,
        "reference_size": (168.0, 167.0),
        "target_size": (199.0, 199.0),
        "method": "shared_t_room_outer_frame_geometric_mean",
    },
    "nightmare_09_2nd": {
        "reference_map_id": "nightmare_07_1st",
        "reference_scale": 0.8273461397583486,
        "reference_size": (101.0, 100.0),
        "target_size": (127.0, 129.0),
        "method": "shared_trapezoid_outer_frame_geometric_mean",
    },
    "nightmare_09_b1": {
        "reference_map_id": "nightmare_07_b1",
        "reference_scale": 2.2018769551616266,
        "reference_size": (368.0, 351.0),
        "target_size": (243.0, 229.0),
        "method": "shared_irregular_room_common_body_geometric_mean",
        "excluded_geometry": "07 right-side spur; 09 upper stem",
    },
}


def effective_side(size: tuple[float, float]) -> float:
    return math.sqrt(size[0] * size[1])


def range_item(item: dict[str, object]) -> dict[str, object]:
    reference = effective_side(item["reference_size"])
    target = effective_side(item["target_size"])
    ratio = target / reference
    scale = float(item["reference_scale"]) * ratio
    return {
        "estimated_scale": scale,
        "min": math.floor(scale * 0.92 * 1000.0) / 1000.0,
        "max": math.ceil(scale * 1.08 * 1000.0) / 1000.0,
        "step": 0.02,
        "margin_ratio": 0.08,
        "source": "nightmare_07_confirmed_corresponding_room_geometry_after_template_09_update",
        "reference_map_id": item["reference_map_id"],
        "reference_room_size_px": list(item["reference_size"]),
        "target_room_size_px": list(item["target_size"]),
        "scale_ratio_to_reference": ratio,
        "shared_room_measurement_method": item["method"],
        **({"excluded_geometry": item["excluded_geometry"]} if "excluded_geometry" in item else {}),
    }


def backup_once(path: Path) -> None:
    destination = DEBUG_DIR / path.name
    if not destination.exists():
        shutil.copy2(path, destination)


def main() -> int:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    backup_once(RANGES_PATH)
    backup_once(CONFIRMED_PATH)

    ranges = json.loads(RANGES_PATH.read_text(encoding="utf-8"))
    layouts = ranges.setdefault("layouts", {})
    report_layouts: dict[str, dict[str, object]] = {}
    for map_id, measurements in MEASUREMENTS.items():
        estimate = range_item(measurements)
        layouts[map_id] = estimate
        report_layouts[map_id] = estimate
    ranges["nightmare_09_updated_template_estimation"] = {
        "method": "three user-marked corresponding rooms measured against confirmed nightmare_07 floors",
        "reference_roi_size": [1474, 1332],
        "layout_09_template_update": "2026-08-22",
        "layouts": report_layouts,
    }
    RANGES_PATH.write_text(json.dumps(ranges, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # These values were recorded before the 09 templates were replaced. A
    # confirmed scale has precedence over an estimated range, so retaining it
    # would make the new geometry ineffective at runtime.
    confirmed = json.loads(CONFIRMED_PATH.read_text(encoding="utf-8"))
    confirmed_layouts = confirmed.setdefault("layouts", {})
    removed_confirmed = {
        map_id: confirmed_layouts.pop(map_id)
        for map_id in MEASUREMENTS
        if map_id in confirmed_layouts
    }
    CONFIRMED_PATH.write_text(json.dumps(confirmed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = {
        "version": 1,
        "status": "estimated_ranges_written_old_confirmations_removed",
        "layouts": report_layouts,
        "removed_pre_update_confirmed_entries": removed_confirmed,
    }
    (DEBUG_DIR / "scale_estimation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
