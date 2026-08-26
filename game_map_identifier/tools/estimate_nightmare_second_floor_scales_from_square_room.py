from __future__ import annotations

import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RANGES_PATH = ROOT / "config" / "nightmare_estimated_semantic_cv_scale_ranges.json"
CONFIRMED_PATH = ROOT / "config" / "nightmare_confirmed_semantic_cv_scales.json"
REPORT_PATH = ROOT / "assets" / "debug" / "nightmare_shared_square_stair_room_scale_estimates.json"

REFERENCE_MAP_ID = "nightmare_07_2nd"
REFERENCE_ROOM_RANK = 1
REFERENCE_WIDTH = 312.0
REFERENCE_HEIGHT = 314.0

# User-confirmed room selections. None means the shared room is absent and the
# existing per-layout range must remain untouched.
ROOM_RANKS: dict[int, int | None] = {
    1: 0,
    2: 0,
    3: 1,
    4: 0,
    5: 2,
    6: 3,
    7: 1,
    8: 3,
    9: 1,
    10: 1,
    11: 1,
    12: 0,
    13: 0,
    14: 1,
}

# Effective square side lengths after excluding connections or canvas-clipped
# portions. 01 and 02 are split along their visible internal divider. 03 and
# 05 use their complete horizontal edge because their vertical edge is clipped.
MEASUREMENTS = {
    1: (math.sqrt(388.0 * 376.0), "internal_divider_left_square_geometric_mean"),
    2: (math.sqrt(326.0 * 324.0), "internal_divider_lower_left_square_geometric_mean"),
    3: (184.0, "canvas_clipped_complete_horizontal_edge"),
    4: ((161.0 + 157.0) / 2.0, "dominant_square_side_mean"),
    5: (200.0, "canvas_clipped_complete_horizontal_edge"),
    6: (math.sqrt(131.0 * 133.0), "shared_cross_room_outer_frame_geometric_mean"),
    7: (math.sqrt(REFERENCE_WIDTH * REFERENCE_HEIGHT), "reference_outer_frame_geometric_mean"),
    8: (math.sqrt(261.0 * 258.0), "rotated_shared_cross_room_outer_frame_geometric_mean"),
    9: ((192.0 + 186.0) / 2.0, "outer_frame_side_mean"),
    10: (128.5, "dominant_square_side_mean_excluding_connection"),
    11: (191.0, "dominant_square_side_excluding_connection"),
    12: ((329.0 + 327.0) / 2.0, "outer_frame_side_mean"),
    13: ((185.0 + 186.0) / 2.0, "outer_frame_side_mean"),
    14: (184.0, "dominant_square_side_excluding_connection"),
}


def main() -> int:
    confirmed = json.loads(CONFIRMED_PATH.read_text(encoding="utf-8"))
    reference_scale = float(
        confirmed["layouts"][REFERENCE_MAP_ID]["1474x1332"]["scale"]
    )
    reference_side = math.sqrt(REFERENCE_WIDTH * REFERENCE_HEIGHT)
    config = json.loads(RANGES_PATH.read_text(encoding="utf-8"))
    layouts = config.get("layouts")
    if not isinstance(layouts, dict):
        raise RuntimeError(f"invalid layouts object: {RANGES_PATH}")

    report_layouts: dict[str, dict] = {}
    for number, rank in ROOM_RANKS.items():
        map_id = f"nightmare_{number:02d}_2nd"
        if rank is None:
            report_layouts[map_id] = {
                "status": "not_estimated_shared_room_absent",
                "preserved_range": layouts[map_id],
            }
            continue
        measurement, method = MEASUREMENTS[number]
        reference_measurement = 251.0 if number in {6, 8} else reference_side
        ratio = measurement / reference_measurement
        scale = reference_scale * ratio
        minimum = math.floor(scale * 0.92 * 1000.0) / 1000.0
        maximum = math.ceil(scale * 1.08 * 1000.0) / 1000.0
        item = {
            "estimated_scale": scale,
            "min": minimum,
            "max": maximum,
            "step": 0.02,
            "margin_ratio": 0.08,
            "source": "nightmare_07_confirmed_shared_square_stair_room_ratio",
            "shared_room_component_rank": rank,
            "shared_room_measurement_method": method,
        }
        layouts[map_id] = item
        report_layouts[map_id] = {
            "status": "estimated",
            "component_rank": rank,
            "effective_side_px": measurement,
            "reference_side_px": reference_measurement,
            "scale_ratio_to_nightmare_07": ratio,
            **item,
        }

    config["second_floor_estimation"] = {
        "method": "user-confirmed shared square-room frame ratio against fixed nightmare_07_2nd scale",
        "reference_scale": reference_scale,
        "reference_room_rank": REFERENCE_ROOM_RANK,
        "reference_room_size_px": [REFERENCE_WIDTH, REFERENCE_HEIGHT],
        "component_ranks": {str(key): value for key, value in ROOM_RANKS.items()},
        "not_estimated_layouts": [],
        "margin_ratio": 0.08,
    }
    RANGES_PATH.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = {
        "version": 1,
        "reference_map_id": REFERENCE_MAP_ID,
        "reference_scale": reference_scale,
        "reference_room_size_px": [REFERENCE_WIDTH, REFERENCE_HEIGHT],
        "room_ranks": ROOM_RANKS,
        "layouts": report_layouts,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for number in range(1, 15):
        map_id = f"nightmare_{number:02d}_2nd"
        item = report_layouts[map_id]
        if item["status"] != "estimated":
            print(f"{number:02d}: preserved (shared room absent)")
            continue
        print(
            f"{number:02d}: scale={item['estimated_scale']:.9f} "
            f"range={item['min']:.3f}-{item['max']:.3f} "
            f"rank={item['component_rank']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
