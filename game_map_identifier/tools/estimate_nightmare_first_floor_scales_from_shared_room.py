from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LOCALIZER = ROOT.parent / "game_map_localizer"
PROCESSED = LOCALIZER / "templates_processed"
RANGES_PATH = ROOT / "config" / "nightmare_estimated_semantic_cv_scale_ranges.json"
REPORT_PATH = ROOT / "assets" / "debug" / "nightmare_shared_room_first_floor_scale_estimates.json"

REFERENCE_SCALE = 0.8273461397583486
REFERENCE_FULL_SIDE = 168.0
REFERENCE_LOCAL_THICKNESS = 34.0

# User-confirmed component ranks. Components are sorted by descending area.
COMPONENT_RANKS = {
    1: 3,
    2: 4,
    3: 3,
    4: 4,
    5: 3,
    6: 3,
    7: 4,
    8: 2,
    9: 2,
    10: 4,
    11: 2,
    12: 2,
    13: 2,
    14: 2,
}

# These rooms are clipped by the source canvas. Their local bar/stem thickness
# remains complete and is therefore used instead of the incomplete outer box.
CLIPPED_LOCAL_THICKNESS = {1: 66.0, 4: 30.0, 6: 32.0, 7: 34.0}


def selected_component(number: int) -> tuple[np.ndarray, dict[str, int]]:
    map_id = f"nightmare_{number:02d}_1st"
    mask = cv2.imdecode(
        np.fromfile(str(PROCESSED / map_id / "room_mask.png"), dtype=np.uint8),
        cv2.IMREAD_GRAYSCALE,
    )
    if mask is None:
        raise RuntimeError(f"cannot read room mask: {map_id}")
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    order = sorted(range(1, count), key=lambda index: int(stats[index, cv2.CC_STAT_AREA]), reverse=True)
    rank = COMPONENT_RANKS[number]
    label = order[rank]
    x, y, width, height, area = (int(value) for value in stats[label, :5])
    return np.uint8(labels == label) * 255, {
        "rank": rank,
        "x": x,
        "y": y,
        "width": width,
        "height": height,
        "area": area,
    }


def main() -> int:
    layouts: dict[str, dict] = {}
    evidence: dict[str, dict] = {}
    for number in range(1, 15):
        _component, info = selected_component(number)
        if number in CLIPPED_LOCAL_THICKNESS:
            measured = CLIPPED_LOCAL_THICKNESS[number]
            ratio = measured / REFERENCE_LOCAL_THICKNESS
            method = "visible_local_thickness_ratio"
        else:
            measured = math.sqrt(float(info["width"] * info["height"]))
            ratio = measured / REFERENCE_FULL_SIDE
            method = "complete_t_room_geometric_mean_side_ratio"
        scale = REFERENCE_SCALE * ratio
        map_id = f"nightmare_{number:02d}_1st"
        layouts[map_id] = {
            "estimated_scale": scale,
            "min": math.floor(scale * 0.92 * 1000.0) / 1000.0,
            "max": math.ceil(scale * 1.08 * 1000.0) / 1000.0,
            "step": 0.02,
            "margin_ratio": 0.08,
            "source": "nightmare_07_shared_first_floor_room_ratio",
            "shared_room_component_rank": info["rank"],
            "shared_room_measurement_method": method,
        }
        evidence[map_id] = {
            **info,
            "measurement": measured,
            "reference_measurement": (
                REFERENCE_LOCAL_THICKNESS if number in CLIPPED_LOCAL_THICKNESS else REFERENCE_FULL_SIDE
            ),
            "scale_ratio_to_nightmare_07": ratio,
            "estimated_scale": scale,
            "clipped_by_canvas": number in CLIPPED_LOCAL_THICKNESS,
        }

    current = json.loads(RANGES_PATH.read_text(encoding="utf-8"))
    current_layouts = current.get("layouts")
    if not isinstance(current_layouts, dict):
        raise RuntimeError(f"invalid layouts object: {RANGES_PATH}")
    for map_id, item in layouts.items():
        current_layouts[map_id] = item
    current["first_floor_estimation"] = {
        "method": "user-confirmed shared T-room geometry ratio against nightmare_07_1st",
        "reference_scale": REFERENCE_SCALE,
        "reference_full_side_px": REFERENCE_FULL_SIDE,
        "reference_local_thickness_px": REFERENCE_LOCAL_THICKNESS,
        "search_margin_ratio": 0.08,
    }
    RANGES_PATH.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = {
        "version": 1,
        "reference_map_id": "nightmare_07_1st",
        "reference_scale": REFERENCE_SCALE,
        "component_ranks": COMPONENT_RANKS,
        "clipped_local_thickness": CLIPPED_LOCAL_THICKNESS,
        "layouts": layouts,
        "evidence": evidence,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for number in range(1, 15):
        item = layouts[f"nightmare_{number:02d}_1st"]
        print(
            f"{number:02d}: scale={item['estimated_scale']:.9f} "
            f"range={item['min']:.3f}-{item['max']:.3f} "
            f"rank={item['shared_room_component_rank']} "
            f"method={item['shared_room_measurement_method']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
