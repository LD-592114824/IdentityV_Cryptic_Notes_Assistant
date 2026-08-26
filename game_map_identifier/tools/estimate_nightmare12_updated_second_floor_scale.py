from __future__ import annotations

import json
import math
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RANGES_PATH = ROOT / "config" / "nightmare_estimated_semantic_cv_scale_ranges.json"
CONFIRMED_PATH = ROOT / "config" / "nightmare_confirmed_semantic_cv_scales.json"
DEBUG_DIR = ROOT / "assets" / "debug" / "nightmare_12_2nd_updated_scale_estimation_20260822"

REFERENCE_MAP_ID = "nightmare_07_2nd"
REFERENCE_SCALE = 1.554525316703861
# The user-marked rooms are the same cross-shaped room under rotation. Their
# complete outer frames avoid the different neighbouring corridor connectors.
REFERENCE_SIZE = (244.0, 247.0)
UPDATED_TARGET_SIZE = (187.0, 188.0)


def main() -> int:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    for path in (RANGES_PATH, CONFIRMED_PATH):
        backup = DEBUG_DIR / f"{path.name}.before"
        if not backup.exists():
            shutil.copy2(path, backup)

    reference_side = math.sqrt(REFERENCE_SIZE[0] * REFERENCE_SIZE[1])
    target_side = math.sqrt(UPDATED_TARGET_SIZE[0] * UPDATED_TARGET_SIZE[1])
    ratio = target_side / reference_side
    estimated_scale = REFERENCE_SCALE * ratio
    item = {
        "estimated_scale": estimated_scale,
        "min": math.floor(estimated_scale * 0.92 * 1000.0) / 1000.0,
        "max": math.ceil(estimated_scale * 1.08 * 1000.0) / 1000.0,
        "step": 0.02,
        "margin_ratio": 0.08,
        "source": "nightmare_07_confirmed_rotated_shared_cross_room_after_template_12_update",
        "reference_map_id": REFERENCE_MAP_ID,
        "reference_room_size_px": list(REFERENCE_SIZE),
        "updated_template_room_size_px": list(UPDATED_TARGET_SIZE),
        "scale_ratio_to_nightmare_07": ratio,
        "shared_room_measurement_method": "rotation_invariant_outer_frame_geometric_mean",
    }

    ranges = json.loads(RANGES_PATH.read_text(encoding="utf-8"))
    ranges.setdefault("layouts", {})["nightmare_12_2nd"] = item
    ranges["nightmare_12_2nd_updated_template_estimation"] = {
        "reference_map_id": REFERENCE_MAP_ID,
        "reference_scale": REFERENCE_SCALE,
        "method": "rotation-invariant geometric mean of user-marked identical cross-room outer frames",
        **item,
    }
    RANGES_PATH.write_text(json.dumps(ranges, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # The new template must use geometry search rather than any stale stored
    # confirmation from a previous template revision.
    confirmed = json.loads(CONFIRMED_PATH.read_text(encoding="utf-8"))
    removed = confirmed.setdefault("layouts", {}).pop("nightmare_12_2nd", None)
    CONFIRMED_PATH.write_text(json.dumps(confirmed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = {
        "version": 1,
        "map_id": "nightmare_12_2nd",
        "template_revision": "updated 2026-08-22",
        "reference_effective_side_px": reference_side,
        "target_effective_side_px": target_side,
        "removed_stale_confirmed_scale": removed,
        **item,
    }
    (DEBUG_DIR / "scale_estimation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
