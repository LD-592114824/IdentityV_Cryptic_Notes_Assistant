"""Open a manual clean-template to numbered Difficulty Zhanshi fast-route calibrator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibrate_roi_to_template_transform import PointPairCalibrator
from src.utils import ensure_dir, imread_unicode, timestamp


FULL_AFFINES = ROOT / "config" / "zhanshi_route_map_affines.json"
FAST_ROUTES = ROOT / "assets" / "difficulty_zhanshi_fast_routes_numbered"
OUTPUT_ROOT = ROOT / "assets" / "debug" / "manual_route_affine_calibration" / "difficulty_zhanshi_fast"


def route_path(layout: int) -> Path:
    for suffix in (".jpg", ".png", ".jpeg"):
        candidate = FAST_ROUTES / f"map_{layout:02d}{suffix}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"numbered fast route does not exist for map_{layout:02d}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Manual precise point-pair calibration for Difficulty Zhanshi fast routes.")
    parser.add_argument("--map-id", default="map_08_1st")
    args = parser.parse_args()
    map_id = str(args.map_id).strip()
    parts = map_id.split("_")
    if len(parts) != 3 or not parts[1].isdigit() or parts[2] not in {"1st", "2nd"}:
        raise ValueError("map-id must look like map_08_1st or map_08_2nd")
    layout = int(parts[1])
    records = json.loads(FULL_AFFINES.read_text(encoding="utf-8-sig"))
    record = records.get("maps", {}).get(map_id) if isinstance(records, dict) else None
    if not isinstance(record, dict):
        raise KeyError(f"missing full-coffin reference record: {map_id}")
    template_path = Path(str(record.get("template_image", "")))
    fast_path = route_path(layout)
    template = imread_unicode(template_path)
    fast_route = imread_unicode(fast_path)
    if template is None or fast_route is None:
        raise RuntimeError("cannot read clean template or numbered fast route")
    calibrator = PointPairCalibrator(
        template,
        fast_route,
        map_id,
        f"{map_id}_precise_clean_template_to_fast_route",
    )
    matrix = calibrator.run()
    if matrix is None:
        print("cancelled")
        return 1
    count = min(len(calibrator.unknown_points), len(calibrator.template_points))
    output = OUTPUT_ROOT / map_id / "manual_precise_route_point_pairs.json"
    ensure_dir(output.parent)
    output.write_text(
        json.dumps(
            {
                "version": 1,
                "map_id": map_id,
                "description": "Manual precise clean-template to manually numbered Difficulty Zhanshi fast-route point pairs. Review-only; not applied to runtime.",
                "matrix": np.asarray(matrix, dtype=float).tolist(),
                "template_image": str(template_path),
                "route_image": str(fast_path),
                "template_points": [[round(float(x), 3), round(float(y), 3)] for x, y in calibrator.unknown_points[:count]],
                "route_points": [[round(float(x), 3), round(float(y), 3)] for x, y in calibrator.template_points[:count]],
                "created_at": timestamp(),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
