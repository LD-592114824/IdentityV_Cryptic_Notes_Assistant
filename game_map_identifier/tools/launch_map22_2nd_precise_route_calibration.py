"""Open a manual, zoomable template-to-route point-pair calibrator for map_22_2nd."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibrate_roi_to_template_transform import PointPairCalibrator
from src.utils import ensure_dir, imread_unicode, timestamp


MAP_ID = "map_22_2nd"
TEMPLATE_PATH = Path(r"D:\IVH\assets\clean_templates\second_floor\map_22_2nd.png")
ROUTE_PATH = ROOT / "assets" / "route_maps_zhanshi" / "map_22.jpg"
OUTPUT_PATH = ROOT / "assets" / "debug" / "manual_route_affine_calibration" / MAP_ID / "manual_precise_route_point_pairs.json"


def main() -> int:
    template = imread_unicode(TEMPLATE_PATH)
    route = imread_unicode(ROUTE_PATH)
    if template is None or route is None:
        raise RuntimeError("could not read map_22_2nd template or Zhanshi route image")
    # The calibrator calls its panes unknown/template internally. Here the
    # left pane is deliberately the clean template and the right is the route.
    calibrator = PointPairCalibrator(
        template,
        route,
        MAP_ID,
        "map_22_2nd_precise_template_to_zhanshi_route",
    )
    matrix = calibrator.run()
    if matrix is None:
        print("cancelled")
        return 1
    pair_count = min(len(calibrator.unknown_points), len(calibrator.template_points))
    ensure_dir(OUTPUT_PATH.parent)
    OUTPUT_PATH.write_text(
        json.dumps(
            {
                "version": 1,
                "map_id": MAP_ID,
                "description": "Manual precise clean-template to Difficulty Zhanshi route point pairs. Review-only; not applied to runtime.",
                "matrix": np.asarray(matrix, dtype=float).tolist(),
                "template_image": str(TEMPLATE_PATH),
                "route_image": str(ROUTE_PATH),
                "template_points": [
                    [round(float(x), 3), round(float(y), 3)]
                    for x, y in calibrator.unknown_points[:pair_count]
                ],
                "route_points": [
                    [round(float(x), 3), round(float(y), 3)]
                    for x, y in calibrator.template_points[:pair_count]
                ],
                "created_at": timestamp(),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"saved: {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
