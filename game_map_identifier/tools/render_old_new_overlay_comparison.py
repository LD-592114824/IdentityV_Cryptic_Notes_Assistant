from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_project_config
from src.gui import GameMapIdentifierGUI, route_to_screen_roi_affine, route_to_screen_roi_from_calibrated_affines
from src.utils import imread_unicode, imwrite_unicode


CASE_DIR = ROOT / "assets" / "debug" / "semantic_cv_location" / "20260806_010741_742_map_01_2nd"
PROCESSED_DIR = Path(r"D:\IVH\python-opencv-16-1-16-16\game_map_localizer\templates_processed")
OUTPUT_DIR = ROOT / "assets" / "debug" / "overlay_comparison_20260814_010741"
MAP_ID = "map_01_2nd"
SCALE = 0.6244999170303345
OLD_POSITION = (52.0, 69.0)
NEW_POSITION = (28.0, 69.0)


class MappingHarness:
    def __init__(self) -> None:
        self.project_config = load_project_config()
        self._semantic_cv_affine_cache: dict = {}

    _new_layout_route_affine_matrix = GameMapIdentifierGUI._new_layout_route_affine_matrix
    _route_map_coordinate_override = GameMapIdentifierGUI._route_map_coordinate_override
    _template_to_route_affine = GameMapIdentifierGUI._template_to_route_affine


def render_overlay(roi: np.ndarray, position: tuple[float, float]) -> np.ndarray:
    harness = MappingHarness()
    template = imread_unicode(PROCESSED_DIR / MAP_ID / "image.png")
    route = imread_unicode(Path(r"D:\IVH\assets\route_maps\map_01_2nd.png"))
    if template is None or route is None:
        raise RuntimeError("Unable to load template or route map")
    meta = json.loads((PROCESSED_DIR / MAP_ID / "meta.json").read_text(encoding="utf-8"))
    crop_x, crop_y = (float(value) for value in meta["crop_offset"])
    template_to_route = harness._template_to_route_affine(
        map_id=MAP_ID,
        locate_size=(template.shape[1], template.shape[0]),
        route_size=(route.shape[1], route.shape[0]),
    )
    template_to_roi = route_to_screen_roi_affine(
        best_position=(position[0] + crop_x, position[1] + crop_y),
        best_scale=SCALE,
        roi_size=(roi.shape[1], roi.shape[0]),
        template_to_route=np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        observation_offset=(0.0, 0.0),
    )
    source_to_roi = route_to_screen_roi_from_calibrated_affines(
        roi_to_template=cv2.invertAffineTransform(template_to_roi),
        template_to_route=template_to_route,
    )
    warped = cv2.warpAffine(
        route,
        source_to_roi,
        (roi.shape[1], roi.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    visible = cv2.inRange(warped, (17, 17, 17), (255, 255, 255))
    out = roi.copy()
    blended = cv2.addWeighted(out, 0.6656, warped, 0.3344, 0.0)
    cv2.copyTo(blended, visible, out)
    return out


def add_header(image: np.ndarray, title: str, detail: str) -> np.ndarray:
    header = np.full((94, image.shape[1], 3), (22, 25, 31), dtype=np.uint8)
    cv2.putText(header, title, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.86, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(header, detail, (24, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (120, 210, 255), 1, cv2.LINE_AA)
    return np.vstack((header, image))


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    roi = imread_unicode(CASE_DIR / "input_roi.png")
    if roi is None:
        raise RuntimeError("Unable to load ROI")
    old = render_overlay(roi, OLD_POSITION)
    new = render_overlay(roi, NEW_POSITION)
    delta = cv2.absdiff(old, new)
    delta_mask = cv2.inRange(delta, (4, 4, 4), (255, 255, 255))
    difference = roi.copy()
    yellow = np.full_like(roi, (0, 220, 255))
    highlighted = cv2.addWeighted(roi, 0.35, yellow, 0.65, 0.0)
    cv2.copyTo(highlighted, delta_mask, difference)

    panels = [
        add_header(roi, "Original F5 ROI", "20260806_010741_742 / map_01_2nd"),
        add_header(old, "Previous alignment", "position=(52,69)  scale=0.624500  score=0.768431"),
        add_header(new, "Current alignment", "position=(28,69)  scale=0.624500  score=0.710513"),
        add_header(difference, "Alignment difference", "yellow = pixels affected by the 24 px horizontal shift"),
    ]
    scale = 0.55
    panels = [cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for panel in panels]
    comparison = np.hstack(panels)
    imwrite_unicode(OUTPUT_DIR / "01_original_roi.png", roi)
    imwrite_unicode(OUTPUT_DIR / "02_previous_alignment.png", old)
    imwrite_unicode(OUTPUT_DIR / "03_current_alignment.png", new)
    imwrite_unicode(OUTPUT_DIR / "04_previous_current_comparison.png", comparison)
    print(OUTPUT_DIR / "04_previous_current_comparison.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
