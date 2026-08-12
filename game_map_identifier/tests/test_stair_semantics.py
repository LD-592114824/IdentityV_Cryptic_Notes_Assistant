import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np


LOCALIZER_ROOT = Path(__file__).resolve().parents[2] / "game_map_localizer"


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, LOCALIZER_ROOT / "src" / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SEGMENTER = _load_module("game_map_localizer_color_segmenter", "color_segmenter.py")
STAIR_SEMANTICS = _load_module("game_map_localizer_stair_semantics", "stair_semantics.py")


def test_stair_stripe_mask_keeps_directional_light_lines() -> None:
    image = np.full((72, 96, 3), 48, dtype=np.uint8)
    for y in range(18, 48, 6):
        cv2.line(image, (26, y), (66, y), (220, 220, 220), 1)

    mask = SEGMENTER.stair_mask_from_stripes(
        image,
        {
            "stairs": {
                "enabled": True,
                "line_min_length": 6,
                "edge_canny1": 50,
                "edge_canny2": 120,
            }
        },
    )

    assert cv2.countNonZero(mask) > 100


def test_template_stair_mask_is_limited_to_transition_anchors() -> None:
    links_path = LOCALIZER_ROOT.parent / "game_map_identifier" / "config" / "floor_transition_links.json"
    cfg = {
        "stair_transition_links_path": str(links_path),
        "preprocess": {"stairs": {"enabled": True, "template_anchor_radius": 10}},
    }
    anchor_x, anchor_y = STAIR_SEMANTICS.transition_anchor_points("map_27_1st", cfg)[0]
    stripes = np.zeros((800, 1300), dtype=np.uint8)
    stripes[round(anchor_y), round(anchor_x)] = 255
    stripes[20, 20] = 255

    restricted = STAIR_SEMANTICS.restrict_template_stair_mask(
        stripes,
        map_id="map_27_1st",
        cfg=cfg,
        crop_offset=(0, 0),
    )

    assert restricted[round(anchor_y), round(anchor_x)] == 255
    assert restricted[20, 20] == 0
