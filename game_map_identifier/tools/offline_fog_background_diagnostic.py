"""Render every semantic ROI channel for a single map screenshot.

This is a no-localization diagnostic: it lets us calibrate fog/background
evidence without template matching or overlay drawing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


IDENTIFIER_ROOT = Path(__file__).resolve().parents[1]
LOCALIZER_ROOT = IDENTIFIER_ROOT.parent / "game_map_localizer"
if str(LOCALIZER_ROOT) not in sys.path:
    sys.path.insert(0, str(LOCALIZER_ROOT))

from src.color_segmenter import dark_area_preprocess_diagnostics, regular_structure_boundary_mask, segment_map
from src.icon_detector import build_fast_map_icon_ignore_mask, build_fast_player_marker_ignore_mask
from src.utils import imread_unicode, imwrite_unicode, load_yaml


def _fit(image: np.ndarray, size: int = 360) -> np.ndarray:
    canvas = np.full((size, size, 3), (18, 27, 36), dtype=np.uint8)
    height, width = image.shape[:2]
    scale = min(size / max(1, width), size / max(1, height))
    rendered = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_NEAREST)
    y = (size - rendered.shape[0]) // 2
    x = (size - rendered.shape[1]) // 2
    canvas[y:y + rendered.shape[0], x:x + rendered.shape[1]] = rendered
    return canvas


def _colour_mask(mask: np.ndarray, colour: tuple[int, int, int]) -> np.ndarray:
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    out[mask > 0] = colour
    return out


def _label(tile: np.ndarray, text: str) -> np.ndarray:
    out = tile.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (8, 13, 20), -1)
    cv2.putText(out, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 235, 235), 1, cv2.LINE_AA)
    return out


def _overview(image: np.ndarray, masks: dict[str, np.ndarray]) -> np.ndarray:
    coloured = {
        "ROI": image,
        "corridor": _colour_mask(masks["corridor_mask"], (185, 155, 100)),
        "room": _colour_mask(masks["room_mask"], (95, 135, 180)),
        "ignore": _colour_mask(masks["ignore_mask"], (160, 70, 230)),
        "unvisible": _colour_mask(masks["unvisible_mask"], (92, 92, 92)),
        "fog candidate": _colour_mask(masks["fog_likelihood_mask"], (80, 195, 80)),
        "known background": _colour_mask(masks["known_background_mask"], (210, 70, 210)),
        "final fog / unknown": _colour_mask(masks["fog_mask"], (45, 175, 230)),
        "edge": _colour_mask(masks["edge_mask"], (240, 220, 80)),
    }
    tiles = [_label(_fit(source), name) for name, source in coloured.items()]
    rows = []
    for start in range(0, len(tiles), 3):
        row = tiles[start:start + 3]
        while len(row) < 3:
            row.append(np.full_like(tiles[0], (18, 27, 36)))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def _classification_overlay(image: np.ndarray, masks: dict[str, np.ndarray]) -> np.ndarray:
    """Show the final semantic dark-area split directly on the source ROI."""
    overlay = image.copy()
    fog = masks["fog_mask"] > 0
    background = masks["known_background_mask"] > 0
    # BGR: green = fog/unknown; violet = confirmed known-empty background.
    overlay[fog] = (55, 170, 55)
    overlay[background] = (170, 65, 190)
    out = cv2.addWeighted(image, 0.58, overlay, 0.42, 0.0)
    cv2.rectangle(out, (16, 16), (368, 78), (14, 20, 29), -1)
    cv2.rectangle(out, (28, 31), (50, 53), (55, 170, 55), -1)
    cv2.putText(out, "fog / unknown", (62, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.rectangle(out, (205, 31), (227, 53), (170, 65, 190), -1)
    cv2.putText(out, "known background", (239, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    return out


def _boundary_classification_overlay(
    image: np.ndarray,
    map_mask: np.ndarray,
    unvisible_mask: np.ndarray,
    regular_mask: np.ndarray,
) -> np.ndarray:
    """Render the final V12 split-arc decision on the source ROI."""
    boundary = cv2.morphologyEx(
        map_mask,
        cv2.MORPH_GRADIENT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
    )
    unseen_halo = cv2.dilate(
        unvisible_mask,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )
    interface = cv2.bitwise_and(boundary, unseen_halo)
    regular_halo = cv2.dilate(
        regular_mask,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )
    non_regular = cv2.bitwise_and(interface, cv2.bitwise_not(regular_halo))
    out = image.copy()
    out[non_regular > 0] = (0, 145, 255)
    out[regular_mask > 0] = (255, 185, 0)
    out = cv2.addWeighted(image, 0.50, out, 0.50, 0.0)
    cv2.rectangle(out, (16, 16), (285, 80), (14, 20, 29), -1)
    cv2.rectangle(out, (28, 31), (50, 53), (255, 185, 0), -1)
    cv2.putText(out, "regular boundary", (62, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.rectangle(out, (28, 58), (50, 80), (0, 145, 255), -1)
    cv2.putText(out, "non-regular boundary", (62, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    return out


def _score_overview(lab_l: np.ndarray, background_score: np.ndarray, fog_score: np.ndarray, ambiguous: np.ndarray) -> np.ndarray:
    lab_bgr = cv2.cvtColor(lab_l, cv2.COLOR_GRAY2BGR)
    background_heat = cv2.applyColorMap(background_score, cv2.COLORMAP_MAGMA)
    fog_heat = cv2.applyColorMap(fog_score, cv2.COLORMAP_VIRIDIS)
    ambiguous_bgr = _colour_mask(ambiguous, (0, 220, 255))
    tiles = [
        _label(_fit(lab_bgr), "Lab-L enhanced"),
        _label(_fit(background_heat), "background score"),
        _label(_fit(fog_heat), "fog score"),
        _label(_fit(ambiguous_bgr), "ambiguous"),
    ]
    return np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline fog/background mask diagnostic.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--config", type=Path, default=LOCALIZER_ROOT / "config.yaml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    image = imread_unicode(args.image, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(args.image)
    cfg = load_yaml(args.config)
    icon_ignore = build_fast_map_icon_ignore_mask(image, cfg)
    player_ignore = build_fast_player_marker_ignore_mask(image, cfg)
    ignore = cv2.bitwise_or(icon_ignore, player_ignore)
    segmentation = segment_map(image, cfg, ignore_mask=ignore, semantic_fill_mask=ignore)
    dark_area = dark_area_preprocess_diagnostics(
        image,
        segmentation.unvisible_mask,
        ignore,
        cfg.get("preprocess", {}),
    )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    masks = {
        "original_roi": image,
        "corridor_mask": segmentation.corridor_mask,
        "room_mask": segmentation.room_mask,
        "map_mask": segmentation.map_mask,
        "visible_mask": segmentation.visible_mask,
        "regular_boundary_mask": regular_structure_boundary_mask(
            segmentation.map_mask,
            cfg.get("preprocess", {}),
            force_regular_mask=ignore,
        ),
        "ignore_mask": ignore,
        "unvisible_mask": segmentation.unvisible_mask,
        "fog_likelihood_mask": segmentation.fog_likelihood_mask,
        "known_background_mask": segmentation.known_background_mask,
        "fog_mask": segmentation.unknown_mask,
        "valid_mask": segmentation.valid_mask,
        "edge_mask": segmentation.edge_mask,
    }
    for name, mask in masks.items():
        imwrite_unicode(output / f"{name}.png", mask)
    imwrite_unicode(
        output / "boundary_classification_overlay.png",
        _boundary_classification_overlay(
            image,
            segmentation.map_mask,
            segmentation.unvisible_mask,
            masks["regular_boundary_mask"],
        ),
    )
    imwrite_unicode(output / "lab_l_enhanced.png", dark_area.lab_l_enhanced)
    imwrite_unicode(output / "background_score.png", dark_area.background_score)
    imwrite_unicode(output / "fog_score.png", dark_area.fog_score)
    imwrite_unicode(output / "ambiguous_mask.png", dark_area.ambiguous_mask)
    imwrite_unicode(output / "background_score_heatmap.png", cv2.applyColorMap(dark_area.background_score, cv2.COLORMAP_MAGMA))
    imwrite_unicode(output / "fog_score_heatmap.png", cv2.applyColorMap(dark_area.fog_score, cv2.COLORMAP_VIRIDIS))
    imwrite_unicode(
        output / "dark_area_preprocess_overview.png",
        _score_overview(
            dark_area.lab_l_enhanced,
            dark_area.background_score,
            dark_area.fog_score,
            dark_area.ambiguous_mask,
        ),
    )
    imwrite_unicode(output / "classification_overlay.png", _classification_overlay(image, masks))
    imwrite_unicode(output / "overview.png", _overview(image, masks))
    print("output=", output)
    for name, mask in masks.items():
        if len(mask.shape) == 2:
            print(f"{name}={cv2.countNonZero(mask)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
