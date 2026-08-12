from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class SegmentationResult:
    corridor_mask: np.ndarray
    room_mask: np.ndarray
    map_mask: np.ndarray
    edge_mask: np.ndarray
    yellow_door_mask: np.ndarray
    stair_mask: np.ndarray
    visible_mask: np.ndarray
    # Three-state ROI evidence for geometric verification. valid_mask contains
    # visible structure plus reliable known-negative background. Everything
    # else outside ignore_mask remains unknown fog.
    valid_mask: np.ndarray | None = None
    unknown_mask: np.ndarray | None = None
    ignore_mask: np.ndarray | None = None
    known_background_mask: np.ndarray | None = None


def mask_from_hsv_ranges(
    image_bgr: np.ndarray,
    ranges: list[list[int]],
    *,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    out = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    for item in ranges or []:
        if len(item) != 6:
            continue
        lo = np.array(item[:3], dtype=np.uint8)
        hi = np.array(item[3:], dtype=np.uint8)
        out = cv2.bitwise_or(out, cv2.inRange(hsv, lo, hi))
    return out


def cleanup_mask(mask: np.ndarray, kernel_size: int = 3, close_iter: int = 1, open_iter: int = 1) -> np.ndarray:
    if kernel_size <= 1:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    out = mask
    if close_iter:
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    if open_iter:
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel, iterations=open_iter)
    return out


def visible_mask(
    image_bgr: np.ndarray,
    colors_cfg: dict[str, Any],
    *,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    dark_v = int(colors_cfg.get("dark_background_v_max", 38))
    s_min = int(colors_cfg.get("visible_s_min", 14))
    v_min = int(colors_cfg.get("visible_v_min", 42))
    mask = ((val > v_min) & ((sat > s_min) | (val > dark_v + 35))).astype(np.uint8) * 255
    return cleanup_mask(mask, 3, close_iter=1, open_iter=1)


def edges_from_map_mask(map_mask: np.ndarray, canny1: int, canny2: int) -> np.ndarray:
    blurred = cv2.GaussianBlur(map_mask, (3, 3), 0)
    edges = cv2.Canny(blurred, int(canny1), int(canny2))
    return cleanup_mask(edges, 3, close_iter=1, open_iter=0)


def known_background_from_dark_rim(
    image_bgr: np.ndarray,
    map_mask: np.ndarray,
    ignore_mask: np.ndarray,
    colors_cfg: dict[str, Any],
    preprocess_cfg: dict[str, Any],
    *,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    """Return only the deep background rim immediately outside visible structure."""
    if cv2.countNonZero(map_mask) == 0:
        return np.zeros_like(map_mask)
    if hsv is None:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2]
    dark_max = int(colors_cfg.get("known_background_v_max", colors_cfg.get("dark_background_v_max", 45)))
    dark = np.where(value <= dark_max, 255, 0).astype(np.uint8)
    radius = max(1, int(preprocess_cfg.get("known_background_max_distance", 16)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    near_structure = cv2.dilate(map_mask, kernel)
    rim = cv2.bitwise_and(dark, near_structure)
    rim = cv2.bitwise_and(rim, cv2.bitwise_not(map_mask))
    rim = cv2.bitwise_and(rim, cv2.bitwise_not(ignore_mask))
    return cleanup_mask(rim, 3, close_iter=1, open_iter=0)


def stair_mask_from_stripes(image_bgr: np.ndarray, prep: dict[str, Any]) -> np.ndarray:
    """Extract neutral horizontal and vertical stripe evidence from a map ROI."""
    cfg = prep.get("stairs", {})
    out = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    if not isinstance(cfg, dict) or not bool(cfg.get("enabled", False)):
        return out

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(
        cv2.GaussianBlur(gray, (3, 3), 0),
        int(cfg.get("edge_canny1", 50)),
        int(cfg.get("edge_canny2", 120)),
    )
    line_length = max(2, int(cfg.get("line_min_length", 3)))
    horizontal = cv2.morphologyEx(
        edges,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (line_length, 1)),
    )
    vertical = cv2.morphologyEx(
        edges,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, line_length)),
    )
    return cv2.bitwise_or(horizontal, vertical)


def segment_map(
    image_bgr: np.ndarray,
    cfg: dict[str, Any],
    *,
    ignore_mask: np.ndarray | None = None,
    infer_known_background: bool = True,
    structure_only: bool = False,
) -> SegmentationResult:
    colors = cfg.get("colors", {})
    prep = cfg.get("preprocess", {})
    kernel_size = int(prep.get("morph_kernel", 3))
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    corridor = mask_from_hsv_ranges(image_bgr, colors.get("corridor_hsv", []), hsv=hsv)
    room = mask_from_hsv_ranges(image_bgr, colors.get("room_hsv", []), hsv=hsv)
    door = (
        mask_from_hsv_ranges(image_bgr, colors.get("yellow_door_hsv", []), hsv=hsv)
        if not structure_only
        else np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    )
    stairs = (
        stair_mask_from_stripes(image_bgr, prep)
        if not structure_only
        else np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    )
    corridor = cleanup_mask(corridor, kernel_size)
    room = cleanup_mask(room, kernel_size)
    door = cleanup_mask(door, 3, close_iter=0, open_iter=1)
    vis = visible_mask(image_bgr, colors, hsv=hsv)
    if ignore_mask is not None:
        inv_ignore = cv2.bitwise_not(ignore_mask)
        corridor = cv2.bitwise_and(corridor, inv_ignore)
        room = cv2.bitwise_and(room, inv_ignore)
        door = cv2.bitwise_and(door, inv_ignore)
        stairs = cv2.bitwise_and(stairs, inv_ignore)
        vis = cv2.bitwise_and(vis, inv_ignore)
    else:
        ignore_mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    map_mask = cv2.bitwise_or(corridor, room)
    map_mask = cv2.bitwise_and(map_mask, vis)
    edge = edges_from_map_mask(map_mask, int(prep.get("edge_canny1", 45)), int(prep.get("edge_canny2", 135)))
    # known_background is observation-side negative evidence. A clean template
    # is complete structure and must never infer this channel from its colors.
    if infer_known_background and not structure_only:
        known_background = known_background_from_dark_rim(
            image_bgr,
            map_mask,
            ignore_mask,
            colors,
            prep,
            hsv=hsv,
        )
    else:
        known_background = np.zeros_like(map_mask)
    valid = cv2.bitwise_or(map_mask, known_background)
    unknown = cv2.bitwise_not(cv2.bitwise_or(valid, ignore_mask))
    return SegmentationResult(
        corridor,
        room,
        map_mask,
        edge,
        door,
        stairs,
        vis,
        valid,
        unknown,
        ignore_mask,
        known_background,
    )


def apply_additional_ignore_mask(
    image_bgr: np.ndarray,
    segmentation: SegmentationResult,
    ignore_mask: np.ndarray,
    cfg: dict[str, Any],
) -> SegmentationResult:
    """Apply a late-arriving ignore mask without repeating HSV segmentation."""
    colors = cfg.get("colors", {})
    prep = cfg.get("preprocess", {})
    inv_ignore = cv2.bitwise_not(ignore_mask)
    corridor = cv2.bitwise_and(segmentation.corridor_mask, inv_ignore)
    room = cv2.bitwise_and(segmentation.room_mask, inv_ignore)
    door = cv2.bitwise_and(segmentation.yellow_door_mask, inv_ignore)
    stairs = cv2.bitwise_and(segmentation.stair_mask, inv_ignore)
    vis = cv2.bitwise_and(segmentation.visible_mask, inv_ignore)
    map_mask = cv2.bitwise_and(cv2.bitwise_or(corridor, room), vis)
    edge = edges_from_map_mask(map_mask, int(prep.get("edge_canny1", 45)), int(prep.get("edge_canny2", 135)))
    known_background = known_background_from_dark_rim(image_bgr, map_mask, ignore_mask, colors, prep)
    valid = cv2.bitwise_or(map_mask, known_background)
    unknown = cv2.bitwise_not(cv2.bitwise_or(valid, ignore_mask))
    return SegmentationResult(
        corridor, room, map_mask, edge, door, stairs, vis, valid, unknown, ignore_mask, known_background
    )
