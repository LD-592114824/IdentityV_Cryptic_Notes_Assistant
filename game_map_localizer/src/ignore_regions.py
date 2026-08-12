from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _resolve_roi(item: list[float | int], width: int, height: int) -> tuple[int, int, int, int] | None:
    if len(item) != 4:
        return None
    values = [float(v) for v in item]
    if all(0.0 <= v <= 1.0 for v in values):
        x = int(round(values[0] * width))
        y = int(round(values[1] * height))
        w = int(round(values[2] * width))
        h = int(round(values[3] * height))
    else:
        x, y, w, h = [int(round(v)) for v in values]
    if w <= 0 or h <= 0:
        return None
    x1 = max(0, min(width, x))
    y1 = max(0, min(height, y))
    x2 = max(0, min(width, x + w))
    y2 = max(0, min(height, y + h))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2 - x1, y2 - y1


def build_static_ignore_mask(shape: tuple[int, int] | tuple[int, int, int], cfg: dict[str, Any]) -> np.ndarray:
    height, width = int(shape[0]), int(shape[1])
    mask = np.zeros((height, width), dtype=np.uint8)
    for item in cfg.get("static_ignore_rois", []) or []:
        if not isinstance(item, list):
            continue
        roi = _resolve_roi(item, width, height)
        if roi is None:
            continue
        x, y, w, h = roi
        mask[y : y + h, x : x + w] = 255
    dilate = int(cfg.get("static_ignore_dilate", 0))
    if dilate > 0 and cv2.countNonZero(mask) > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate, dilate))
        mask = cv2.dilate(mask, kernel, iterations=1)
    return mask
