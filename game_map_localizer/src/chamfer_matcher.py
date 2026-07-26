from __future__ import annotations

import cv2
import numpy as np


def chamfer_score(template_distance: np.ndarray, unknown_edge: np.ndarray, top_left: tuple[int, int], scale: float) -> float:
    scaled = cv2.resize(
        unknown_edge,
        (max(1, int(round(unknown_edge.shape[1] * scale))), max(1, int(round(unknown_edge.shape[0] * scale)))),
        interpolation=cv2.INTER_NEAREST,
    )
    x, y = top_left
    h, w = scaled.shape[:2]
    th, tw = template_distance.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(tw, x + w), min(th, y + h)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    sx1, sy1 = x1 - x, y1 - y
    sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)
    edge_roi = scaled[sy1:sy2, sx1:sx2] > 0
    if int(edge_roi.sum()) < 20:
        return 0.0
    distances = template_distance[y1:y2, x1:x2][edge_roi]
    mean_dist = float(np.mean(np.clip(distances, 0.0, 30.0)))
    return float(np.exp(-mean_dist / 8.0))

