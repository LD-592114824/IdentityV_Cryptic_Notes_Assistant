from __future__ import annotations

import cv2
import numpy as np


def check_quality(state, *, structure_distance: float = 18.0) -> list[dict[str, str]]:
    issues = []
    if np.any((state.manual_fog > 0) & (state.manual_bg > 0)):
        issues.append({"severity": "error", "message": "Fog/BG manual scribbles overlap"})
    manual = (state.manual_fog > 0) | (state.manual_bg > 0)
    if np.any(manual & (state.ignore > 0)):
        issues.append({"severity": "warning", "message": "Manual Fog/BG scribble lies in structure/ignore"})
    if np.any(state.manual_bg):
        distance = cv2.distanceTransform((state.structure_ignore == 0).astype(np.uint8), cv2.DIST_L2, 5)
        if np.any((state.manual_bg > 0) & (distance > structure_distance)):
            issues.append({"severity": "warning", "message": "Manual BG exists far from structure"})
    if np.count_nonzero(state.transition) > state.transition.size * 0.5:
        issues.append({"severity": "warning", "message": "Transition covers more than 50%"})
    return issues


def uncertain_regions(probability: np.ndarray, low: float = 0.30, high: float = 0.70):
    mask = ((probability > low) & (probability < high)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    regions = []
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        regions.append((int(area), (int(x), int(y), int(x + width), int(y + height))))
    return [bbox for _area, bbox in sorted(regions, reverse=True)]
