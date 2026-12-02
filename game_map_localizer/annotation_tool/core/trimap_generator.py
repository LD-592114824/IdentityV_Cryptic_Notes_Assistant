from __future__ import annotations

import numpy as np


def build_trimap(probability_bg: np.ndarray, manual_fog: np.ndarray, manual_bg: np.ndarray,
                  explicit_transition: np.ndarray, structure_ignore: np.ndarray,
                  other_ignore: np.ndarray, threshold_fog: float = 0.10,
                  threshold_bg: float = 0.90,
                  auto_transition: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    label = np.full(probability_bg.shape, 255, np.uint8)
    weight = np.zeros(probability_bg.shape, np.uint8)
    label[probability_bg <= threshold_fog] = 0
    weight[probability_bg <= threshold_fog] = 255
    label[probability_bg >= threshold_bg] = 1
    weight[probability_bg >= threshold_bg] = 255
    if auto_transition is not None:
        auto = auto_transition > 0
        label[auto] = 255
        weight[auto] = 0
    # Manual labels are the authoritative training signal. Structure/icon
    # ignore masks are only used when importing automatic V7/Pilot proposals,
    # not when building the persisted trimap.
    label[manual_fog > 0] = 0
    weight[manual_fog > 0] = 255
    label[manual_bg > 0] = 1
    weight[manual_bg > 0] = 255
    ignored = explicit_transition > 0
    label[ignored] = 255
    weight[ignored] = 0
    return label, weight
