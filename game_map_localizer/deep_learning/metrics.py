from __future__ import annotations
import numpy as np


def binary_metrics(probability: np.ndarray, label: np.ndarray, valid: np.ndarray, threshold: float = 0.95) -> dict[str, float]:
    mask = valid & (label != 255)
    truth_bg = (label == 1) & mask
    pred_bg = (probability >= threshold) & mask
    tp = int(np.count_nonzero(truth_bg & pred_bg)); fp = int(np.count_nonzero((~truth_bg) & pred_bg)); fn = int(np.count_nonzero(truth_bg & (~pred_bg)))
    fog = (~truth_bg) & mask
    return {"bg_precision": tp / max(1, tp + fp), "bg_recall": tp / max(1, tp + fn), "fog_to_bg_fpr": fp / max(1, int(np.count_nonzero(fog))), "tp": tp, "fp": fp, "fn": fn}
