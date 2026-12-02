from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np


@dataclass
class RefinementResult:
    probability_bg: np.ndarray
    used_bbox: tuple[int, int, int, int]
    runtime_ms: float
    diagnostics: dict


def _robust_features(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    r, g, b = (rgb[:, :, i] for i in range(3))
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    chroma = np.maximum.reduce((r, g, b)) - np.minimum.reduce((r, g, b))
    boff = b - (r + g) * 0.5
    features = np.dstack((lab, hsv[:, :, 1], y, chroma, boff)).astype(np.float32)
    flat = features.reshape(-1, features.shape[2])
    median = np.median(flat, axis=0)
    mad = np.median(np.abs(flat - median), axis=0)
    return (features - median) / (1.4826 * mad + 1e-4)


def _bbox(mask: np.ndarray, margin: int) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if not len(xs):
        return 0, 0, mask.shape[1], mask.shape[0]
    return (max(0, int(xs.min()) - margin), max(0, int(ys.min()) - margin),
            min(mask.shape[1], int(xs.max()) + margin + 1), min(mask.shape[0], int(ys.max()) + margin + 1))


def refine(image: np.ndarray, fog_seed_mask: np.ndarray, bg_seed_mask: np.ndarray,
           ignore_mask: np.ndarray, bbox=None, *, beta: float = 90.0, margin: int = 48,
           previous_probability: np.ndarray | None = None) -> RefinementResult:
    if not np.any(fog_seed_mask) or not np.any(bg_seed_mask):
        raise ValueError("Random Walker requires both Fog and Background seeds")
    started = time.perf_counter()
    edit = (fog_seed_mask > 0) | (bg_seed_mask > 0) if bbox is None else np.zeros(fog_seed_mask.shape, bool)
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        edit[max(0, y0):y1, max(0, x0):x1] = True
    x0, y0, x1, y1 = _bbox(edit, margin)
    local_image = image[y0:y1, x0:x1]
    fog = fog_seed_mask[y0:y1, x0:x1] > 0
    bg = bg_seed_mask[y0:y1, x0:x1] > 0
    ignored = ignore_mask[y0:y1, x0:x1] > 0
    if not fog.any() or not bg.any():
        raise ValueError("Local refinement patch must contain both Fog and Background seeds")
    backend = "opencv_weighted_distance"
    try:
        from skimage.segmentation import random_walker
        markers = np.zeros(fog.shape, np.int32)
        markers[fog] = 1
        markers[bg] = 2
        markers[ignored] = -1
        probabilities = random_walker(_robust_features(local_image), markers, beta=beta,
                                      mode="bf", return_full_prob=True, channel_axis=-1)
        local_probability = probabilities[1].astype(np.float32)
        backend = "skimage.random_walker"
    except ImportError:
        features = _robust_features(local_image)
        fog_mean = features[fog].mean(axis=0)
        bg_mean = features[bg].mean(axis=0)
        fog_cost = np.linalg.norm(features - fog_mean, axis=2)
        bg_cost = np.linalg.norm(features - bg_mean, axis=2)
        fog_distance = cv2.distanceTransform((~fog).astype(np.uint8), cv2.DIST_L2, 5)
        bg_distance = cv2.distanceTransform((~bg).astype(np.uint8), cv2.DIST_L2, 5)
        fog_score = fog_distance + fog_cost * max(1.0, beta / 30.0)
        bg_score = bg_distance + bg_cost * max(1.0, beta / 30.0)
        local_probability = fog_score / np.maximum(fog_score + bg_score, 1e-6)
    local_probability[fog] = 0.0
    local_probability[bg] = 1.0
    local_probability[ignored] = 0.5
    output = previous_probability.copy() if previous_probability is not None else np.full(fog_seed_mask.shape, 0.5, np.float32)
    output[y0:y1, x0:x1] = local_probability
    return RefinementResult(output, (x0, y0, x1, y1), (time.perf_counter() - started) * 1000.0,
                            {"backend": backend, "beta": beta, "patch_shape": list(local_probability.shape)})
