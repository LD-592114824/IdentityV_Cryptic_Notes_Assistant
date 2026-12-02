from __future__ import annotations

import cv2
import numpy as np


def compute_superpixels(image: np.ndarray, target_area: int = 49, min_segments: int = 6000,
                        max_segments: int = 16000, compactness: float = 8, sigma: float = 1) -> tuple[np.ndarray, str]:
    desired = int(np.clip(image.shape[0] * image.shape[1] / target_area, min_segments, max_segments))
    try:
        from skimage.segmentation import slic
        labels = slic(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), n_segments=desired,
                      compactness=compactness, sigma=sigma, start_label=0)
        return labels.astype(np.int32), "skimage.slic"
    except ImportError:
        # Deterministic grid fallback preserves Alt-click behavior without
        # pretending to be SLIC when scikit-image is unavailable.
        side = max(2, int(round(np.sqrt(target_area))))
        yy, xx = np.indices(image.shape[:2])
        labels = (yy // side) * ((image.shape[1] + side - 1) // side) + (xx // side)
        return labels.astype(np.int32), "grid_fallback"


def paint_superpixel(mask: np.ndarray, labels: np.ndarray, x: int, y: int, value: int = 255) -> None:
    mask[labels == labels[y, x]] = value
