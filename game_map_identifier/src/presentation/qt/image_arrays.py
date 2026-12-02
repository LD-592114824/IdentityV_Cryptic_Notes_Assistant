"""Color conversion for display without loading OpenCV in the Qt process."""
import numpy as np


def display_rgb(array):
    if array.ndim == 2:
        return np.repeat(array[:, :, None], 3, axis=2)
    order = [2, 1, 0, 3] if array.shape[2] == 4 else [2, 1, 0]
    return np.ascontiguousarray(array[:, :, order])
