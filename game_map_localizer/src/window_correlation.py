"""Reuse the observation DFT across equivalent, unmasked CCORR windows.

The arithmetic and block geometry follow OpenCV 5.0.0's generic crossCorr:
https://github.com/opencv/opencv/blob/5.0.0/modules/imgproc/src/templmatch.cpp
IPP-eligible shapes, other versions, and unrepeated shapes stay native. This
module changes neither the response domain nor its numerical precision.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable

import cv2
import numpy as np


_MAX_SPECTRA_BYTES = 16 * 1024 * 1024


def _geometry(patch_shape: tuple[int, int], image_shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    ph, pw = patch_shape
    ih, iw = image_shape
    rh, rw = ih - ph + 1, iw - pw + 1
    # At equality OpenCV can use IPP. Its rounding must not be replaced.
    if rh <= 0 or rw <= 0 or ph * pw * 4 <= ih * iw:
        return None
    bw = min(max(round(pw * 4.5), 256 - pw + 1), rw)
    bh = min(max(round(ph * 4.5), 256 - ph + 1), rh)
    dw = cv2.getOptimalDFTSize(bw + pw - 1)
    dh = cv2.getOptimalDFTSize(bh + ph - 1)
    if dh <= 0 or dw <= 0:
        return None
    dw = max(2, dw)
    return dh, dw, min(dh - ph + 1, rh), min(dw - pw + 1, rw)


def prepare_window_correlation(
    patch: np.ndarray,
    windows: list[tuple[int, int, int, int]],
) -> Callable[[np.ndarray], np.ndarray] | None:
    """Prepare one channel's invocation-local reuse, without retaining frames.

    Only repeated DFT sizes are retained, with a 16 MiB total spectra budget.
    A different patch must get a new callable. Input patches are read-only for
    the lifetime of the synchronous window loop, as in native matchTemplate.
    """
    if cv2.__version__ != "5.0.0" or patch.ndim != 2 or patch.dtype != np.float32 or len(windows) < 2:
        return None
    ph, pw = patch.shape
    counts: Counter[tuple[int, int]] = Counter()
    for x0, y0, x1, y1 in windows:
        geometry = _geometry(patch.shape, (y1 - y0 + ph, x1 - x0 + pw))
        if geometry is not None:
            counts[geometry[:2]] += 1
    selected: set[tuple[int, int]] = set()
    retained_bytes = 0
    # Stable insertion order avoids retaining different shapes on tied counts.
    for shape, count in counts.most_common():
        size = shape[0] * shape[1] * np.dtype(np.float64).itemsize
        if count >= 2 and retained_bytes + size <= _MAX_SPECTRA_BYTES:
            selected.add(shape)
            retained_bytes += size
    if not selected:
        return None
    spectra: dict[tuple[int, int], np.ndarray] = {}

    def correlate(image: np.ndarray) -> np.ndarray:
        if image.ndim != 2 or image.dtype != np.float32:
            return cv2.matchTemplate(image, patch, cv2.TM_CCORR)
        geometry = _geometry(patch.shape, image.shape)
        if geometry is None or geometry[:2] not in selected:
            return cv2.matchTemplate(image, patch, cv2.TM_CCORR)
        dh, dw, bh, bw = geometry
        key = (dh, dw)
        frequency = spectra.get(key)
        if frequency is None:
            frequency = np.zeros((dh, dw), np.float64)
            frequency[:ph, :pw] = patch
            cv2.dft(frequency, dst=frequency, nonzeroRows=ph)
            frequency.setflags(write=False)
            spectra[key] = frequency
        rh, rw = image.shape[0] - ph + 1, image.shape[1] - pw + 1
        result = np.empty((rh, rw), np.float32)
        work = np.empty((dh, dw), np.float64)
        for y in range(0, rh, bh):
            h = min(bh, rh - y)
            for x in range(0, rw, bw):
                w = min(bw, rw - x)
                ih, iw = h + ph - 1, w + pw - 1
                work.fill(0)
                work[:ih, :iw] = image[y:y+ih, x:x+iw]
                cv2.dft(work, dst=work, nonzeroRows=ih)
                cv2.mulSpectrums(work, frequency, 0, work, conjB=True)
                cv2.dft(work, dst=work, flags=cv2.DFT_INVERSE | cv2.DFT_SCALE, nonzeroRows=h)
                result[y:y+h, x:x+w] = work[:h, :w]
        return result

    return correlate
