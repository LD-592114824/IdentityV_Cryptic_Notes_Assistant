"""Fixed-size entrance glyph detection in reference-resolution BGR ROI coordinates."""
from pathlib import Path

import cv2
import numpy as np

from .entrance_detection import EntranceDetection


NCC_THRESHOLD = 0.80
GLYPH_FILENAME = 'entrance_ncc.png'


def detect_glyph(image, glyph, *, cancel_callback=None):
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected BGR ROI')
    if cancel_callback is not None:
        cancel_callback()
    height, width = glyph.shape
    if image.shape[0] < height or image.shape[1] < width:
        return []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scores = cv2.matchTemplate(gray, glyph, cv2.TM_CCOEFF_NORMED)
    found = []
    while True:
        if cancel_callback is not None:
            cancel_callback()
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score < NCC_THRESHOLD:
            return found
        # Tight door/arrow bounds in the original 54 x 48 clean template patch.
        box = (x + 11*width/54, y + 5*height/48, x + 45*width/54, y + 42*height/48)
        found.append(EntranceDetection(box, score))
        scores[max(0,y-height//2):y+height//2+1, max(0,x-width//2):x+width//2+1] = -1


class EntranceNCCDetector:
    def __init__(self, path: Path):
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        glyph = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
        if glyph is None or glyph.shape != (32, 36) or np.ptp(glyph) == 0:
            raise ValueError('入口图标模板无效')
        self.glyph = glyph

    def detect(self, image, *, cancel_callback=None):
        return detect_glyph(image, self.glyph, cancel_callback=cancel_callback)
