"""Entrance coordinates constrain translation, never map identity or CV masks."""
from pathlib import Path
import hashlib
import json
import time
from threading import RLock

import cv2
import numpy as np

from .entrance_ncc import EntranceNCCDetector, GLYPH_FILENAME, NCC_THRESHOLD


class EntranceAnchors:
    def __init__(self, root):
        self.directory = Path(root)/'assets/modes/phosphorosis/entrance_detector'
        self.detector = None
        self.lock = RLock()
        self.validated = {}
        try:
            self.rows = json.loads((self.directory/'template_anchors.json').read_text(encoding='utf-8'))['templates']
        except (OSError, ValueError, KeyError, TypeError):
            self.rows = {}
        if not isinstance(self.rows, dict):
            self.rows = {}

    def template_point(self, floor):
        if floor.game_floor != -1:
            return None
        # New/replaced assets need reviewed coordinates; never reuse a stale
        # annotation just because a map number or filename stayed the same.
        stat = floor.path.stat()
        key = (floor.key, stat.st_size, stat.st_mtime_ns)
        if key not in self.validated:
            point = None
            row = self.rows.get(floor.key)
            if isinstance(row,dict) and row.get('sha256') == hashlib.sha256(floor.path.read_bytes()).hexdigest():
                box = row.get('bbox', [])
                if (isinstance(box,list) and len(box) == 4
                        and all(isinstance(v,(int,float)) for v in box) and np.isfinite(box).all()):
                    x1,y1,x2,y2 = box
                    if 0 <= x1 < x2 <= floor.width and 0 <= y1 < y2 <= floor.height:
                        point = ((x1+x2)/2, (y1+y2)/2)
            self.validated[key] = point
        return self.validated[key]

    def detect(self, image, checkpoint):
        started = time.perf_counter()
        details = dict(attempted=True, used=False, detector='ncc', threshold=NCC_THRESHOLD, detections=[])
        try:
            with self.lock:
                checkpoint()
                if self.detector is None:
                    self.detector = EntranceNCCDetector(self.directory/GLYPH_FILENAME)
                found = self.detector.detect(image, cancel_callback=checkpoint)
            found = [d for d in found if np.isfinite([*d.bbox, d.confidence]).all()
                     and 0 <= d.bbox[0] < d.bbox[2] <= image.shape[1]
                     and 0 <= d.bbox[1] < d.bbox[3] <= image.shape[0]]
            details['detections'] = [dict(bbox=list(d.bbox), center=list(d.center), confidence=d.confidence) for d in found]
            # Multiple distinct doors are ambiguous evidence: no arbitrary
            # highest-score anchor that could hide the correct alignment.
            if len(found) != 1:
                details['skip_reason'] = 'no_entrance' if not found else 'multiple_entrances'
                return None, details
            point = found[0].center
            details['roi_entrance'] = list(point)
            details['roi_center_relative_to_entrance'] = [image.shape[1]/2-point[0], image.shape[0]/2-point[1]]
            return point, details
        except (OSError, cv2.error, ValueError) as exc:
            details.update(skip_reason='detector_unavailable', error=str(exc))
            return None, details
        finally:
            details['detector_ms'] = (time.perf_counter()-started)*1000


def search_window(anchor, bounds, crop_offset, scale):
    """Expected CV top-left in processed-template pixels (before border pad)."""
    return dict(predicted_top_left=[anchor['template_point'][i] + scale *
        (bounds[i]-anchor['roi_point'][i]) - crop_offset[i] for i in range(2)],
        radius_px=anchor['radius_px'])
