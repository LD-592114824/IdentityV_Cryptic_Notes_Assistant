"""Misfortune floor-tab geometry from the 2026-11-05 vertical-layout update.

Selection uses the shared backplate brightness scorer. The same geometry
also excludes these UI tabs from localization after the floor has been read.
"""
from .capture import scale_reference_roi
from functools import lru_cache

import cv2
import numpy as np

REFERENCE_SIZE = (2560, 1440)
DEFAULT_CAPTURE_ROI = (830, 41, 1474, 1332)
TAB_BOXES = {
    'difficulty': {'2nd': (2206, 220, 72, 85), '1st': (2206, 335, 72, 85)},
    'nightmare': {'2nd': (2206, 335, 72, 85), '1st': (2206, 450, 72, 85),
                  'b1': (2206, 565, 72, 85)},
}
TAB_STRIPS = {'difficulty': (2192, 200, 100, 240), 'nightmare': (2192, 315, 100, 355)}


def _normalize_box(app, box):
    reference = tuple(app.get('alignment_reference_capture_size',
        app.get('alignment_reference_game_window_size', REFERENCE_SIZE)))
    capture = app.get(app.get('alignment_screen_capture_roi_key', 'alignment_screen_capture_roi'), DEFAULT_CAPTURE_ROI)
    local = app.get(app.get('alignment_map_roi_key', 'alignment_map_roi'), (0, 0, capture[2], capture[3]))
    x, y, w, h = scale_reference_roi(box, reference_size=REFERENCE_SIZE, target_size=reference)
    return ((x-capture[0]-local[0])/local[2], (y-capture[1]-local[1])/local[3], w/local[2], h/local[3])


@lru_cache(maxsize=16)
def _floor_anchor(profile, width, height):
    from .distribution import install_root
    filename = 'nightmare_b1.png' if profile == 'nightmare' else 'difficulty_2nd.png'
    path = install_root() / 'assets/ui/floor_tabs' / filename
    template = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if template is None:
        raise ValueError('unable to load floor-tab anchor')
    interpolation = cv2.INTER_AREA if width < template.shape[1] or height < template.shape[0] else cv2.INTER_LINEAR
    return cv2.resize(template, (width, height), interpolation=interpolation)


def locate_misfortune_floor_layout(image, app, profile, *, debug_details=None, position_cache=None, capture_size=None):
    """Verify cached geometry locally; reacquire in the narrow full-height column.

    Cache only the offset, never a floor or a frame. Both profiles still use
    the existing backplate scorer on each capture. Absolute NCC handles dark
    selected and light unselected glyphs. Missing anchors never reuse stale
    coordinates or fall back to the old fixed layout.
    """
    profile = str(profile).strip().lower()
    strip, boxes = misfortune_floor_layout(app, profile)
    height, width = image.shape[:2]
    def pixels(box):
        x, y, w, h = _normalize_box(app, box)
        return round(x*width), round(y*height), round((x+w)*width), round((y+h)*height)
    anchor_y = 585 if profile == 'nightmare' else 240
    ax0, ay0, ax1, ay1 = pixels((2220, anchor_y, 45, 40))
    x0, _, x1, _ = pixels((2212, anchor_y, 61, 40))
    if not (0 <= x0 < x1 <= width and ay1 > ay0 and ax1 > ax0):
        if position_cache is not None:
            position_cache.clear()
        raise ValueError('floor-tab anchor search is outside the map ROI')
    template = _floor_anchor(profile, ax1-ax0, ay1-ay0)
    # 1440p and 1600p can yield identically sized map ROIs after the centered
    # canvas transform, so include the game client size as well as ROI geometry.
    key = (profile, tuple(capture_size) if capture_size is not None else None,
           width, height, ax0, ay0, ax1, ay1, strip, tuple(boxes.values()))
    cached = position_cache.get('offset') if position_cache is not None and position_cache.get('key') == key else None
    if position_cache is not None and cached is None:
        position_cache.clear()
    radius = max(1, round(template.shape[0]*0.4))
    attempts = []

    def search(y0, y1, stage):
        if y1-y0 < template.shape[0]:
            return None
        part = image[y0:y1, x0:x1]
        gray = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY) if part.ndim == 3 else part
        scores = np.abs(cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED))
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        _, best, _, (px, py) = cv2.minMaxLoc(scores)
        scores[max(0, py-radius):py+radius+1] = 0
        runner = float(scores.max())
        dx, dy = x0+px-ax0, y0+py-ay0
        def shift(box):
            x, y, w, h = box
            return (x+dx/width, y+dy/height, w, h)
        moved = {name: shift(box) for name, box in boxes.items()}
        inside = all(0 <= x < x+w <= 1 and 0 <= y < y+h <= 1 for x,y,w,h in moved.values())
        accepted = best >= 0.90 and best-runner >= 0.08 and inside
        attempts.append(dict(stage=stage, score=float(best), runner=runner,
                             search=[x0,y0,x1,y1], accepted=accepted))
        if not accepted:
            return None
        if position_cache is not None:
            position_cache.update(key=key, offset=(dx,dy))
        if debug_details is not None:
            debug_details.update(layout_anchor_source=profile+'_abs_ncc',
                layout_anchor_score=float(best), layout_anchor_runner=runner,
                layout_anchor_search=[x0,y0,x1,y1], layout_offset_pixels=[dx,dy],
                layout_search_stage=stage, layout_search_attempts=attempts)
        return shift(strip), moved

    if cached is not None:
        pad = max(2, round(template.shape[0]*0.5))
        result = search(max(0,ay0+cached[1]-pad), min(height,ay1+cached[1]+pad), 'local')
        if result is not None:
            return result
    result = search(0, height, 'column')
    if result is not None:
        return result
    if position_cache is not None:
        position_cache.clear()
    if debug_details is not None:
        debug_details['layout_search_attempts'] = attempts
    raise ValueError('unable to locate reliable floor tabs in the vertical column')


def misfortune_floor_layout(app, profile, *, strip_padding=0):
    """Return ROI-local normalized strip and boxes, independent of screen origin.

    capture_location_roi already applies the game canvas transform and client
    origin. Normalize in its reference map ROI so neither offset is added twice.
    """
    profile = str(profile).strip().lower()
    boxes = TAB_BOXES[profile]
    reference = tuple(app.get('alignment_reference_capture_size',
        app.get('alignment_reference_game_window_size', REFERENCE_SIZE)))
    capture = app.get(app.get('alignment_screen_capture_roi_key', 'alignment_screen_capture_roi'),
                      DEFAULT_CAPTURE_ROI)
    local_roi = app.get(app.get('alignment_map_roi_key', 'alignment_map_roi'),
                        (0, 0, capture[2], capture[3]))
    mx, my = capture[0]+local_roi[0], capture[1]+local_roi[1]
    mw, mh = local_roi[2:4]
    if min(mw, mh, *reference) <= 0:
        raise ValueError('invalid misfortune floor detection geometry')

    def normalize(box):
        x, y, w, h = scale_reference_roi(box, reference_size=REFERENCE_SIZE, target_size=reference)
        return ((x-mx)/mw, (y-my)/mh, w/mw, h/mh)

    x, y, w, h = TAB_STRIPS[profile]
    strip = (x-strip_padding, y-strip_padding, w+2*strip_padding, h+2*strip_padding)
    return normalize(strip), {key: normalize(box) for key, box in boxes.items()}


def apply_misfortune_floor_ignore(cfg, app, profile, *, detected_strip=None):
    """Exclude the complete tab strip, including its glow, before ROI cropping.

    Normalized coordinates survive both client scaling and reference-ROI
    resizing. Do not paint over the captured image: floor selection must still
    read the original backplates. Keep existing UI exclusions (bottom 14%).
    """
    if detected_strip is not None:
        x, y, w, h = detected_strip
        _, _, px, py = _normalize_box(app, (0, 0, 8, 8))
        x, y, w, h = x-px, y-py, w+2*px, h+2*py
    else:
        # A manually requested floor may have no verifiable UI anchor. Protect
        # the full narrow UI column then; never reuse another frame's strip.
        x, _, w, _ = _normalize_box(app, (2176, 0, 132, 1))
        y, h = 0.0, 1.0
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(1.0, x+w), min(1.0, y+h)
    regions = [list(region) for region in (cfg.get('static_ignore_rois') or [])]
    if x1 > x0 and y1 > y0:
        region = [x0, y0, x1-x0, y1-y0]
        if region not in regions:
            regions.append(region)
    cfg['static_ignore_rois'] = regions
    return cfg
