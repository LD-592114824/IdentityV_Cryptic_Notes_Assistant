"""Vertical tab coordinates from the user's 2560x1440 game capture.

Only the layout changes; selection uses the existing backplate brightness scorer.
All coordinates below refer to the centered game UI canvas, not desktop pixels.
"""
from dataclasses import dataclass

REFERENCE_SIZE = (2560, 1440)
DEFAULT_MAP_ROI = (830, 41, 1474, 1332)
TAB_BOXES = {f'b{i+1}': (2206, 220+115*i, 72, 85) for i in range(4)}
TAB_STRIP = (2192, 200, 100, 470)


@dataclass(frozen=True)
class FloorReading:
    game_floor: int | None
    margin: float
    excluded_rect: tuple[int, int, int, int]
    details: dict


def read_floor_tabs(image, *, reference_map_roi=DEFAULT_MAP_ROI,
                    reference_size=REFERENCE_SIZE, minimum_margin=12.0):
    from .gui import detect_open_map_floor
    from .capture import scale_reference_roi
    # Convert canvas-space tabs to map-ROI-local normalized boxes. Window origin
    # and letterboxing have already been applied by capture_location_roi.
    mx, my, mw, mh = reference_map_roi
    if min(mw, mh, *reference_size) <= 0:
        raise ValueError('invalid floor detection reference geometry')
    def local(box):
        x,y,w,h=scale_reference_roi(box,reference_size=REFERENCE_SIZE,target_size=reference_size)
        return ((x-mx)/mw, (y-my)/mh, w/mw, h/mh)
    boxes={key:local(box) for key,box in TAB_BOXES.items()}
    x,y,w,h=local(TAB_STRIP)
    height,width=image.shape[:2]
    x0,y0=max(0,round(x*width)),max(0,round(y*height))
    x1,y1=min(width,round((x+w)*width)),min(height,round((y+h)*height))
    excluded=(x0,y0,max(0,x1-x0),max(0,y1-y0))
    details={'layout':'phosphorosis_vertical_b1_b4','reference_size':list(reference_size),
             'reference_map_roi':list(reference_map_roi),'excluded_rect':list(excluded)}
    try:
        key,margin,_,_=detect_open_map_floor(image,minimum_margin=minimum_margin,
            available_floors=tuple(TAB_BOXES),tab_boxes_normalized=boxes,debug_details=details)
        return FloorReading(-int(key[1:]),margin,excluded,details)
    except ValueError as exc:
        details['reason']=str(exc)
        return FloorReading(None,0.,excluded,details)
