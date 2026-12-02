"""Updated vertical tabs, using real strips from both supplied screenshots."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.capture import CaptureTarget
from src.gui import detect_open_map_floor, floor_detection_search_roi
from src.location_capture import capture_location_roi
from src.misfortune_floor import misfortune_floor_layout, apply_misfortune_floor_ignore, TAB_BOXES
from src.utils import imread_unicode

ROOT = Path(__file__).resolve().parents[1]
APP = dict(alignment_fullscreen_transform_enabled=True,
           alignment_reference_capture_size=[2560, 1440],
           alignment_screen_capture_roi=[830, 41, 1474, 1332],
           alignment_map_roi=[0, 0, 1474, 1332])


def real_tab_canvas(profile):
    image = np.full((1440, 2560, 3), 30, np.uint8)
    image[200:670, 2192:2292] = imread_unicode(
        ROOT/f'tests/fixtures/misfortune_floor/{profile}_vertical_tabs.png')
    return image


@pytest.mark.parametrize('profile,expected', [('difficulty', '1st'), ('nightmare', '2nd')])
@pytest.mark.parametrize('size,origin', [((2560,1440),(0,0)), ((1920,1080),(150,80)),
    ((1280,720),(20,40)), ((2560,1600),(100,30)), ((3440,1440),(-50,80))])
def test_real_tabs_through_capture_transform(monkeypatch, profile, expected, size, origin):
    from src import location_capture
    width, height = size
    scale = min(width/2560, height/1440)
    cw, ch = round(2560*scale), round(1440*scale)
    ox, oy = (width-cw)//2, (height-ch)//2
    canvas = np.zeros((height,width,3), np.uint8)
    canvas[oy:oy+ch,ox:ox+cw] = cv2.resize(real_tab_canvas(profile), (cw,ch))
    target = CaptureTarget(*origin,width,height,'game_client','Identity V')
    monkeypatch.setattr(location_capture, 'resolve_game_capture_target', lambda *a, **k: target)
    def grab(rect):
        x,y,w,h = rect
        return canvas[y-origin[1]:y-origin[1]+h,x-origin[0]:x-origin[0]+w].copy()
    monkeypatch.setattr(location_capture, 'grab_screen_roi', grab)
    _, image, _ = capture_location_roi(APP, capture_key='alignment_screen_capture_roi',
                                      map_roi_key='alignment_map_roi', message='test')
    strip, boxes = misfortune_floor_layout(APP,profile)
    details = {}
    floor, margin, *_ = detect_open_map_floor(image, available_floors=tuple(boxes),
        tab_boxes_normalized=boxes, debug_details=details)
    assert floor == expected and margin > 50
    assert details['anchor_source'] == 'explicit_tab_backplates'
    x0,y0,x1,y1 = floor_detection_search_roi((image.shape[1],image.shape[0]),strip)
    for bx0,by0,bx1,by1 in details['tab_boxes'].values():
        assert x0 <= bx0 < bx1 <= x1 and y0 <= by0 < by1 <= y1


@pytest.mark.parametrize('profile,selected', [(p,f) for p,boxes in TAB_BOXES.items() for f in boxes])
def test_each_floor_uses_same_brightness_scorer(profile,selected):
    image = np.full((1440,2560,3), 30, np.uint8)
    for floor,(x,y,w,h) in TAB_BOXES[profile].items():
        image[y:y+h,x:x+w] = 115 if floor == selected else 45
    _, boxes = misfortune_floor_layout(APP,profile)
    assert detect_open_map_floor(image[41:1373,830:2304], available_floors=tuple(boxes),
                                  tab_boxes_normalized=boxes)[:2] == (selected,70)


def test_cropped_map_roi_offsets_and_difficulty_does_not_sample_basement():
    app = dict(APP, alignment_map_roi=[20,30,1454,1302])
    strip,boxes = misfortune_floor_layout(app,'difficulty')
    image = real_tab_canvas('difficulty')[71:1373,850:2304]
    assert set(boxes) == {'1st','2nd'}
    assert detect_open_map_floor(image,available_floors=tuple(boxes),tab_boxes_normalized=boxes)[0] == '1st'


@pytest.mark.parametrize('profile', ['difficulty','nightmare'])
def test_missing_or_ambiguous_selected_tab_does_not_guess(profile):
    _,boxes = misfortune_floor_layout(APP,profile)
    with pytest.raises(ValueError, match='unable to determine'):
        detect_open_map_floor(np.full((1332,1474,3),40,np.uint8),
                             available_floors=tuple(boxes),tab_boxes_normalized=boxes)


@pytest.mark.parametrize('profile', ['difficulty', 'nightmare'])
@pytest.mark.parametrize('size', [(1474,1332),(1106,999),(737,666)])
def test_localization_excludes_all_tabs_without_covering_map(profile,size):
    original = [[0.71,0,0.29,0.13],[0,0.86,1,0.14]]
    cfg = {'static_ignore_rois': original}
    apply_misfortune_floor_ignore(cfg,APP,profile)
    apply_misfortune_floor_ignore(cfg,APP,profile)
    assert len(cfg['static_ignore_rois']) == 3
    assert cfg['static_ignore_rois'][:2] == original
    assert len(original) == 2  # Do not mutate a shared base config.
    x,y,w,h = cfg['static_ignore_rois'][-1]
    width,height = size
    ignore_box = (round(x*width),round(y*height),round((x+w)*width),round((y+h)*height))
    _,tabs = misfortune_floor_layout(APP,profile)
    for tx,ty,tw,th in tabs.values():
        assert ignore_box[0] < round(tx*width) < round((tx+tw)*width) < ignore_box[2]
        assert ignore_box[1] < round(ty*height) < round((ty+th)*height) < ignore_box[3]
    assert x > 0.9 and w < 0.1  # The central map remains available.


def test_tab_ignore_is_clipped_when_capture_excludes_the_tabs():
    cfg = {'static_ignore_rois': [[0,0.86,1,0.14]]}
    app = dict(APP, alignment_map_roi=[0,0,800,800])
    apply_misfortune_floor_ignore(cfg,app,'nightmare')
    assert cfg['static_ignore_rois'] == [[0,0.86,1,0.14]]
