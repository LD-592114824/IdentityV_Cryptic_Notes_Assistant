from pathlib import Path
import cv2
import numpy as np
import pytest
from src import location_capture
from src.capture import CaptureTarget
from src.gui import detect_open_map_floor
from src.misfortune_floor import locate_misfortune_floor_layout,apply_misfortune_floor_ignore
from src.utils import imread_unicode

ROOT=Path(__file__).resolve().parents[1]
APP=dict(alignment_fullscreen_transform_enabled=True,alignment_reference_capture_size=[2560,1440],
         alignment_screen_capture_roi=[830,41,1474,1332],alignment_map_roi=[0,0,1474,1332])


@pytest.mark.parametrize('size',[(1280,801),(1280,800),(1920,1200),(2560,1600),(3200,2000)])
@pytest.mark.parametrize('origin',[(0,0),(-150,60)])
def test_real_16_10_column_through_capture_scaling(monkeypatch,size,origin):
    source=np.full((801,1280,3),30,np.uint8)
    source[:,1080:1160]=imread_unicode(ROOT/'tests/fixtures/misfortune_floor/difficulty_16_10_column.png')
    canvas=cv2.resize(source,size)
    target=CaptureTarget(*origin,*size,'offline','Identity V')
    monkeypatch.setattr(location_capture,'resolve_game_capture_target',lambda *a,**k:target)
    def grab(rect):
        x,y,w,h=rect;return canvas[y-origin[1]:y-origin[1]+h,x-origin[0]:x-origin[0]+w].copy()
    monkeypatch.setattr(location_capture,'grab_screen_roi',grab)
    capture,roi,_=location_capture.capture_location_roi(APP,capture_key='alignment_screen_capture_roi',map_roi_key='alignment_map_roi',message='test')
    cache={}
    for stage in ['column','local']:
        details={}
        strip,boxes=locate_misfortune_floor_layout(roi,APP,'difficulty',position_cache=cache,debug_details=details,capture_size=capture.target_size)
        assert details['layout_search_stage']==stage
        assert detect_open_map_floor(roi,available_floors=tuple(boxes),tab_boxes_normalized=boxes)[0]=='1st'
        cfg={};apply_misfortune_floor_ignore(cfg,APP,'difficulty',detected_strip=strip)
        x,y,w,h=cfg['static_ignore_rois'][0]
        for bx,by,bw,bh in boxes.values():
            assert x<=bx<bx+bw<=x+w and y<=by<by+bh<=y+h
        if size==(2560,1600):
            assert details['layout_offset_pixels']==[4,115]
            assert round(boxes['1st'][0]*roi.shape[1])+capture.roi[0]-origin[0]==2210


def test_aspect_change_invalidates_cache_even_with_identical_roi_dimensions():
    image=np.full((1440,2560,3),30,np.uint8)
    image[200:670,2192:2292]=imread_unicode(ROOT/'tests/fixtures/misfortune_floor/difficulty_vertical_tabs.png')
    roi=image[41:1373,830:2304]
    cache={}
    for size,expected in [((2560,1440),'column'),((2560,1440),'local'),((2560,1600),'column'),((2560,1600),'local')]:
        details={}
        locate_misfortune_floor_layout(roi,APP,'difficulty',position_cache=cache,debug_details=details,capture_size=size)
        assert details['layout_search_stage']==expected
