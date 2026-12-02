from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.capture import CaptureTarget
from src.phosphorosis_floor import read_floor_tabs, TAB_BOXES, DEFAULT_MAP_ROI
from src.phosphorosis_joint import JointMatcher, Observation
from src.phosphorosis_runtime import JointController
from src.utils import imread_unicode

ROOT=Path(__file__).resolve().parents[1]


def real_tabs_canvas():
    """Only the unchanged tab strip is real; the rest is blank test canvas."""
    image=np.full((1440,2560,3),30,np.uint8)
    image[200:670,2192:2292]=imread_unicode(ROOT/'tests/fixtures/phosphorosis_floor/vertical_tabs.png')
    return image


@pytest.mark.parametrize('width,height',[(2560,1440),(1920,1080),(1280,720)])
def test_user_screenshot_strip_detects_minus_one_at_scaled_resolutions(width,height):
    image=real_tabs_canvas()[41:1373,830:2304]
    image=cv2.resize(image,(round(1474*width/2560),round(1332*height/1440)))
    reading=read_floor_tabs(image)
    assert reading.game_floor==-1 and reading.margin>50
    assert reading.details['anchor_source']=='explicit_tab_backplates'


@pytest.mark.parametrize('selected',[-1,-2,-3,-4])
def test_all_four_vertical_positions_use_brightness_not_digit_ocr(selected):
    image=np.full((1440,2560,3),30,np.uint8)
    for key,(x,y,w,h) in TAB_BOXES.items():
        image[y:y+h,x:x+w]=110 if -int(key[1:])==selected else 44
    reading=read_floor_tabs(image[41:1373,830:2304])
    assert reading.game_floor==selected and reading.margin==66


def test_ambiguous_or_cropped_tabs_never_default_to_minus_one():
    image=np.full((1332,1474,3),45,np.uint8)
    assert read_floor_tabs(image).game_floor is None
    assert read_floor_tabs(image,reference_map_roi=(0,0,1000,1000)).game_floor is None


@pytest.mark.parametrize('target_size,origin', [((2560,1440),(0,0)),((1920,1080),(200,130)),((2560,1600),(100,30))])
def test_live_capture_uses_vertical_tabs_with_client_origin_and_letterbox(monkeypatch,target_size,origin):
    from src import location_capture
    from test_phosphorosis_joint import backend
    width,height=target_size
    scale=min(width/2560,height/1440)
    canvas=np.zeros((height,width,3),np.uint8)
    cw,ch=round(2560*scale),round(1440*scale)
    ox,oy=(width-cw)//2,(height-ch)//2
    canvas[oy:oy+ch,ox:ox+cw]=cv2.resize(real_tabs_canvas(),(cw,ch))
    target=CaptureTarget(*origin,width,height,'game_client','Identity V')
    monkeypatch.setattr(location_capture,'resolve_game_capture_target',lambda *a,**k:target)
    def grab(rect):
        x,y,w,h=rect
        return canvas[y-origin[1]:y-origin[1]+h,x-origin[0]:x-origin[0]+w].copy()
    monkeypatch.setattr(location_capture,'grab_screen_roi',grab)
    b=backend();b.project_config.app.update(alignment_fullscreen_transform_enabled=True,
        alignment_reference_capture_size=[2560,1440],alignment_screen_capture_roi=list(DEFAULT_MAP_ROI),
        alignment_map_roi=[0,0,1474,1332])
    joint=JointController(b)
    roi,screen_roi=joint._capture_roi()
    assert joint.floor_reading.game_floor==-1
    assert joint.canvas_scale==scale
    assert screen_roi[0]==origin[0]+ox+round(830*scale)
    assert screen_roi[1]==origin[1]+oy+round(41*scale)
    assert roi.shape[1:]==(screen_roi[2],3)


def test_runtime_passes_floor_and_removes_tabs_from_geometry_and_clears_on_reset():
    from test_phosphorosis_joint import backend
    b=backend();joint=JointController(b)
    roi=real_tabs_canvas()[41:1373,830:2304].copy()
    joint.floor_reading=read_floor_tabs(roi)
    calls=[]
    def match(image,**kwargs):
        calls.append((image,kwargs))
        return Observation((),'empty',0.,'结构不足')
    joint._engines['difficulty']=SimpleNamespace(match=match)
    joint._start_worker(joint.session.generation,roi,joint._cancel)
    payload=joint._queue.get(timeout=3)
    assert payload[3] is None
    assert calls[0][1]['floor_hint']==-1 and calls[0][1]['locked_map'] is None
    x,y,w,h=joint.floor_reading.excluded_rect
    assert not calls[0][0][y:y+h,x:x+w].any() and roi[y:y+h,x:x+w].any()
    joint._queue.put(payload);joint.drain()
    assert joint.state()['floor']==-1 and joint.session.locked_map is None
    assert '已识别 -1楼' in joint.message
    joint.new_round();assert joint.floor_reading is None


def test_floor_hint_limits_floors_but_keeps_all_maps_and_never_locks():
    from src.phosphorosis_joint import JointSession
    engine=JointMatcher(ROOT,'nightmare')
    source=imread_unicode(engine.catalog.floor('03',-1).path)
    roi=cv2.warpAffine(source,np.float32([[.35,0,85],[0,.35,-60]]),(720,640))
    result=engine.match(roi,floor_hint=-1,canvas_scale=.35*1.49)
    assert 0<len(result.candidates)<=len(engine.catalog.map_ids)  # Fixed scale can rule out impossible extents.
    assert {c.template.game_floor for c in result.candidates}=={-1}
    assert result.candidates[0].template.map_id=='03'
    session=JointSession();session.accept(session.generation,result)
    assert session.locked_map is None
    with pytest.raises(ValueError):engine.match(roi,floor_hint=1)
