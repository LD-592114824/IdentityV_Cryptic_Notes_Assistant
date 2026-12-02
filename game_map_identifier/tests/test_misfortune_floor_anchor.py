from pathlib import Path

import cv2
import numpy as np
import pytest

from src.gui import detect_open_map_floor
from src.misfortune_floor import locate_misfortune_floor_layout, apply_misfortune_floor_ignore
from src.utils import imread_unicode

ROOT = Path(__file__).resolve().parents[1]
APP = dict(alignment_reference_capture_size=[2560,1440],
           alignment_screen_capture_roi=[830,41,1474,1332],
           alignment_map_roi=[0,0,1474,1332])


def canvas(shifted):
    image = np.full((1440,2560,3),30,np.uint8)
    name = 'nightmare_shifted_tabs.png' if shifted else 'nightmare_vertical_tabs.png'
    image[200:670,2192:2292] = imread_unicode(ROOT/'tests/fixtures/misfortune_floor'/name)
    return image


@pytest.mark.parametrize('shifted', [False, True])
@pytest.mark.parametrize('scale', [1.0, .75, .5])
def test_real_samples_choose_correct_layout_and_floor(shifted, scale):
    image = canvas(shifted)[41:1373,830:2304]
    image = cv2.resize(image, (round(1474*scale),round(1332*scale)))
    details={}
    strip, boxes=locate_misfortune_floor_layout(image,APP,'nightmare',debug_details=details)
    result=detect_open_map_floor(image,available_floors=('b1','1st','2nd'),
        search_roi_normalized=strip,tab_boxes_normalized=boxes)
    assert result[0]=='2nd' and result[1]>50
    assert abs(details['layout_offset_pixels'][1]-(-115*scale if shifted else 0))<=1


@pytest.mark.parametrize('shifted', [False, True])
@pytest.mark.parametrize('selected', ['2nd','1st','b1'])
@pytest.mark.parametrize('gain', [.65, 1.0, 1.2])
def test_synthetic_selection_does_not_move_floor_labels(shifted,selected,gain):
    # Controlled highlight changes: preserve the source glyphs' silhouettes.
    image=canvas(shifted)
    offset=-115 if shifted else 0
    for key,top in [('2nd',335),('1st',450),('b1',565)]:
        y=top+offset
        tile=image[y:y+85,2206:2278]
        gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY).astype(float)
        alpha=np.clip((95-gray)/65 if key=='2nd' else (gray-38)/105,0,1)
        value=115-95*alpha if key==selected else 38+105*alpha
        tile[:]=np.repeat(value.astype(np.uint8)[...,None],3,axis=2)
    roi=np.clip(image[41:1373,830:2304].astype(float)*gain,0,255).astype(np.uint8)
    strip, boxes=locate_misfortune_floor_layout(roi,APP,'nightmare')
    assert detect_open_map_floor(roi,available_floors=('b1','1st','2nd'),
        tab_boxes_normalized=boxes)[0]==selected


def test_missing_or_duplicate_anchor_does_not_fall_back_to_wrong_floor():
    with pytest.raises(ValueError,match='unable to locate'):
        locate_misfortune_floor_layout(np.full((1332,1474,3),80,np.uint8),APP,'nightmare')
    image=canvas(False)
    image[470:510,2220:2265]=image[585:625,2220:2265].copy()
    with pytest.raises(ValueError,match='unable to locate'):
        locate_misfortune_floor_layout(image[41:1373,830:2304],APP,'nightmare')


@pytest.mark.parametrize('shifted',[False,True])
def test_ignore_region_covers_both_layouts(shifted):
    roi=canvas(shifted)[41:1373,830:2304]
    _,boxes=locate_misfortune_floor_layout(roi,APP,'nightmare')
    cfg={};apply_misfortune_floor_ignore(cfg,APP,'nightmare')
    x,y,w,h=cfg['static_ignore_rois'][0]
    for bx,by,bw,bh in boxes.values():
        assert x<bx<bx+bw<x+w and y<by<by+bh<y+h


def test_difficulty_also_requires_a_reliable_anchor():
    with pytest.raises(ValueError,match='unable to locate'):
        locate_misfortune_floor_layout(np.zeros((1332,1474,3),np.uint8),APP,'difficulty')
