from pathlib import Path

import cv2
import numpy as np
import pytest

from src.gui import detect_open_map_floor
from src.misfortune_floor import locate_misfortune_floor_layout, apply_misfortune_floor_ignore
from src.utils import imread_unicode

ROOT=Path(__file__).resolve().parents[1]
APP=dict(alignment_reference_capture_size=[2560,1440],
         alignment_screen_capture_roi=[830,41,1474,1332],alignment_map_roi=[0,0,1474,1332])


def moved_roi(profile, top, selected=None):
    strip=imread_unicode(ROOT/f'tests/fixtures/misfortune_floor/{profile}_vertical_tabs.png')
    strip=strip[115:470].copy() if profile=='nightmare' else strip[:240].copy()
    floors=('2nd','1st','b1') if profile=='nightmare' else ('2nd','1st')
    original='2nd' if profile=='nightmare' else '1st'
    if selected is not None and selected!=original:
        for i,key in enumerate(floors):
            piece=strip[20+115*i:105+115*i,14:86]
            gray=cv2.cvtColor(piece,cv2.COLOR_BGR2GRAY).astype(float)
            alpha=np.clip((95-gray)/65 if key==original else (gray-38)/105,0,1)
            value=115-95*alpha if key==selected else 38+105*alpha
            piece[:]=np.repeat(value.astype(np.uint8)[...,None],3,axis=2)
    image=np.full((1332,1474,3),30,np.uint8)
    image[top:top+strip.shape[0],1362:1462]=strip
    return image


def identify(image,profile,cache):
    details={}
    strip,boxes=locate_misfortune_floor_layout(image,APP,profile,position_cache=cache,debug_details=details)
    result=detect_open_map_floor(image,available_floors=tuple(boxes),tab_boxes_normalized=boxes)
    cfg={'static_ignore_rois':[[0,0.86,1,0.14]]}
    apply_misfortune_floor_ignore(cfg,APP,profile,detected_strip=strip)
    x,y,w,h=cfg['static_ignore_rois'][-1]
    for bx,by,bw,bh in boxes.values():
        assert x<=bx and bx+bw<=x+w and y<=by and by+bh<=y+h
    assert cfg['static_ignore_rois'][0]==[0,0.86,1,0.14]
    return result[0],details,cfg


@pytest.mark.parametrize('profile',['difficulty','nightmare'])
def test_repeated_large_moves_reacquire_then_use_cached_position(profile):
    cache={};expected='1st' if profile=='difficulty' else '2nd'
    base=159 if profile=='difficulty' else 274
    for top in [base,30,700,180,900,base]:
        image=moved_roi(profile,top)
        floor,d,cfg=identify(image,profile,cache)
        assert floor==expected and d['layout_search_stage']=='column'
        assert d['layout_offset_pixels']==[0,top-base]
        floor,d,_=identify(image,profile,cache)
        assert floor==expected and d['layout_search_stage']=='local'
        assert set(cache)=={'key','offset'}  # No image or selected floor retained.


@pytest.mark.parametrize('profile',['difficulty','nightmare'])
def test_cached_geometry_does_not_cache_floor_selection(profile):
    cache={}
    floors=['1st','2nd','b1','1st'] if profile=='nightmare' else ['1st','2nd','1st']
    for i,floor in enumerate(floors):
        detected,details,_=identify(moved_roi(profile,600,floor),profile,cache)
        assert detected==floor
        assert details['layout_search_stage']==('column' if i==0 else 'local')


@pytest.mark.parametrize('profile',['difficulty','nightmare'])
def test_small_move_stays_local(profile):
    cache={};identify(moved_roi(profile,400),profile,cache)
    _,d,_=identify(moved_roi(profile,409),profile,cache)
    assert d['layout_search_stage']=='local'


@pytest.mark.parametrize('profile',['difficulty','nightmare'])
def test_missing_anchor_clears_cache_and_does_not_return_old_geometry(profile):
    cache={};identify(moved_roi(profile,400),profile,cache)
    with pytest.raises(ValueError,match='unable to locate'):
        identify(np.full((1332,1474,3),30,np.uint8),profile,cache)
    assert cache=={}


def test_profile_and_resolution_changes_do_not_share_cache():
    cache={}
    identify(moved_roi('nightmare',700),'nightmare',cache)
    _,d,_=identify(moved_roi('difficulty',700),'difficulty',cache)
    assert d['layout_search_stage']=='column'
    small=cv2.resize(moved_roi('difficulty',700),(737,666))
    _,d,_=identify(small,'difficulty',cache)
    assert d['layout_search_stage']=='column'


@pytest.mark.parametrize('profile',['difficulty','nightmare'])
def test_manual_floor_without_anchor_protects_full_column(profile):
    cfg={};apply_misfortune_floor_ignore(cfg,APP,profile)
    x,y,w,h=cfg['static_ignore_rois'][0]
    assert y==0 and h==1 and x>.9 and w<.1
