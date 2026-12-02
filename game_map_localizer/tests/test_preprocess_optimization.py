import cv2
import numpy as np
import pytest

from src.color_segmenter import fast_player_marker_ignore_mask
from src.ignore_regions import build_static_ignore_mask, _cached_static_ignore_mask
from src.roi_extractor import content_bbox, component_content_bbox


def reference_bounds(mask, padding):
    y, x = np.where(mask > 0)
    if not len(x):
        return (0, 0, mask.shape[1], mask.shape[0])
    left, top = max(0, int(x.min())-padding), max(0, int(y.min())-padding)
    right, bottom = min(mask.shape[1], int(x.max())+padding+1), min(mask.shape[0], int(y.max())+padding+1)
    return left, top, right-left, bottom-top


def component_reference(mask, padding, minimum, ratio, maximum):
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    ranked = sorted(((int(stats[k,4]), k) for k in range(1,n) if stats[k,4]>=minimum),reverse=True)
    selected = []
    for area, label in ranked:
        if len(selected)>=maximum:
            break
        if area>=ranked[0][0]*ratio:
            selected.append(label)
    selected_mask = np.isin(labels,selected) if selected else mask
    return reference_bounds(selected_mask,padding)


@pytest.mark.parametrize('dtype',[np.uint8,np.int16,np.float32,np.bool_])
@pytest.mark.parametrize('seed',range(6))
def test_component_stat_bounds_preserve_exact_union_and_fallback_geometry(dtype,seed):
    rng=np.random.default_rng(seed)
    mask=np.zeros((73,109),np.int16)
    for _ in range(16):
        x,y=int(rng.integers(0,95)),int(rng.integers(0,62))
        w,h=int(rng.integers(1,15)),int(rng.integers(1,11))
        mask[y:y+h,x:x+w]=rng.choice([-2,1,25,255])
    mask=mask.astype(dtype)[::2,::-1]
    before=mask.copy()
    for padding in (-2,0,16):
        assert content_bbox(mask,padding)==reference_bounds(mask,padding)
        for minimum,ratio,maximum in [(1,0.,8),(20,.08,2),(200,.8,1),(1,2.,8),(1,0.,0)]:
            assert component_content_bbox(mask,padding,min_area=minimum,keep_area_ratio=ratio,max_components=maximum)==component_reference(mask,padding,minimum,ratio,maximum)
    np.testing.assert_array_equal(mask,before)


def test_empty_masks_keep_full_canvas_even_with_padding():
    for padding in (-2,0,16):
        mask=np.zeros((13,17),np.uint8)
        assert content_bbox(mask,padding)==(0,0,17,13)
        assert component_content_bbox(mask,padding)==(0,0,17,13)


def test_static_cache_cannot_leak_mutation_and_tracks_shape_and_config_changes():
    _cached_static_ignore_mask.cache_clear()
    cfg={'static_ignore_rois':[[.5,.2,.25,.3],[10,40,20,20]],'static_ignore_dilate':3}
    expected=np.zeros((100,200),np.uint8)
    expected[20:50,100:150]=255;expected[40:60,10:30]=255
    expected=cv2.dilate(expected,cv2.getStructuringElement(cv2.MORPH_RECT,(3,3)))
    first=build_static_ignore_mask((100,200,3),cfg)
    np.testing.assert_array_equal(first,expected)
    first.fill(0)
    second=build_static_ignore_mask((100,200),cfg)
    np.testing.assert_array_equal(second,expected)
    assert _cached_static_ignore_mask.cache_info().hits==1
    cfg['static_ignore_rois'][0][0]=.1
    assert not np.array_equal(build_static_ignore_mask((100,200),cfg),second)
    cfg['static_ignore_dilate']=7
    assert not np.array_equal(build_static_ignore_mask((100,200),cfg),second)
    assert build_static_ignore_mask((80,120),cfg).shape==(80,120)


def test_static_mask_cache_has_a_fixed_memory_entry_limit():
    _cached_static_ignore_mask.cache_clear()
    for h in range(20,40):
        build_static_ignore_mask((h,50),{'static_ignore_rois':[[.1,.1,.2,.2]]})
    assert _cached_static_ignore_mask.cache_info().currsize==8


def test_local_player_components_preserve_circles_holes_and_reject_large_or_thin_regions():
    accepted=np.zeros((220,320),np.uint8)
    for center,radius in [((30,30),6),((100,70),9),((160,100),10)]:
        cv2.circle(accepted,center,radius,255,-1)
    cv2.circle(accepted,(160,100),6,0,-1)
    all_green=accepted.copy()
    cv2.circle(all_green,(160,100),2,255,-1)
    cv2.rectangle(all_green,(210,140),(290,200),255,-1)
    cv2.rectangle(all_green,(20,180),(100,182),255,-1)
    image=np.zeros((220,320,3),np.uint8);image[:,:,1]=all_green
    cfg={'colors':{'player_hsv':[[55,100,100,70,255,255]]}}
    expected=cv2.morphologyEx(accepted,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    expected=cv2.dilate(expected,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    actual=fast_player_marker_ignore_mask(image,cfg)
    np.testing.assert_array_equal(actual,expected)
