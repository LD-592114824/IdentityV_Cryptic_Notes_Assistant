import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.color_segmenter import (build_edge_only_icon_ignore_mask, build_structure_edge_mask,
    fast_player_marker_ignore_mask, fast_monster_chest_ignore_mask, segment_map)
from src.icon_edge_suppression import _preserve_crossing_walls

FIX = Path(__file__).parent / 'fixtures'


def sample():
    return (cv2.imread(str(FIX/'nightmare24_b1_gold_cone.png')),
            json.loads((FIX/'nightmare24_b1_icon_config.json').read_text()))


def test_real_cone_chest_edges_removed_semantic_masks_unchanged():
    image, cfg = sample()
    old_cfg = copy.deepcopy(cfg)
    old_cfg['preprocess']['edge_icon_local_expansion_enabled'] = False
    before = segment_map(image, old_cfg, infer_known_background=False, include_stairs=False)
    after = segment_map(image, cfg, infer_known_background=False, include_stairs=False)
    for name in ['room_mask', 'corridor_mask', 'map_mask', 'ignore_mask']:
        np.testing.assert_array_equal(getattr(before, name), getattr(after, name))
    for x,y,x1,y1 in [(55,45,85,97),(130,50,175,90)]:
        assert cv2.countNonZero(before.edge_mask[y:y1,x:x1]) > 50
        assert cv2.countNonZero(after.edge_mask[y:y1,x:x1]) == 0
    # Right-side structural wall is outside both icons.
    np.testing.assert_array_equal(before.edge_mask[:,210:], after.edge_mask[:,210:])


@pytest.mark.parametrize('turns', [0,1,2,3])
def test_player_cone_follows_direction(turns):
    image, cfg = sample()
    patch = np.rot90(image[40:115,45:120], turns).copy()
    mask = build_edge_only_icon_ignore_mask(patch, cfg)
    assert cv2.countNonZero(mask) > 150
    # The locally detected fan rotates with the input, not a fixed left box.
    if turns:
        original = build_edge_only_icon_ignore_mask(image[40:115,45:120], cfg)
        overlap = np.count_nonzero((mask>0)&(np.rot90(original, turns)>0))
        assert overlap / max(1, cv2.countNonZero(mask)) > .85


@pytest.mark.parametrize('factor', [.75,1.5])
def test_footprints_follow_icon_size(factor):
    image, cfg = sample()
    resized = cv2.resize(image, None, fx=factor, fy=factor)
    mask = build_edge_only_icon_ignore_mask(resized, cfg)
    assert cv2.countNonZero(mask) > 100*factor*factor


def test_long_wall_crossing_footprint_is_protected():
    image = np.full((100,140,3),80,np.uint8)
    cv2.line(image,(5,50),(135,50),(180,180,180),2)
    footprint = np.zeros((100,140),np.uint8)
    footprint[30:70,50:85]=255
    protected = _preserve_crossing_walls(image,footprint,3)
    assert np.count_nonzero(protected[45:55,50:85]) == 0
    assert np.count_nonzero(protected[30:37,50:85]) > 0


def test_chest_near_long_wall_preserves_wall_support():
    image,cfg=sample()
    cv2.line(image,(172,25),(172,120),(190,190,190),2)
    mask=build_edge_only_icon_ignore_mask(image,cfg)
    assert cv2.countNonZero(mask[58:80,145:155]) > 0
    assert cv2.countNonZero(mask[60:80,169:175]) == 0
    old_cfg=copy.deepcopy(cfg)
    old_cfg['preprocess']['edge_icon_local_expansion_enabled']=False
    before=build_structure_edge_mask(image,np.full(image.shape[:2],255,np.uint8),None,old_cfg)
    after=build_structure_edge_mask(image,np.full(image.shape[:2],255,np.uint8),None,cfg)
    np.testing.assert_array_equal(before[40:105,170:176],after[40:105,170:176])


def test_no_color_anchor_does_not_expand_bright_walls():
    image,cfg=sample()
    image=np.full_like(image,(90,100,110))
    cv2.rectangle(image,(35,35),(160,120),(190,190,190),2)
    assert cv2.countNonZero(build_edge_only_icon_ignore_mask(image,cfg)) == 0


def test_existing_edge_icon_master_switch_disables_expansion():
    image,cfg=sample()
    cfg['preprocess']['edge_ignore_icons_enabled']=False
    assert cv2.countNonZero(build_edge_only_icon_ignore_mask(image,cfg)) == 0


def test_precomputed_mask_skips_recalculation(monkeypatch):
    import src.color_segmenter as module
    image,cfg=sample()
    cached=build_edge_only_icon_ignore_mask(image,cfg)
    def fail(*args,**kwargs): raise AssertionError('cached footprint recomputed')
    monkeypatch.setattr(module,'build_edge_only_icon_ignore_mask',fail)
    result=segment_map(image,cfg,infer_known_background=False,include_stairs=False,
                       edge_only_ignore_mask=cached)
    assert result.edge_mask.shape == image.shape[:2]


def weak_sample():
    return (cv2.imread(str(FIX/'nightmare12_b1_fog_gold.png')),
            json.loads((FIX/'nightmare12_b1_gold_config.json').read_text(encoding='utf8')))


def test_fog_gold_chest_removed_without_changing_cone_wall_or_semantics():
    image,cfg=weak_sample()
    old_cfg=copy.deepcopy(cfg)
    old_cfg['preprocess']['edge_gold_chest_weak_seed_enabled']=False
    before=segment_map(image,old_cfg,infer_known_background=False,include_stairs=False)
    after=segment_map(image,cfg,infer_known_background=False,include_stairs=False)
    # Original strict detector completely misses this dim chest.
    assert cv2.countNonZero(fast_monster_chest_ignore_mask(image,cfg)[30:70,63:103]) == 0
    assert cv2.countNonZero(before.edge_mask[30:70,63:103]) > 100
    assert cv2.countNonZero(after.edge_mask[30:70,63:103]) == 0
    np.testing.assert_array_equal(before.edge_mask[:,:60],after.edge_mask[:,:60])
    for name in ('room_mask','corridor_mask','map_mask','ignore_mask'):
        np.testing.assert_array_equal(getattr(before,name),getattr(after,name))


def test_gold_seed_cache_matches_automatic_detection(monkeypatch):
    import src.color_segmenter as module
    image,cfg=weak_sample();hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    seeds=[];chest=fast_monster_chest_ignore_mask(image,cfg,hsv=hsv,gold_seed_candidates=seeds)
    marker=fast_player_marker_ignore_mask(image,cfg,hsv=hsv)
    expected=build_edge_only_icon_ignore_mask(image,cfg)
    def fail(*a,**k):raise AssertionError('global chest scan repeated')
    monkeypatch.setattr(module,'fast_monster_chest_ignore_mask',fail)
    actual=build_edge_only_icon_ignore_mask(image,cfg,hsv=hsv,player_marker_mask=marker,
              chest_icon_mask=chest,gold_seed_candidates=seeds)
    np.testing.assert_array_equal(expected,actual)


@pytest.mark.parametrize('factor',[.75,1.5])
def test_fog_gold_at_other_client_pixel_sizes(factor):
    image,cfg=weak_sample()
    image=cv2.resize(image,None,fx=factor,fy=factor)
    mask=build_edge_only_icon_ignore_mask(image,cfg)
    assert cv2.countNonZero(mask[int(30*factor):int(70*factor),int(63*factor):int(103*factor)]) > 200*factor*factor


@pytest.mark.parametrize('structure',['rectangle','stairs','body_without_crown'])
def test_weak_gold_does_not_erase_similar_map_strokes(structure):
    image,cfg=weak_sample()
    if structure=='body_without_crown':
        image[:46,60:110]=(55,65,70)
        # Exclude unrelated player cone from this negative example.
        image[:,:60]=(55,65,70)
    else:
        image[:]=(55,65,70)
        cv2.rectangle(image,(65,43),(94,62),(145,145,145),1)
        if structure=='stairs':
            for y in range(46,62,3):cv2.line(image,(66,y),(93,y),(145,145,145),1)
        # Compact strict-gold anchor plus dim large body, like the fog case.
        image[48:54,69:73]=cv2.cvtColor(np.uint8([[[25,70,140]]]),cv2.COLOR_HSV2BGR)[0,0]
        image[54:61,67:91]=cv2.cvtColor(np.uint8([[[25,35,100]]]),cv2.COLOR_HSV2BGR)[0,0]
    assert cv2.countNonZero(build_edge_only_icon_ignore_mask(image,cfg))==0
