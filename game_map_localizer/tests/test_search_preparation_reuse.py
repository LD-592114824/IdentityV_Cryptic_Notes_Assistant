import weakref
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pytest
import src.masked_matcher as mm
from src.template_preprocessor import ProcessedTemplate
from src.color_segmenter import SegmentationResult


@pytest.fixture(autouse=True)
def isolated_cache():
    mm._CLIPPED_DISTANCE_CACHE.clear()
    yield
    mm._CLIPPED_DISTANCE_CACHE.clear()


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
def test_immutable_distance_cache_is_exact_and_read_only(dtype):
    source = np.array([[-3, 0, 4, 29, 30, 95]], dtype=dtype)
    source.setflags(write=False)
    first = mm._clipped_template_distance(source)
    assert first is mm._clipped_template_distance(source)
    np.testing.assert_array_equal(first, np.clip(source, 0., 30.).astype(np.float32))
    assert not first.flags.writeable
    with pytest.raises(ValueError): first[0, 0] = 10


def test_writable_input_and_readonly_view_never_reuse_stale_pixels():
    source = np.arange(20, dtype=np.float32).reshape(4, 5).copy()
    first = mm._clipped_template_distance(source)
    source[0, 0] = 9
    assert mm._clipped_template_distance(source)[0, 0] == 9
    assert first[0, 0] == 0
    view = source[:];view.setflags(write=False)
    mm._clipped_template_distance(view);source[0, 0] = 18
    assert mm._clipped_template_distance(view)[0, 0] == 18
    assert not mm._CLIPPED_DISTANCE_CACHE
    source.setflags(write=False);mm._clipped_template_distance(source)
    source.setflags(write=True);source[0, 0] = 21
    assert mm._clipped_template_distance(source)[0, 0] == 21
    assert not mm._CLIPPED_DISTANCE_CACHE


def test_cache_validates_source_identity_and_shape():
    source = np.zeros((6, 8), np.float32);source.setflags(write=False)
    first = mm._clipped_template_distance(source)
    key = next(iter(mm._CLIPPED_DISTANCE_CACHE))
    unrelated = np.ones((6, 8), np.float32)
    mm._CLIPPED_DISTANCE_CACHE[key] = (weakref.ref(unrelated), np.full((6, 8), 10., np.float32))
    assert np.all(mm._clipped_template_distance(source) == 0)
    source.shape = (4, 12)
    result = mm._clipped_template_distance(source)
    assert result.shape == (4, 12) and result is not first


def test_cache_has_byte_and_entry_limits_and_skips_oversized_arrays(monkeypatch):
    monkeypatch.setattr(mm, '_CLIPPED_DISTANCE_CACHE_MAX_BYTES', 200)
    monkeypatch.setattr(mm, '_CLIPPED_DISTANCE_CACHE_MAX_ENTRIES', 2)
    sources = [np.full((4, 5), i, np.float32) for i in range(3)]
    for source in sources:source.setflags(write=False)
    for source in sources:mm._clipped_template_distance(source)
    assert len(mm._CLIPPED_DISTANCE_CACHE) == 2
    assert sum(v[1].nbytes for v in mm._CLIPPED_DISTANCE_CACHE.values()) <= 200
    assert all(v[0]() is not sources[0] for v in mm._CLIPPED_DISTANCE_CACHE.values())
    big = np.zeros((20, 20), np.float32);big.setflags(write=False)
    mm._clipped_template_distance(big)
    assert all(v[0]() is not big for v in mm._CLIPPED_DISTANCE_CACHE.values())
    monkeypatch.setattr(mm, '_CLIPPED_DISTANCE_CACHE_MAX_BYTES', 85)
    source = np.full((4, 5), 20, np.float32);source.setflags(write=False)
    mm._clipped_template_distance(source)
    assert len(mm._CLIPPED_DISTANCE_CACHE) == 1


def test_cache_concurrent_reads_keep_exact_values():
    source = np.random.default_rng(2).normal(20, 30, (100, 150)).astype(np.float32)
    source.setflags(write=False)
    with ThreadPoolExecutor(max_workers=3) as executor:
        outputs = list(executor.map(mm._clipped_template_distance, [source]*8))
    expected = np.clip(source, 0., 30.).astype(np.float32)
    for output in outputs:np.testing.assert_array_equal(output, expected)
    assert len(mm._CLIPPED_DISTANCE_CACHE) == 1


@pytest.mark.parametrize('binary', [False, True])
@pytest.mark.parametrize('kind', ['none', 'small', 'same', 'different'])
@pytest.mark.parametrize('preconverted', [False, True])
@pytest.mark.parametrize('sparse', [False, True])
def test_window_preparation_reuse_matches_original_per_window_formula(binary, kind, preconverted, sparse):
    rng = np.random.default_rng(15)
    template = (rng.random((70, 92)) > .5).astype(np.uint8) * 255
    template = template[:, ::-1]
    patch = (rng.random((13, 17)) > .6).astype(np.uint8) * 255
    mask = None
    if kind == 'same':mask = patch
    elif kind == 'small':mask = np.zeros_like(patch);mask[0,:12] = 255
    elif kind == 'different':mask = (rng.random(patch.shape) > .7).astype(np.uint8) * 255
    windows = [(2, 3, 16, 17), (35, 20, 49, 40)]
    expected = []
    for x0,y0,x1,y1 in windows:
        t = template[y0:y1+patch.shape[0],x0:x1+patch.shape[1]].astype(np.float32)/255.
        p = patch.astype(np.float32)/255.
        if mask is not None and cv2.countNonZero(mask) >= 20:
            if binary:
                overlap = cv2.matchTemplate(t,p,cv2.TM_CCORR)
                value = np.clip(np.sqrt(np.maximum(0.,overlap)/float(cv2.countNonZero(patch))),0.,1.).astype(np.float32,copy=False)
            else:value = cv2.matchTemplate(t,p,cv2.TM_CCORR_NORMED,mask=mask)
        else:value = cv2.matchTemplate(t,p,cv2.TM_CCORR_NORMED)
        expected.append(value)
    saved = patch.copy()
    actual = mm._safe_match_in_windows(template,patch,windows,mask,template_float=template.astype(np.float32)/255. if preconverted else None,sparse=sparse,binary_semantic=binary)
    for i,(x0,y0,x1,y1) in enumerate(windows):
        data = actual.blocks[i].data if sparse else actual[y0:y1+1,x0:x1+1]
        np.testing.assert_array_equal(data,expected[i])
    np.testing.assert_array_equal(patch,saved)


def test_top_locations_preserves_ties_invalid_values_and_input():
    response = np.full((31, 41), -1., np.float32)
    response[1,1] = .8;response[1,31] = .8;response[25,20] = .6
    response[0,:3] = [np.nan,np.inf,-np.inf]
    saved = response.copy()
    assert mm._top_locations(response,3,8) == [(float(np.float32(.8)),(1,1)),(float(np.float32(.8)),(31,1)),(float(np.float32(.6)),(20,25))]
    np.testing.assert_array_equal(response,saved)


@pytest.mark.parametrize('enabled', [False, True])
def test_semantic_eligibility_is_computed_once_per_match_not_per_scale(monkeypatch, enabled):
    room = np.zeros((54, 64),np.uint8);room[10:30,15:35]=255
    edge = cv2.Canny(room,40,120);zero=np.zeros_like(room)
    template = ProcessedTemplate('nightmare_23_1st',np.zeros((54,64,3),np.uint8),zero,room,room,edge,zero,cv2.distanceTransform(cv2.bitwise_not(edge),cv2.DIST_L2,3),(0,0),'synthetic')
    r = room[5:40,8:45].copy();z=np.zeros_like(r);e=cv2.Canny(r,40,120)
    obs = SegmentationResult(z,r,r,e,z,np.full_like(r,255))
    original = mm._has_matchable_component;calls=[]
    def counted(mask,minimum):calls.append((id(mask),minimum));return original(mask,minimum)
    monkeypatch.setattr(mm,'_has_matchable_component',counted)
    mm.match_single_frame(template=template,observation=obs,cfg={'scale_values':[.8,1.,1.1],'stage1_semantic_channels_enabled':enabled,'top_k':2,'parallel_match_channels_enabled':False,'semantic_match_min_component_area':20},player_roi=None)
    assert len(calls) == (2 if enabled else 0)
    calls.clear()
    obs.room_mask[:]=0
    mm.match_single_frame(template=template,observation=obs,cfg={'fixed_scale':1.,'stage1_semantic_channels_enabled':enabled,'top_k':2,'parallel_match_channels_enabled':False,'semantic_match_min_component_area':30},player_roi=None)
    assert len(calls) == (2 if enabled else 0)
    assert all(minimum==30 for _,minimum in calls)
