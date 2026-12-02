import cv2
import numpy as np
import pytest
import src.window_correlation as wc


@pytest.mark.parametrize('shape', [(11,13), (57,63), (128,111), (257,283), (511,400)])
@pytest.mark.parametrize('kind', ['zeros', 'binary', 'random', 'distance'])
@pytest.mark.parametrize('extent', [1,17,61])
def test_reused_double_precision_dft_is_byte_exact_to_native(shape, kind, extent):
    rng = np.random.default_rng(sum(shape)+extent)
    ph,pw = shape;h,w=min(extent,ph),min(extent,pw)
    patch = (rng.random(shape) > .65).astype(np.float32)
    if kind == 'zeros':patch.fill(0)
    elif kind == 'random':patch = rng.random(shape,dtype=np.float32)
    patch = patch[::-1,::-1]
    correlate = wc.prepare_window_correlation(patch,[(0,0,w-1,h-1),(10,20,10+w-1,20+h-1)])
    assert correlate is not None
    for _ in range(2):
        image = rng.random((ph+h-1,pw+w-1),dtype=np.float32)
        if kind == 'binary':image = (image>.5).astype(np.float32)
        elif kind == 'distance':image *= 30.
        image = image[::-1,::-1]
        original = image.copy();saved = patch.copy()
        expected = cv2.matchTemplate(image,patch,cv2.TM_CCORR)
        actual = correlate(image)
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()
        np.testing.assert_array_equal(image,original);np.testing.assert_array_equal(patch,saved)


def test_template_transform_is_computed_once_across_repeated_windows(monkeypatch):
    patch = np.random.default_rng(4).random((80,90),dtype=np.float32)
    image = np.random.default_rng(5).random((96,106),dtype=np.float32)
    expected = cv2.matchTemplate(image,patch,cv2.TM_CCORR)
    calls=[];original=cv2.dft
    def counted(*a,**kw):calls.append(kw.get('nonzeroRows'));return original(*a,**kw)
    monkeypatch.setattr(cv2,'dft',counted)
    correlate = wc.prepare_window_correlation(patch,[(0,0,16,16)]*3)
    for _ in range(3):np.testing.assert_array_equal(correlate(image),expected)
    assert calls == [80,96,17,96,17,96,17]


def test_version_single_window_ipp_and_capacity_keep_native(monkeypatch):
    patch=np.ones((80,90),np.float32);windows=[(0,0,16,16)]*2
    assert wc.prepare_window_correlation(patch,windows[:1]) is None
    assert wc.prepare_window_correlation(patch,[]) is None
    assert wc.prepare_window_correlation(patch.astype(np.uint8),windows) is None
    # IPP is eligible at equality, not only for larger images.
    assert wc.prepare_window_correlation(patch,[(0,0,90,80)]*2) is None
    monkeypatch.setattr(wc,'_MAX_SPECTRA_BYTES',1)
    assert wc.prepare_window_correlation(patch,windows) is None
    monkeypatch.setattr(wc,'_MAX_SPECTRA_BYTES',16*1024*1024)
    monkeypatch.setattr(cv2,'__version__','other-build')
    assert wc.prepare_window_correlation(patch,windows) is None


def test_mixed_windows_and_changed_shape_fall_back_to_native(monkeypatch):
    rng=np.random.default_rng(9);patch=rng.random((80,90),dtype=np.float32)
    small=rng.random((96,106),dtype=np.float32);large=rng.random((240,270),dtype=np.float32)
    native=cv2.matchTemplate;calls=[]
    def counted(*a,**kw):calls.append(a[0].shape);return native(*a,**kw)
    monkeypatch.setattr(cv2,'matchTemplate',counted)
    correlate=wc.prepare_window_correlation(patch,[(0,0,16,16)]*2+[(0,0,180,160)])
    assert correlate is not None
    np.testing.assert_array_equal(correlate(small),native(small,patch,cv2.TM_CCORR))
    assert calls==[]
    np.testing.assert_array_equal(correlate(large),native(large,patch,cv2.TM_CCORR))
    assert calls==[large.shape]


def test_new_invocation_observes_patch_changes():
    rng=np.random.default_rng(10);patch=rng.random((80,90),dtype=np.float32);image=rng.random((96,106),dtype=np.float32)
    windows=[(0,0,16,16)]*2
    first=wc.prepare_window_correlation(patch,windows)(image)
    patch[:]=0
    actual=wc.prepare_window_correlation(patch,windows)(image)
    np.testing.assert_array_equal(actual,cv2.matchTemplate(image,patch,cv2.TM_CCORR))
    assert not np.array_equal(first,actual)


def test_cache_budget_counts_all_selected_spectrum_shapes(monkeypatch):
    rng=np.random.default_rng(11);patch=rng.random((80,90),dtype=np.float32)
    shapes=[(96,106),(110,120)]
    windows=[(0,0,16,16)]*3+[(0,0,30,30)]*2
    first=wc._geometry(patch.shape,shapes[0]);second=wc._geometry(patch.shape,shapes[1])
    assert first[:2]!=second[:2]
    monkeypatch.setattr(wc,'_MAX_SPECTRA_BYTES',first[0]*first[1]*8)
    native=cv2.matchTemplate;calls=[]
    def counted(*a,**kw):calls.append(a[0].shape);return native(*a,**kw)
    monkeypatch.setattr(cv2,'matchTemplate',counted)
    correlate=wc.prepare_window_correlation(patch,windows)
    for shape in shapes:
        image=rng.random(shape,dtype=np.float32)
        np.testing.assert_array_equal(correlate(image),native(image,patch,cv2.TM_CCORR))
    assert calls==[shapes[1]]
