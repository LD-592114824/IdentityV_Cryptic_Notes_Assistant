from contextlib import contextmanager
from multiprocessing import shared_memory
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src import capture, gui
from src.shared_image_buffer import SharedImageBuffer


def test_capture_uses_one_context_and_returns_independent_bgr(monkeypatch):
    pixels = np.arange(4*5*4, dtype=np.uint8).reshape(4,5,4)
    expected = cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)
    events=[]
    @contextmanager
    def factory():
        events.append('open')
        yield SimpleNamespace(monitors=[dict(left=-10,top=0,width=30,height=20)],
                              grab=lambda rect:pixels)
        pixels.fill(0)
        events.append('close')
    monkeypatch.setattr(capture.mss,'mss',factory)
    result=capture.grab_screen_roi((-2,3,5,4))
    assert events==['open','close']
    np.testing.assert_array_equal(result,expected)
    assert result.flags.c_contiguous and not np.shares_memory(result,pixels)


@pytest.mark.parametrize('roi',[(-11,0,1,1),(0,-1,1,1),(19,0,2,1),(0,19,1,2),(0,0,0,1)])
def test_capture_rejects_invalid_roi_before_grab(monkeypatch,roi):
    @contextmanager
    def factory():
        yield SimpleNamespace(monitors=[dict(left=-10,top=0,width=30,height=20)],
                              grab=lambda rect:pytest.fail('invalid ROI was captured'))
    monkeypatch.setattr(capture.mss,'mss',factory)
    with pytest.raises(capture.CaptureError):capture.grab_screen_roi(roi)


def test_shared_buffer_reuses_allocation_but_refreshes_every_pixel():
    pool=SharedImageBuffer()
    try:
        for value in [3,9,0]:
            data=np.full((9,12,3),value,np.uint8)[::-1,::2]
            with pool.image(data) as (mem,spec):
                if value==3:first=mem.name
                else:assert mem.name==first
                assert spec['shape']==list(data.shape) and spec['nbytes']==data.nbytes
                peer=shared_memory.SharedMemory(name=mem.name)
                try:np.testing.assert_array_equal(np.ndarray(data.shape,data.dtype,buffer=peer.buf),data)
                finally:peer.close()
    finally:pool.close()
    with pytest.raises(FileNotFoundError):shared_memory.SharedMemory(name=first)


def test_shared_buffer_nested_lease_never_overwrites_active_input():
    pool=SharedImageBuffer()
    try:
        with pool.image(np.full((8,8),5,np.uint8)) as (outer,_):
            with pool.image(np.full((8,8),7,np.uint8)) as (inner,_):
                assert outer.name!=inner.name
                assert bytes(outer.buf)==bytes([5])*64
                other_name=inner.name
            assert bytes(outer.buf)==bytes([5])*64
        with pytest.raises(FileNotFoundError):shared_memory.SharedMemory(name=outer.name)
    finally:pool.close()
    with pytest.raises(FileNotFoundError):shared_memory.SharedMemory(name=other_name)


def test_shared_buffer_close_during_active_lease_and_exception():
    pool=SharedImageBuffer()
    with pytest.raises(RuntimeError):
        with pool.image(np.ones((5,5),np.uint8)) as (mem,_):
            name=mem.name;pool.close()
            assert mem.buf[0]==1
            raise RuntimeError('cancelled')
    with pytest.raises(FileNotFoundError):shared_memory.SharedMemory(name=name)


def test_shared_buffer_growth_and_capacity():
    pool=SharedImageBuffer(max_idle_bytes=100)
    try:
        with pool.image(np.zeros((5,5),np.uint8)) as (first,_):name=first.name
        with pool.image(np.zeros((10,10),np.uint8)) as (second,_):
            assert second.name!=name
            with pytest.raises(FileNotFoundError):shared_memory.SharedMemory(name=name)
        with pool.image(np.zeros((11,10),np.uint8)) as (large,_):large_name=large.name
        with pytest.raises(FileNotFoundError):shared_memory.SharedMemory(name=large_name)
        assert pool._idle is None
    finally:pool.close()


def render_harness():
    route=np.zeros((16,20,3),np.uint8);route[3:13,4:16]=[40,200,255]
    template=np.zeros((20,24,3),np.uint8)
    shown=[]
    h=SimpleNamespace(project_config=SimpleNamespace(app={'route_overlay_enabled':True}),
        _active_route_overlay_request_id=1,_cancelled_route_overlay_request_id=0,
        _last_alignment_map_screen_roi=(100,200,32,24),
        _resolve_route_overlay_template_path=lambda mid:Path('route.png'),
        _semantic_cv_cached_image=lambda path:route if str(path)=='route.png' else template,
        _route_overlay_affine_record=lambda mid:None,
        _template_to_route_affine=lambda **kw:np.float32([[1,0,0],[0,1,0]]),
        _semantic_cv_crop_offset=lambda *a:(0,0),
        _semantic_cv_overlay_reference_normalization=lambda **kw:(None,'none'),
        _semantic_cv_piecewise_route_cache={},_semantic_cv_route_crop_cache={},
        route_overlay=SimpleNamespace(show_image=lambda image,roi,**kw:shown.append((image,roi)),hide=lambda:None))
    return h,route,shown


def render(h,position=(0,0)):
    return gui.GameMapIdentifierGUI._show_semantic_cv_route_overlay(h,map_id='map_01_1st',
        result_data={'best_position':list(position),'best_scale':1.},processed_dir=Path('.'),
        output_path=Path('unused.png'))


def test_identical_route_reuses_pixels_but_always_submits_final(monkeypatch):
    h,route,shown=render_harness();calls=[];original=gui.warp_route_overlay_visible_region
    def counted(*a,**kw):calls.append(1);return original(*a,**kw)
    monkeypatch.setattr(gui,'warp_route_overlay_visible_region',counted)
    assert render(h) and render(h)
    assert len(calls)==1 and len(shown)==2 and shown[0][0] is shown[1][0]
    assert not shown[0][0].flags.writeable
    assert render(h,(1,0));assert len(calls)==2
    h._last_alignment_map_screen_roi=(100,200,34,24)
    assert render(h,(1,0));assert len(calls)==3
    # Replaced source and threshold each invalidate the exact reuse key.
    h._semantic_cv_route_crop_cache.clear();route[5,5]=[200,10,30]
    assert render(h,(1,0));assert len(calls)==4
    h.project_config.app['route_overlay_black_transparent_threshold']=40
    assert render(h,(1,0));assert len(calls)==5
    h._cancelled_route_overlay_request_id=1
    assert not render(h);assert len(shown)==6


def test_native_pixel_reuse_does_not_skip_submit_or_change_alpha():
    calls=[];conversions=[]
    def convert(*a,**kw):
        conversions.append(1);return gui.RouteMapOverlayWindow._native_overlay_bgra(*a,**kw)
    h=SimpleNamespace(project_config=SimpleNamespace(app={}),alpha=.5,
        _native_layered_enabled=True,_native_bgra_buffer=None,
        _native_overlay_bgra=convert,
        _submit_native_bgra=lambda pixels,roi:calls.append((pixels.copy(),h.alpha)))
    image=np.full((4,5,3),200,np.uint8);image.setflags(write=False)
    show=lambda x:gui.RouteMapOverlayWindow.show_image(h,x,(2,3,5,4),image_is_rgb=True)
    show(image);h.alpha=.8;show(image)
    assert len(conversions)==1 and [x[1] for x in calls]==[.5,.8]
    np.testing.assert_array_equal(calls[0][0],calls[1][0])
    h.project_config.app['route_overlay_black_transparent_threshold']=30
    show(image);assert len(conversions)==2
    mutable=image.copy();show(mutable);mutable[:]=0;show(mutable)
    assert len(conversions)==4 and not calls[-1][0][:,:,3].any()
