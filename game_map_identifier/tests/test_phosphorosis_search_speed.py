"""Speed comes from reuse, never from dropping maps or changing mask evidence."""
import importlib
from pathlib import Path
from dataclasses import replace
from threading import Event

import cv2
import numpy as np
import pytest

from src.phosphorosis_joint import JointMatcher,SearchCancelled
from src.phosphorosis_floor import read_floor_tabs
from src.phosphorosis_template_cache import template_cache_key,load_or_prepare,CHANNELS
from src.utils import imread_unicode

ROOT=Path(__file__).resolve().parents[1]


def test_frame_cache_invalidates_input_content_config_and_isolates_mutable_outputs():
    engine=JointMatcher(ROOT,'nightmare')
    cls=importlib.import_module(engine.shared.localizer.__package__+'.src.observation_cache').ObservationCache
    cache=cls();image=np.zeros((24,32,3),np.uint8);cfg={'preprocess':{'edge_canny1':20}}
    key=cache.fingerprint(image,cfg)
    original=np.ones((5,6),np.uint8)
    cache.put(key,(original,))
    original[:]=8
    retrieved=cache.get(key)[0]
    assert np.all(retrieved==1)
    retrieved[:]=9
    assert np.all(cache.get(key)[0]==1)
    image[0,0]=1
    assert cache.get(cache.fingerprint(image,cfg)) is None
    image[0,0]=0;cfg['preprocess']['edge_canny1']=21
    assert cache.get(cache.fingerprint(image,cfg)) is None


@pytest.mark.parametrize('difficulty',['difficulty','nightmare'])
def test_disk_template_is_lossless_invalidates_and_recovers_from_corruption(difficulty,tmp_path,monkeypatch):
    engine=JointMatcher(ROOT,difficulty).shared
    from src.phosphorosis_templates import load_catalog
    floor=load_catalog(ROOT,difficulty).floor('12',-1)
    key=template_cache_key(floor,engine.config,engine.template_implementation)
    first,status=load_or_prepare(floor,engine.config,engine.templates,tmp_path,key)
    assert status=='built'
    calls=[];original=engine.templates.preprocess_template
    def prepare(*args,**kwargs):
        calls.append(True);return original(*args,**kwargs)
    monkeypatch.setattr(engine.templates,'preprocess_template',prepare)
    second,status=load_or_prepare(floor,engine.config,engine.templates,tmp_path,key)
    assert status=='disk_hit' and not calls
    for name in CHANNELS:assert np.array_equal(getattr(first,name),getattr(second,name))
    assert first.crop_offset==second.crop_offset
    assert key!=template_cache_key(floor,engine.config,engine.template_implementation+'updated')
    assert key!=template_cache_key(floor,{**engine.config,'edge_weight':.7},engine.template_implementation)
    assert key!=template_cache_key(replace(floor,sha256='changed-source'),engine.config,engine.template_implementation)
    (tmp_path/(key+'.npz')).write_bytes(b'broken cache')
    restored,status=load_or_prepare(floor,engine.config,engine.templates,tmp_path,key)
    assert status=='built' and len(calls)==1
    assert np.array_equal(restored.edge_mask,first.edge_mask)


def test_catalog_reuses_preprocess_once_but_still_searches_every_map(monkeypatch):
    engine=JointMatcher(ROOT,'nightmare')
    image=imread_unicode(ROOT/'tests/fixtures/phosphorosis_observations/nightmare12_b1.png')
    x,y,w,h=read_floor_tabs(image).excluded_rect;image[y:y+h,x:x+w]=0
    calls=[];original=engine.shared.localizer.segment_map
    geometry_calls = []
    prepare = engine.shared.localizer._prepare_match_geometry
    def geometry(*args, **kwargs):
        value = prepare(*args, **kwargs)
        geometry_calls.append(value[3])
        return value
    monkeypatch.setattr(engine.shared.localizer, '_prepare_match_geometry', geometry)
    requests=[]
    localize=engine.shared.localizer.localize_image
    def record_key(*args,**kwargs):
        requests.append((kwargs['observation_cache'],kwargs['observation_frame_key']))
        return localize(*args,**kwargs)
    monkeypatch.setattr(engine.shared.localizer,'localize_image',record_key)
    cache_type=importlib.import_module(engine.shared.localizer.__package__+'.src.observation_cache').ObservationCache
    def unexpected_pixel_hash(*args):
        pytest.fail('ROI pixels must not be hashed again during candidate preprocessing')
    monkeypatch.setattr(cache_type,'fingerprint',staticmethod(unexpected_pixel_hash))
    def segment(*args,**kwargs):
        calls.append(True);return original(*args,**kwargs)
    monkeypatch.setattr(engine.shared.localizer,'segment_map',segment)
    result=engine.match(image,floor_hint=-1,game_view=True)
    assert not result.reason and result.candidates[0].template.map_id=='12'
    assert len(engine.last_details['shared_results'])==20 and len(calls)==1
    assert len(geometry_calls) == 1
    assert not geometry_calls[0].edge_mask.flags.writeable
    assert engine.last_details['preprocess_cache']=={'hits':19,'misses':1}
    assert all(cache is requests[0][0] and key is requests[0][1] for cache,key in requests)
    assert requests[0][1]==(result.frame_hash,image.shape,image.dtype.str)
    # A later frame and a cancelled request cannot reuse this observation.
    next_image=image.copy()
    next_image[0,0,0]^=1
    engine.match(next_image,floor_hint=-1,game_view=True)
    assert len(calls)==2
    assert len(geometry_calls) == 2 and geometry_calls[0] is not geometry_calls[1]
    assert len(requests)==40 and requests[20][0] is not requests[0][0]
    assert requests[20][1]!=requests[0][1]
    cancel=Event();cancel.set()
    with pytest.raises(SearchCancelled):engine.match(image,floor_hint=-1,game_view=True,cancel=cancel)
    assert len(calls)==2


def test_frame_key_still_separates_different_effective_preprocessing_configs(monkeypatch):
    engine=JointMatcher(ROOT,'nightmare')
    engine.catalog.floors=tuple(f for f in engine.catalog.floors if f.map_id in ('01','02','03'))
    locate=engine.shared.localizer.localize_image
    def vary_config(*args,**kwargs):
        if '/02/' in args[2]:
            cfg=dict(kwargs['config_data'])
            cfg['static_ignore_rois']=[]
            kwargs['config_data']=cfg
        return locate(*args,**kwargs)
    monkeypatch.setattr(engine.shared.localizer,'localize_image',vary_config)
    image=imread_unicode(ROOT/'tests/fixtures/phosphorosis_observations/nightmare12_b1.png')
    engine.match(image,floor_hint=-1,game_view=True)
    assert engine.last_details['preprocess_cache']=={'hits':0,'misses':3}


def test_render_layers_cache_eviction_and_source_replacement(monkeypatch, tmp_path):
    from collections import OrderedDict
    from types import SimpleNamespace
    from src import phosphorosis_joint as joint
    from src.utils import imwrite_unicode

    # Capacity for exactly one pair of layers.
    image = np.full((20, 30, 3), 80, np.uint8)
    monkeypatch.setattr(joint, '_RENDER_CACHE_LIMIT', 2 * image.nbytes)
    monkeypatch.setattr(joint, '_render_cache', OrderedDict())
    monkeypatch.setattr(joint, '_render_cache_bytes', 0)
    first, second = tmp_path/'a.png', tmp_path/'b.png'
    for path in (first, second):
        imwrite_unicode(path, image)
    template = SimpleNamespace(map_mask=np.full((10, 10), 255, np.uint8), crop_offset=(1, 3))
    original = joint._render_layers(first, template)
    assert not original[0].flags.writeable and not original[1].flags.writeable
    assert joint._render_layers(first, template)[0] is original[0]
    joint._render_layers(second, template)
    reloaded = joint._render_layers(first, template)[0]
    assert reloaded is not original[0] and np.array_equal(reloaded, original[0])
    replacement = np.random.default_rng(0).integers(0, 256, image.shape, dtype=np.uint8)
    imwrite_unicode(first, replacement)
    assert np.array_equal(joint._render_layers(first, template)[0], replacement)
    assert joint._render_cache_bytes == 2 * image.nbytes
