"""Saved ROI scales must be converted before reuse in another pixel space."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.gui import (
    reference_normalized_roi_to_template_affine,
    semantic_cv_scale_manager_record_for_map,
    semantic_cv_scale_manager_runtime,
)
from src.scale_store import SavedScale


def config(tmp_path, *, baseline=None, confirmed=None, normalize=True):
    (tmp_path / 'baseline.json').write_text(json.dumps({'layouts': baseline or {}}), encoding='utf8')
    (tmp_path / 'confirmed.json').write_text(json.dumps({'layouts': confirmed or {}}), encoding='utf8')
    return {
        'semantic_cv_reference_map_roi_size': [1474, 1332],
        'alignment_reference_capture_size': [2560, 1440],
        'semantic_cv_per_layout_scale_path': 'baseline.json',
        'semantic_cv_confirmed_scale_path': 'confirmed.json',
        'semantic_cv_reference_roi_normalization_enabled': normalize,
    }


@pytest.mark.parametrize('floor,scale', [('1st', .97999984026), ('2nd', 1.05999970436)])
def test_nightmare21_reference_confirmed_is_normalized_at_1080p(tmp_path, floor, scale):
    mid = f'nightmare_21_{floor}'
    app = config(tmp_path, confirmed={mid: {'1474x1332': {'scale': scale}}})
    source = semantic_cv_scale_manager_record_for_map(tmp_path, app, mid, (1106,999), (1920,1080))
    runtime = semantic_cv_scale_manager_runtime(app, (1106,999), source)
    assert source.kind == 'confirmed' and source.scale == scale
    assert runtime['fixed_scale'] == scale
    assert runtime['cv_input_space'] == 'reference_roi'
    assert runtime['reference_roi_normalization']['reference_roi_size'] == [1474,1332]
    assert runtime['reference_roi_normalization']['raw_to_reference_scale'] == [1474/1106,1332/999]


def test_exact_current_roi_record_keeps_its_native_scale(tmp_path):
    app = config(tmp_path, baseline={'map_07_2nd': {'scale':.628}}, confirmed={
        'map_07_2nd': {'1106x999': {'scale':.834}}})
    source = semantic_cv_scale_manager_record_for_map(tmp_path, app, 'map_07_2nd', (1106,999), (1920,1080))
    runtime = semantic_cv_scale_manager_runtime(app, (1106,999), source)
    assert source.kind == 'confirmed'
    assert runtime['fixed_scale'] == .834
    assert runtime['reference_roi_normalization'] is None
    assert runtime['cv_input_space'] == 'current_roi'
    assert runtime['scale_conversion_factor'] == 1.


@pytest.mark.parametrize('destination', [(1474,1332),(921,832),(2211,1998)])
def test_nonreference_measurement_is_converted_to_reference_scale(tmp_path, destination):
    app = config(tmp_path, confirmed={'map_07_2nd': {'1106x999': {'scale':.834}}})
    source = semantic_cv_scale_manager_record_for_map(tmp_path,app,'map_07_2nd',destination,None)
    runtime = semantic_cv_scale_manager_runtime(app,destination,source)
    expected = .834*np.sqrt((1106/1474)*(999/1332))
    assert runtime['fixed_scale'] == pytest.approx(expected)
    assert runtime['reference_scale'] == pytest.approx(expected)
    assert runtime['source_resolution'] == '1106x999'
    assert runtime['source_scale'] == .834
    assert (runtime['reference_roi_normalization'] is None) == (destination == (1474,1332))


@pytest.mark.parametrize('kind,resolution,scale', [('confirmed','1474x1332',.98),('baseline','2560x1440',.67)])
def test_normalization_disabled_converts_to_current_roi(tmp_path, kind, resolution, scale):
    app = config(tmp_path, normalize=False)
    source = SavedScale(kind,'nightmare_21_1st',resolution,scale)
    runtime = semantic_cv_scale_manager_runtime(app,(1106,999),source)
    assert runtime['fixed_scale'] == pytest.approx(scale*np.sqrt((1474/1106)*(1332/999)))
    assert runtime['reference_roi_normalization'] is None
    assert runtime['cv_input_space'] == 'current_roi'
    assert source.scale == scale and source.resolution == resolution


def test_baseline_precedes_cross_resolution_confirmed_value(tmp_path):
    app = config(tmp_path, baseline={'map_07_2nd':{'scale':.628}},
        confirmed={'map_07_2nd':{'921x832':{'scale':1.8,'confirmed_at':'2026-10-03'}}})
    source = semantic_cv_scale_manager_record_for_map(tmp_path,app,'map_07_2nd',(1106,999),(1920,1080))
    assert source.kind == 'baseline'
    runtime = semantic_cv_scale_manager_runtime(app,(1106,999),source)
    assert runtime['fixed_scale'] == .628
    assert runtime['reference_roi_normalization'] is not None


def test_reference_measurement_precedes_newer_other_resolution(tmp_path):
    app = config(tmp_path, confirmed={'map_07_2nd':{
        '1474x1332':{'scale':.628,'confirmed_at':'2026-09-01'},
        '921x832':{'scale':1.8,'confirmed_at':'2026-10-03'}}})
    source=semantic_cv_scale_manager_record_for_map(tmp_path,app,'map_07_2nd',(1106,999),(1920,1080))
    assert source.resolution == '1474x1332'


def test_fallback_uses_newest_convertible_measurement_not_resolution_sort(tmp_path):
    app = config(tmp_path, confirmed={'map_07_2nd':{
        '921x832':{'scale':1.0,'confirmed_at':'2026-09-01'},
        '1106x999':{'scale':.834,'confirmed_at':'2026-10-03'}}})
    source=semantic_cv_scale_manager_record_for_map(tmp_path,app,'map_07_2nd',(2211,1998),(3840,2160))
    assert source.resolution == '1106x999'


@pytest.mark.parametrize('resolution,scale', [('unknown',.98),('100x100',.98),('0x1332',.98),('1474x1332',float('nan')),('1474x1332',-1)])
def test_invalid_or_incompatible_source_is_not_reused(tmp_path, resolution, scale):
    app=config(tmp_path)
    assert semantic_cv_scale_manager_runtime(app,(1106,999),SavedScale('confirmed','map_01_1st',resolution,scale)) is None


def test_invalid_cross_resolution_record_falls_back_to_scale_search(tmp_path):
    app=config(tmp_path,confirmed={'map_01_1st':{'100x100':{'scale':2.}}})
    assert semantic_cv_scale_manager_record_for_map(tmp_path,app,'map_01_1st',(1106,999),(1920,1080)) is None


def test_runtime_conversion_does_not_rewrite_saved_measurements(tmp_path):
    app=config(tmp_path,confirmed={'map_07_2nd':{'1106x999':{'scale':.834}}})
    paths=[tmp_path/'baseline.json',tmp_path/'confirmed.json']
    before=[p.read_bytes() for p in paths]
    source=semantic_cv_scale_manager_record_for_map(tmp_path,app,'map_07_2nd',(921,832),(1600,900))
    semantic_cv_scale_manager_runtime(app,(921,832),source)
    assert [p.read_bytes() for p in paths] == before


def test_cross_resolution_alignment_maps_back_without_double_scaling_offset(tmp_path):
    app=config(tmp_path)
    runtime=semantic_cv_scale_manager_runtime(app,(1106,999),SavedScale('confirmed','nightmare_21_1st','1474x1332',.98))
    ratios=np.array(runtime['reference_roi_normalization']['raw_to_reference_scale'])
    position=np.array([130.,250.]);observation=np.array([70.,85.])
    matrix=reference_normalized_roi_to_template_affine(best_position_full=tuple(position),
        best_scale=runtime['fixed_scale'],raw_to_reference_scale=tuple(ratios),observation_offset=tuple(observation))
    raw=np.array([[0.,0.],[420.,315.],[1105.,998.]])
    expected=(raw*ratios-observation)*.98+position
    mapped=np.c_[raw,np.ones(len(raw))]@matrix.T
    np.testing.assert_allclose(mapped,expected,atol=.0002,rtol=0)
    inverse=np.linalg.inv(np.vstack([matrix,[0,0,1]]))
    np.testing.assert_allclose(np.c_[mapped,np.ones(len(mapped))]@inverse.T,np.c_[raw,np.ones(len(raw))],atol=.0002,rtol=0)
