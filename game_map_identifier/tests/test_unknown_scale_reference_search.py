"""Exercise the GUI's real scale-routing block without opening a capture window."""
import ast
import inspect
import json
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

import src.gui as gui


def production_block(start, end):
    method = ast.parse(textwrap.dedent(inspect.getsource(
        gui.GameMapIdentifierGUI._capture_and_run_semantic_cv_location
    ))).body[0]
    nodes = method.body
    first = next(i for i, node in enumerate(nodes) if start(ast.unparse(node)))
    last = next(i for i in range(first, len(nodes)) if end(ast.unparse(nodes[i])))
    return compile(ast.fix_missing_locations(ast.Module(body=nodes[first:last + 1], type_ignores=[])),
                   '<GUI scale routing>', 'exec')


def run_selection(tmp_path, *, raw=(1106, 999), client=(1920, 1080),
                  baseline=None, confirmed=None, cache=None, force=False, require=True,
                  estimated=None, map_id='nightmare_99_b1'):
    mid = map_id
    for name, layouts in [('baseline', baseline or {}), ('confirmed', confirmed or {})]:
        (tmp_path / f'{name}.json').write_text(json.dumps({'layouts': layouts}), encoding='utf8')
    if estimated is not None:
        (tmp_path / 'estimated.json').write_text(json.dumps(estimated), encoding='utf8')
    app = {
        'semantic_cv_reference_map_roi_size': [1474, 1332],
        'alignment_reference_capture_size': [2560, 1440],
        'semantic_cv_per_layout_scale_path': 'baseline.json',
        'semantic_cv_confirmed_scale_path': 'confirmed.json',
        'semantic_cv_estimated_scale_ranges_path': 'estimated.json',
        'semantic_cv_unconfigured_scale_ranges': {'b1': {'min': 1., 'max': 3., 'step': .01}},
    }
    harness = SimpleNamespace(
        project_config=SimpleNamespace(root_dir=tmp_path, app=app),
        _confirmed_semantic_cv_scale_path=lambda: tmp_path / 'confirmed.json',
        _semantic_cv_scale_cache=dict(cache or {}), _semantic_cv_device_multiplier_cache={},
    )
    ns = dict(vars(gui), self=harness, scale_app_config=app, map_id=mid, floor_suffix=mid.rsplit('_', 1)[-1],
              raw_roi_size=raw, capture_target_size=client, force_scale_research=force,
              require_scale_confirmation=require, alignment_roi=np.zeros((raw[1], raw[0], 3), np.uint8),
              cfg={'map_roi': [0, 0, *raw]})
    code = production_block(lambda s: s.startswith('scale_manager_record = '),
                            lambda s: s == "cfg['scale_runtime'] = scale_runtime")
    exec(code, ns)
    return ns


@pytest.mark.parametrize('raw,client', [((737, 666), (1280, 720)),
    ((921, 832), (1600, 900)), ((1106, 999), (1920, 1080)),
    ((1474, 1332), (2560, 1440)), ((2211, 1998), (3840, 2160))])
def test_unknown_scale_search_uses_standard_input_range_and_storage(tmp_path, raw, client):
    ns = run_selection(tmp_path, raw=raw, client=client)
    assert ns['localization_roi'].shape[:2] == (1332, 1474)
    assert ns['cfg']['scale_runtime']['mode'] == 'unconfigured_search'
    assert 'fixed_scale' not in ns['cfg']
    assert (ns['cfg']['scale_min'], ns['cfg']['scale_max'], ns['cfg']['scale_step']) == (1., 3., .01)
    assert ns['cfg']['adaptive_scale_refine_enabled'] is False
    assert ns['scale_runtime']['resolution_multiplier'] == 1.
    assert ns['scale_cache_key'] == ('nightmare_99_b1', 1474, 1332)
    assert ns['scale_storage_roi_size'] == (1474, 1332)
    assert ns['confirmation_required_for_run'] is True
    assert ns['scale_runtime']['roi_size'] == list(raw)
    assert (ns['reference_roi_normalization'] is None) == (raw == (1474, 1332))


def test_current_resolution_scale_still_uses_raw_roi(tmp_path):
    ns = run_selection(tmp_path, confirmed={'nightmare_99_b1': {'1106x999': {'scale': 2.}}})
    assert ns['localization_roi'].shape[:2] == (999, 1106)
    assert ns['cfg']['fixed_scale'] == 2.
    assert ns['scale_cache_key'] == ('nightmare_99_b1', 1106, 999)
    assert ns['confirmation_required_for_run'] is False


def test_reference_scale_still_normalizes_and_skips_search(tmp_path):
    ns = run_selection(tmp_path, baseline={'nightmare_99_b1': {'scale': 1.5}})
    assert ns['localization_roi'].shape[:2] == (1332, 1474)
    assert ns['cfg']['fixed_scale'] == 1.5
    assert ns['scale_runtime']['unknown_reference_search'] is False
    assert ns['confirmation_required_for_run'] is False


def test_nightmare08_reference_confirmed_scale_normalizes_without_confirmation(tmp_path):
    mid = 'nightmare_08_2nd'
    ns = run_selection(tmp_path, map_id=mid,
        confirmed={mid: {'1474x1332': {'scale': 1.6000016927719116}}})
    assert ns['localization_roi'].shape[:2] == (1332, 1474)
    assert ns['cfg']['fixed_scale'] == 1.6000016927719116
    assert ns['scale_runtime']['mode'] == 'scale_manager_fixed'
    assert ns['reference_roi_normalization']['raw_roi_size'] == [1106, 999]
    assert ns['scale_runtime']['scale_manager_runtime']['source_resolution'] == '1474x1332'
    assert ns['confirmation_required_for_run'] is False


def test_reference_session_cache_is_reused_after_search(tmp_path):
    ns = run_selection(tmp_path, cache={('nightmare_99_b1', 1474, 1332): 1.49})
    assert ns['cfg']['fixed_scale'] == 1.49
    assert ns['localization_roi'].shape[:2] == (1332, 1474)
    assert ns['scale_runtime']['mode'] == 'reference_roi_normalized_fixed'
    assert ns['confirmation_required_for_run'] is False


def test_native_session_cache_has_priority(tmp_path):
    ns = run_selection(tmp_path, cache={('nightmare_99_b1', 1106, 999): 2.,
                                       ('nightmare_99_b1', 1474, 1332): 1.49})
    assert ns['cfg']['fixed_scale'] == 2.
    assert ns['localization_roi'].shape[:2] == (999, 1106)


def test_explicit_manual_research_keeps_native_search(tmp_path):
    ns = run_selection(tmp_path, force=True, baseline={'nightmare_99_b1': {'scale': 1.5}})
    assert ns['scale_runtime']['mode'] == 'manual_overlay_research'
    assert ns['localization_roi'].shape[:2] == (999, 1106)
    assert ns['cfg']['scale_min'] > 1.3
    assert ns['scale_storage_roi_size'] == (1106, 999)
    assert ns['confirmation_required_for_run'] is True


def test_confirmation_saves_standard_scale_and_actual_source_resolution(tmp_path):
    ns = run_selection(tmp_path)
    ns.update(affine_mode=False, best_scale_value=1.49, best_score_for_scale=.8)
    code = production_block(
        lambda s: s.startswith('if not affine_mode and confirmation_required_for_run'),
        lambda s: s.startswith('if not affine_mode and confirmation_required_for_run'))
    exec(code, ns)
    pending = ns['self']._semantic_cv_scale_confirmation_pending
    harness = ns['self']
    harness._semantic_cv_scale_retry_floors = {'b1'}
    harness.cheatsheet = SimpleNamespace(restore_content=lambda _: None)
    harness.status_var = SimpleNamespace(set=lambda _: None)
    gui.GameMapIdentifierGUI._accept_semantic_cv_scale_confirmation(harness, pending)
    layouts = json.loads((tmp_path / 'confirmed.json').read_text(encoding='utf8'))['layouts']
    assert '1106x999' not in layouts['nightmare_99_b1']
    record = layouts['nightmare_99_b1']['1474x1332']
    assert record['scale'] == 1.49
    assert record['provenance']['source_client_size'] == [1920, 1080]
    assert record['provenance']['source_roi_size'] == [1106, 999]
    assert record['provenance']['cv_input_space'] == 'reference_roi'
    assert harness._semantic_cv_scale_cache == {('nightmare_99_b1', 1474, 1332): 1.49}
    # A later client selects this durable standard-space value and normalizes.
    source = gui.semantic_cv_scale_manager_record_for_map(tmp_path, ns['scale_app_config'],
        'nightmare_99_b1', (921, 832), (1600, 900))
    runtime = gui.semantic_cv_scale_manager_runtime(ns['scale_app_config'], (921, 832), source)
    assert runtime['fixed_scale'] == 1.49
    assert runtime['cv_input_space'] == 'reference_roi'


def test_geometry_estimated_range_is_also_in_standard_space(tmp_path):
    ns = run_selection(tmp_path, estimated={'layouts': {'nightmare_99_b1': {
        'min': 1.2, 'max': 1.8, 'step': .02}}})
    assert (ns['cfg']['scale_min'], ns['cfg']['scale_max'], ns['cfg']['scale_step']) == (1.2, 1.8, .02)
    assert ns['scale_runtime']['search_range_source'] == 'layout_geometry_estimate'
    assert ns['scale_runtime']['resolution_multiplier'] == 1.


def test_auto_accepted_search_caches_only_in_standard_space(tmp_path):
    ns = run_selection(tmp_path, require=False)
    ns.update(affine_mode=False, best_scale_value=1.49, best_score_for_scale=.8)
    code = production_block(
        lambda s: s.startswith('if not affine_mode and scale_runtime.get'),
        lambda s: s.startswith('if not affine_mode and scale_runtime.get'))
    exec(code, ns)
    assert ns['self']._semantic_cv_scale_cache == {('nightmare_99_b1', 1474, 1332): 1.49}
    assert ns['scale_runtime']['cache_accepted'] is True


def test_unknown_normalization_is_explicit_and_restores_raw_coordinates():
    app = {'semantic_cv_reference_map_roi_size': [1474, 1332]}
    assert gui.semantic_cv_reference_roi_normalization(app, (1106, 999), None) is None
    norm = gui.semantic_cv_reference_roi_normalization(app, (1106, 999), None, allow_unknown_scale=True)
    matrix = gui.reference_normalized_roi_to_template_affine(
        best_position_full=(12., 232.), best_scale=1.49,
        raw_to_reference_scale=tuple(norm['raw_to_reference_scale']), observation_offset=(500., 200.))
    raw_points = np.array([[0., 0.], [500., 400.], [1105., 998.]])
    reference_points = raw_points * norm['raw_to_reference_scale']
    expected = (reference_points - [500., 200.]) * 1.49 + [12., 232.]
    mapped = np.c_[raw_points, np.ones(3)] @ matrix.T
    np.testing.assert_allclose(mapped, expected, atol=.0002, rtol=0)
    inverse = np.linalg.inv(np.vstack([matrix, [0, 0, 1]]))
    np.testing.assert_allclose(np.c_[mapped, np.ones(3)] @ inverse.T,
                               np.c_[raw_points, np.ones(3)], atol=.0002, rtol=0)
