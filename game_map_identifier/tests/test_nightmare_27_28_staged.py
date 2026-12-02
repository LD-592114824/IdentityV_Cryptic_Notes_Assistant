"""Newly trained entries must retain clean canvases without retired coordinates."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.config import load_project_config
from src.gui import GameMapIdentifierGUI, resolve_entry_template_path, resolve_floor_template_path
from src.nightmare_layout_catalog import nightmare_runtime_label
from src.recognition_profiles import NIGHTMARE_PROFILE
from src.ui_adapter.scale_selection import ScaleSelection
from src.utils import imread_unicode

ROOT = Path(__file__).resolve().parents[1]


def runtime():
    gui = object.__new__(GameMapIdentifierGUI)
    gui.project_config = load_project_config(root_dir=ROOT)
    gui.recognition_profile = NIGHTMARE_PROFILE
    return gui


@pytest.mark.parametrize('number', (27, 28))
@pytest.mark.parametrize('floor', ('b1', '1st', '2nd'))
def test_staged_floor_keeps_full_canvas_and_uses_no_old_route_transform(number, floor):
    gui = runtime()
    map_id = f'nightmare_{number}_{floor}'
    raw = resolve_floor_template_path(gui.project_config.app, map_id, floor)
    image = imread_unicode(raw)
    assert image is not None
    record = gui._nightmare_route_affine_record(map_id, version_override='lianghapi')
    assert record['visual_review_approved']
    assert record['template_sha256'] == hashlib.sha256(raw.read_bytes()).hexdigest()
    processed = ROOT.parent / 'game_map_localizer/templates_processed' / map_id
    meta = json.loads((processed / 'meta.json').read_text(encoding='utf-8'))
    assert meta['crop_offset'] == [0, 0]
    assert meta['shape'] == list(image.shape[:2])
    np.testing.assert_array_equal(imread_unicode(processed / 'image.png'), image)
    distance = np.load(processed / 'distance_transform.npy', allow_pickle=False)
    assert distance.shape == image.shape[:2] and np.isfinite(distance).all()
    for name in ('corridor_mask', 'room_mask', 'edge_mask'):
        mask = imread_unicode(processed / f'{name}.png')
        assert mask.shape[:2] == image.shape[:2] and np.count_nonzero(mask)


def test_trained_entries_have_no_retired_sample_alias_or_variant_mapping():
    gui = runtime()
    labels = json.loads((ROOT / 'models/nightmare_map_cnn_info.json').read_text(encoding='utf-8'))['labels']
    assert len(labels) == 26
    assert {nightmare_runtime_label(v) for v in labels} >= {'nightmare_27', 'nightmare_28'}
    assert nightmare_runtime_label('nightmare_custom_06') == 'nightmare_custom_06'
    variants = gui._load_side_door_layout_variants()
    for number in (27, 28):
        key = f'nightmare_{number}'
        assert key not in variants
        assert not any(key in values for values in variants.values())
        assert resolve_entry_template_path(gui.project_config.app, key).is_file()
    groups = json.loads((ROOT / 'config/nightmare_sample_label_groups.json').read_text(encoding='utf-8'))['groups']
    assert {g['name'] for g in groups} >= {'27', '28'}


def test_staged_resources_are_discoverable_in_development_scale_and_constraint_tools():
    from tools.nightmare_floor_binding_editor import NightmareFloorBindingEditor
    from src.scale_store import scale_profile_app_config
    gui = runtime()
    gui._scale_storage_app_config = lambda profile: scale_profile_app_config(gui.project_config.app, profile)
    selection = ScaleSelection(gui)
    layouts = {v['value'] for v in selection.layout_options('nightmare')}
    assert len(layouts) == 84
    for number in (27, 28):
        base = f'nightmare_{number}'
        for floor in ('b1', '1st', '2nd'):
            preview = selection.preview('nightmare', f'{base}_{floor}')
            assert preview['floor'] == floor and preview['floor_count'] == 3
        harness = SimpleNamespace(template_root=Path(gui.project_config.app['nightmare_clean_template_dir']))
        assert base in NightmareFloorBindingEditor._discover_maps(harness)


def test_retired_constraints_scales_and_routes_cannot_be_reused():
    for name in ('nightmare_floor_transition_links.json', 'nightmare_second_floor_side_door_entry_points.json',
                 'nightmare_first_floor_front_door_entry_points.json', 'nightmare_basement_tp_points.json',
                 'nightmare_estimated_semantic_cv_scale_ranges.json'):
        data = json.loads((ROOT / 'config' / name).read_text(encoding='utf-8-sig'))
        def keys(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    yield key
                    yield from keys(child)
            elif isinstance(value, list):
                for child in value: yield from keys(child)
        assert not any(key == f'nightmare_{n}' or key.startswith(f'nightmare_{n}_') for key in keys(data) for n in (27, 28))
    # Authorized candidates may now exist, but must belong to the new canvases.
    baseline = json.loads((ROOT / 'config/nightmare_per_layout_semantic_cv_scales.json').read_text(encoding='utf-8'))['layouts']
    confirmed = json.loads((ROOT / 'config/nightmare_confirmed_semantic_cv_scales.json').read_text(encoding='utf-8'))['layouts']
    gui = runtime()
    for number in (27, 28):
        for floor in ('b1', '1st', '2nd'):
            map_id = f'nightmare_{number}_{floor}'
            template = resolve_floor_template_path(gui.project_config.app, map_id, floor)
            for record in (baseline[map_id], confirmed[map_id]['1474x1332']):
                assert record['template_sha256'] == hashlib.sha256(template.read_bytes()).hexdigest()
                assert record['source'].startswith('dimension_library_')
                assert record['independent_calibration'] is False
                assert record['knowledge_anchor_eligible'] is False
    for directory in ('nightmare_route_maps_lianghapi_rebuilt', 'nightmare_route_maps_zhanshi_rebuilt', 'nightmare_route_maps_zhanshi_full_coffin_rebuilt'):
        assert (ROOT / 'assets' / directory / '27.png').is_file()
        assert (ROOT / 'assets' / directory / '28.png').is_file()


def test_imported_pngs_match_the_declared_authoritative_sources():
    manifest = json.loads((ROOT / 'config/nightmare_staged_layouts.json').read_text(encoding='utf-8'))
    assert manifest['recognition_entry_enabled'] is True
    assert manifest['model_classes'] == 26
    assert len(manifest['floors']) == 6
    for item in manifest['floors']:
        assert 'default-with-background' in Path(item['source']).parts
        for key in ('source', 'target'):
            assert hashlib.sha256(Path(item[key]).read_bytes()).hexdigest() == item['source_sha256']
