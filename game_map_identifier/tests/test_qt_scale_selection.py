"""Internal Scale storage remains available; its public settings page is retired."""
from __future__ import annotations

import json
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest


@pytest.fixture
def qapp():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def adapter(tmp_path):
    from src.config import load_project_config
    from src.scale_store import scale_profile_app_config
    from src.ui_adapter.settings_adapter import SettingsAdapter
    cfg = load_project_config()
    app = dict(cfg.app)
    for key in ('semantic_cv_per_layout_scale_path', 'semantic_cv_confirmed_scale_path',
                'nightmare_semantic_cv_per_layout_scale_path', 'nightmare_semantic_cv_confirmed_scale_path'):
        app[key] = str(tmp_path/(key+'.json'))
    app.pop('semantic_cv_per_layout_scales', None)
    app.pop('semantic_cv_fixed_scale', None)
    path = tmp_path/'config.json'
    path.write_text(json.dumps(app), encoding='utf-8')
    cfg = replace(cfg, app=app, app_config_path=path)
    backend = SimpleNamespace(project_config=cfg, _hotkeys=dict(app['hotkeys']),
        recognition_profile=SimpleNamespace(key='nightmare'),
        _semantic_cv_scale_cache={}, _semantic_cv_device_multiplier_cache={},
        status_var=SimpleNamespace(set=lambda _: None))
    backend._scale_storage_app_config = lambda profile: scale_profile_app_config(app, profile)
    return SettingsAdapter(backend)




def test_selection_catalog_and_resolution_conversion(adapter):
    nightmare = adapter.scale_selection_catalog('nightmare')
    difficulty = adapter.scale_selection_catalog('difficulty')
    assert all(x['value'].startswith('nightmare_') for x in nightmare['layouts'])
    assert all(x['value'].startswith('map_') and x['floor']!='b1' for x in difficulty['layouts'])
    assert [(x['value'], x['roi_size']) for x in nightmare['clients']] == [
        ('1536x864', [884,799]), ('1920x1080', [1106,999]),
        ('2048x1152', [1179,1065]), ('2560x1440', [1474,1332])]
    with pytest.raises(ValueError): adapter.save_client_scale('difficulty','nightmare_07_b1','1920x1080',1.1)
    with pytest.raises(ValueError): adapter.save_client_scale('nightmare','nightmare_07_b1','900x900',1.1)


@pytest.mark.parametrize('value', ['nan', 'inf', '0', '-1'])
def test_invalid_scale_never_saved(adapter, value):
    with pytest.raises(ValueError): adapter.save_client_scale('nightmare','nightmare_07_b1','1920x1080',value)
    assert adapter.snapshot('nightmare')['records']==[]


def test_retired_scale_links_do_not_build_editor_or_request_scale(qapp, adapter, monkeypatch):
    from PySide6.QtWidgets import QMainWindow
    from src.presentation.qt.settings_window import SettingsWindow
    from src.presentation.qt.main_window import MainWindow
    sent = []
    commands = SimpleNamespace(settings_request=lambda *args: sent.append(args), settings_focus=lambda _: None)
    parent = QMainWindow()
    window = SettingsWindow(parent, commands)
    def retired_editor(*args):
        pytest.fail('Retired Scale editor must not be constructed')
    monkeypatch.setattr(window, '_build_scale', retired_editor)
    try:
        window.data = adapter.snapshot('nightmare')
        assert 'scale' not in window.nav_buttons
        window.select_page('cache', request=False)
        window.select_page('scale')
        assert window.page == 'hotkeys'
        assert sent == []
        # The embedded main-window route is covered by test_dual_mode_workspace.
    finally:
        window.close()
        parent.close()
        qapp.processEvents()


def test_internal_client_scale_round_trip_preserves_identity(adapter):
    identity = adapter.save_client_scale('nightmare', 'nightmare_07_2nd', '2048x1152', 1.31)
    assert identity == ('confirmed', 'nightmare_07_2nd', '1179x1065')
    adapter.save_client_scale('nightmare', 'nightmare_07_2nd', '2048x1152', 1.42, identity)
    assert adapter.snapshot('nightmare')['records'][0]['scale'] == 1.42
    assert adapter.snapshot('difficulty')['records'] == []


def test_internal_reference_scale_and_historical_records_remain_supported(adapter):
    identity = adapter.save_client_scale('nightmare', 'nightmare_14_b1', '2560x1440', 1.2)
    assert identity == ('baseline', 'nightmare_14_b1', '2560x1440')
    adapter.delete_scale('nightmare', identity)
    assert adapter.snapshot('nightmare')['records'] == []
    historic = adapter.save_scale('nightmare', None, 'nightmare_07_2nd', '1000x900', 1.1)
    adapter.save_scale('nightmare', historic, 'nightmare_07_2nd', '1000x900', 1.2)
    record = adapter.snapshot('nightmare')['records'][0]
    assert record['resolution'] == '1000x900' and record['scale'] == 1.2
