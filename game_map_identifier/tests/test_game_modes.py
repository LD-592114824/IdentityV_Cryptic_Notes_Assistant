"""Compatibility and isolation checks for the reserved dual-mode contract."""
from multiprocessing import Pipe
from types import SimpleNamespace
import pickle

import pytest

from src.game_modes import (
    MODE_CATALOG, ModeNotReadyError, get_mode_option, legacy_mode_option,
)
from src.recognition_profiles import DIFFICULTY_PROFILE, NIGHTMARE_PROFILE
from src.ui_adapter.remote_commands import RemoteCommands
from src.ui_adapter.ui_commands import UICommands


def test_legacy_resources_and_aliases_stay_identical():
    for alias, expected in ((None, DIFFICULTY_PROFILE), ("hard", DIFFICULTY_PROFILE),
                            ("nightmare_mode", NIGHTMARE_PROFILE)):
        option = legacy_mode_option(alias)
        assert option.mode_name == "厄运之女"
        assert option.require_runtime_profile() is expected


def test_catalog_is_picklable_and_has_four_isolated_entries():
    restored = pickle.loads(pickle.dumps(MODE_CATALOG))
    assert restored == MODE_CATALOG
    assert {o.display_name for o in restored} == {
        "厄运之女 · 困难", "厄运之女 · 噩梦", "磷光症 · 困难", "磷光症 · 噩梦",
    }
    assert len({o.resource_namespace for o in restored}) == 4


@pytest.mark.parametrize("difficulty", ["difficulty", "nightmare"])
def test_new_mode_has_no_legacy_resource_fallback(difficulty):
    option = get_mode_option("phosphorosis", difficulty)
    assert option.recognition_available
    assert option.legacy_profile is None
    assert option.recognition_strategy == "joint_geometry"
    assert option.workflow == "joint_recognition_localization"
    assert option.primary_action_label == "识别并定位"
    with pytest.raises(ModeNotReadyError):
        option.require_runtime_profile()


@pytest.mark.parametrize("mode,difficulty", [
    ("phosphorosi", "nightmare"), ("misfortune", "hard"), ("", "difficulty"),
])
def test_unknown_new_api_identifiers_do_not_fall_back(mode, difficulty):
    with pytest.raises(ValueError):
        get_mode_option(mode, difficulty)


def test_command_rejects_new_mode_and_busy_runtime_without_mutation():
    calls, errors = [], []
    backend = SimpleNamespace(_recognition_running=False,
                              _active_route_overlay_request_id=None,
                              _switch_recognition_profile=calls.append)
    commands = UICommands(backend, errors.append)
    commands.set_mode_selection("phosphorosis", "nightmare")
    assert calls == [] and "请先切换" in errors[-1]
    backend._active_route_overlay_request_id = 4
    commands.set_mode_selection("misfortune", "nightmare")
    assert calls == [] and "正在进行" in errors[-1]
    backend._active_route_overlay_request_id = None
    commands.set_mode_selection("misfortune", "nightmare")
    assert calls == ["nightmare"]


def test_frontend_transmits_both_identity_dimensions():
    front, back = Pipe()
    try:
        RemoteCommands(front, pytest.fail).set_mode_selection("phosphorosis", "difficulty")
        assert back.poll(1)
        assert back.recv() == ("set_mode_selection", ("phosphorosis", "difficulty"))
        RemoteCommands(front, pytest.fail).observe_and_localize("phosphorosis", "nightmare")
        assert back.poll(1)
        assert back.recv() == ("observe_and_localize", ("phosphorosis", "nightmare"))
    finally:
        front.close()
        back.close()


def test_joint_action_is_reserved_without_calling_cnn_or_legacy_locator():
    errors = []
    # An empty backend deliberately has no legacy recognition/localization
    # callbacks; the reserved entry must reject before any runtime work.
    commands = UICommands(SimpleNamespace(), errors.append)
    commands.observe_and_localize("phosphorosis", "nightmare")
    assert "请先切换到磷光症" in errors[-1]
    commands.observe_and_localize("misfortune", "difficulty")
    assert "厄运之女继续使用" in errors[-1]


def test_scoped_settings_cannot_mutate_legacy_resources(tmp_path):
    from test_qt_ui_adapter import backend_state
    from src.ui_adapter.bridge import run_backend_bridge
    backend = backend_state()
    backend.project_config = SimpleNamespace(app={}, root_dir=tmp_path)
    scheduled = []
    backend.after = lambda _delay, callback: scheduled.append(callback)
    backend.winfo_exists = lambda: True
    front, back = Pipe()
    try:
        run_backend_bridge(backend, back)
        front.send(('settings_request', (1, 'route', {
            'game_mode': 'phosphorosis', 'profile': 'nightmare',
            'changes': {'nightmare_route_map_version': 'lianghapi'},
        })))
        scheduled.pop(0)()
        assert front.poll(1)
        kind, response = front.recv()
        assert kind == 'settings_result'
        assert not response['ok']
        assert '不使用旧模式资源' in response['message']
        assert backend.project_config.app == {}
        assert list(tmp_path.iterdir()) == []
    finally:
        front.close()
        back.close()
