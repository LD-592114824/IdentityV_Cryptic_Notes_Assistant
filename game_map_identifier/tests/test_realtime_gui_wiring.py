from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from src.gui import GameMapIdentifierGUI, HOTKEY_DEFAULTS, HOTKEY_LABELS


def test_realtime_hotkey_has_default_and_label() -> None:
    assert HOTKEY_DEFAULTS["toggle_realtime_overlay"] == "F7"
    assert HOTKEY_LABELS["toggle_realtime_overlay"] == "实时同比覆盖"
    assert HOTKEY_DEFAULTS["toggle_realtime_scale_lock"] == "F9"
    assert HOTKEY_LABELS["toggle_realtime_scale_lock"] == "锁定实时缩放"


def test_old_config_without_new_hotkey_loads_default() -> None:
    dummy = SimpleNamespace(
        project_config=SimpleNamespace(
            app={"hotkeys": {"recognize": "F8", "confirm": "F3"}}
        )
    )

    hotkeys = GameMapIdentifierGUI._load_hotkeys(dummy)

    assert hotkeys["toggle_realtime_overlay"] == "F7"
    assert hotkeys["toggle_realtime_scale_lock"] == "F9"
    assert len(set(hotkeys.values())) == len(hotkeys)


def test_realtime_hotkey_dispatches_toggle_once_per_debounce_window(monkeypatch) -> None:
    calls = []
    dummy = SimpleNamespace(
        _hotkey_configuring=False,
        _hotkey_action_times={},
        toggle_realtime_overlay=lambda: calls.append("toggle"),
    )
    monkeypatch.setattr("src.gui.time.monotonic", lambda: 10.0)

    GameMapIdentifierGUI._trigger_hotkey_action(dummy, "toggle_realtime_overlay")
    GameMapIdentifierGUI._trigger_hotkey_action(dummy, "toggle_realtime_overlay")

    assert calls == ["toggle"]


def test_scale_lock_uses_current_confident_scale_and_toggles_off() -> None:
    applied = []
    status = []
    controller = SimpleNamespace(
        active=True,
        map_id="map_01_1st",
        current_scale=0.73,
        set_scale_lock=lambda value: applied.append(value),
    )
    dummy = SimpleNamespace(
        _active_floor_suffix="1st",
        _semantic_cv_map_id=lambda _floor: "map_01_1st",
        _realtime_scale_lock=None,
        _realtime_overlay_controller=controller,
        _realtime_localization_anchors={},
        _hotkeys={"toggle_realtime_scale_lock": "F9"},
        status_var=SimpleNamespace(set=lambda value: status.append(value)),
    )

    GameMapIdentifierGUI.toggle_realtime_scale_lock(dummy)
    GameMapIdentifierGUI.toggle_realtime_scale_lock(dummy)

    assert applied == [0.73, None]
    assert dummy._realtime_scale_lock is None
    assert "scale=0.7300" in status[0]
    assert "解除" in status[1]


def test_registered_global_hotkey_queue_dispatches_without_focus() -> None:
    calls = []
    dummy = SimpleNamespace(
        _realtime_hotkey_listener=SimpleNamespace(
            registered=True,
            pop_triggered=lambda: 1,
        ),
        _hotkey_configuring=False,
        _realtime_overlay_key_down=True,
        _trigger_hotkey_action=lambda action: calls.append(action),
    )

    GameMapIdentifierGUI._poll_realtime_overlay_key(dummy)

    assert calls == ["toggle_realtime_overlay"]
    assert dummy._realtime_overlay_key_down is False


def test_registered_scale_lock_hotkey_dispatches_without_focus() -> None:
    calls = []
    dummy = SimpleNamespace(
        _scale_lock_hotkey_listener=SimpleNamespace(
            registered=True,
            pop_triggered=lambda: 1,
        ),
        _hotkey_configuring=False,
        _scale_lock_key_down=True,
        _trigger_hotkey_action=lambda action: calls.append(action),
    )

    GameMapIdentifierGUI._poll_scale_lock_key(dummy)

    assert calls == ["toggle_realtime_scale_lock"]
    assert dummy._scale_lock_key_down is False


def test_shutdown_closes_realtime_controller_before_legacy_worker() -> None:
    calls = []
    dummy = SimpleNamespace(
        _realtime_hotkey_listener=SimpleNamespace(
            stop=lambda: calls.append("hotkey")
        ),
        _scale_lock_hotkey_listener=SimpleNamespace(
            stop=lambda: calls.append("scale-hotkey")
        ),
        _realtime_overlay_controller=SimpleNamespace(
            shutdown=lambda: calls.append("realtime")
        ),
        _stop_semantic_cv_worker=lambda: calls.append("legacy"),
        destroy=lambda: calls.append("tk"),
    )

    GameMapIdentifierGUI._shutdown_application(dummy)

    assert calls == ["hotkey", "scale-hotkey", "realtime", "legacy", "tk"]


def test_checked_in_config_contains_independent_realtime_defaults() -> None:
    config_path = Path(__file__).parents[1] / "config" / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))

    assert config["hotkeys"]["toggle_realtime_overlay"] == "F7"
    assert config["hotkeys"]["toggle_realtime_scale_lock"] == "F9"
    assert config["realtime_overlay_scale_min"] == 1.1
    assert config["realtime_overlay_scale_max"] == 1.55
    assert config["realtime_overlay_global_scale_step"] == 0.03
    assert config["realtime_overlay_bad_frames_to_hide"] == 3
    assert config["realtime_overlay_good_frames_to_show"] == 2
    assert config["realtime_overlay_micro_position_radius"] == 50
    assert config["realtime_overlay_wide_position_radius"] == 150
    assert config["realtime_overlay_micro_scale_radius"] == 0.03
    assert config["realtime_overlay_wide_scale_radius"] == 0.08
    assert config["semantic_cv_fixed_scale"] == 0.67
