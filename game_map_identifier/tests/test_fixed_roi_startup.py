import json

from src.first_run_setup import ensure_first_run_feature_area
from src.gui import HOTKEY_DEFAULTS


def test_first_run_marks_fixed_roi_profiles_without_picker(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    app_config = {"capture_mode": "fixed_screen_roi"}

    assert ensure_first_run_feature_area(config_path, app_config)
    assert app_config["user_feature_area_configured"] is True
    assert app_config["user_location_area_configured"] is True

    persisted = json.loads(config_path.read_text(encoding="utf-8"))
    assert persisted["user_feature_area_configured"] is True
    assert persisted["user_location_area_configured"] is True


def test_fixed_roi_workflow_has_no_reselect_hotkeys() -> None:
    assert "reselect_feature_area" not in HOTKEY_DEFAULTS
    assert "reselect_location_area" not in HOTKEY_DEFAULTS
