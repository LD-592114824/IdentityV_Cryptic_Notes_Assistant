import json
from pathlib import Path
from types import SimpleNamespace

from src.gui import GameMapIdentifierGUI
from src.recognition_profiles import DIFFICULTY_PROFILE, NIGHTMARE_PROFILE


class _Value:
    def __init__(self) -> None:
        self.value = ""

    def set(self, value: str) -> None:
        self.value = value


def test_switch_profile_loads_target_model_before_persisting(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text('{"recognition_profile": "difficulty"}\n', encoding="utf-8")
    gui = object.__new__(GameMapIdentifierGUI)
    gui.project_config = SimpleNamespace(
        root_dir=tmp_path,
        app_config_path=config_path,
        app={"recognition_profile": "difficulty", "enable_cnn_match": True},
    )
    gui.recognition_profile = DIFFICULTY_PROFILE
    gui.cnn_classifier = object()
    gui.cnn_load_error = ""
    gui._recognition_running = False
    gui.status_var = _Value()
    gui.result_var = _Value()
    gui._refresh_main_window_controls = lambda: None
    reset_profiles = []
    gui._reset_recognition_session_for_profile = reset_profiles.append
    loaded_profiles = []

    class _Service:
        def __init__(self, root, profile) -> None:
            assert root == tmp_path
            loaded_profiles.append(profile)
            self.classifier = f"classifier:{profile.key}"

    monkeypatch.setattr("src.gui.CNNRecognitionService", _Service)

    GameMapIdentifierGUI._switch_recognition_profile(gui, "nightmare")

    assert loaded_profiles == [NIGHTMARE_PROFILE]
    assert gui.recognition_profile is NIGHTMARE_PROFILE
    assert gui.cnn_classifier == "classifier:nightmare"
    assert reset_profiles == [NIGHTMARE_PROFILE]
    assert json.loads(config_path.read_text(encoding="utf-8"))["recognition_profile"] == "nightmare"
    assert "噩梦模式" in gui.result_var.value
