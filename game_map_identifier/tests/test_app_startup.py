from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from src.app import should_load_runtime_sample_database
from src.gui import GameMapIdentifierGUI, HiddenPreviewSink


def test_cnn_only_mode_does_not_load_historical_screenshot_samples() -> None:
    assert should_load_runtime_sample_database(
        {"enable_screenshot_sample_match": False, "cnn_only_mode": True}
    ) is False


def test_legacy_sample_matching_can_still_be_enabled_explicitly() -> None:
    assert should_load_runtime_sample_database(
        {"enable_screenshot_sample_match": True, "cnn_only_mode": False}
    ) is True


def test_main_window_background_asset_is_packaged() -> None:
    project_root = Path(__file__).resolve().parents[1]
    background_path = project_root / "assets" / "ui" / "main_window_background.png"
    assert background_path.is_file()
    with Image.open(background_path) as image:
        assert image.size == (2000, 1413)


def test_settings_window_background_asset_is_packaged() -> None:
    project_root = Path(__file__).resolve().parents[1]
    background_path = project_root / "assets" / "ui" / "settings_window_background.png"
    assert background_path.is_file()
    with Image.open(background_path) as image:
        assert image.size == (1536, 1024)


def test_copyright_statement_background_asset_is_packaged_without_resizing() -> None:
    project_root = Path(__file__).resolve().parents[1]
    background_path = project_root / "assets" / "ui" / "copyright_statement_background.png"
    assert background_path.is_file()
    with Image.open(background_path) as image:
        assert image.size == (1254, 1254)


def test_hydra_slider_knob_is_a_transparent_asset() -> None:
    project_root = Path(__file__).resolve().parents[1]
    knob_path = project_root / "assets" / "ui" / "hydra_slider_knob.png"
    assert knob_path.is_file()
    with Image.open(knob_path) as image:
        assert image.mode == "RGBA"
        assert image.getchannel("A").getextrema() == (0, 255)
        assert image.getchannel("A").getbbox() is not None


def test_hidden_preview_sink_accepts_runtime_images_without_a_widget() -> None:
    sink = HiddenPreviewSink()
    assert sink.set_image(np.zeros((12, 12, 3), dtype=np.uint8)) is None


def test_semantic_cv_root_falls_back_to_packaged_localizer(tmp_path: Path) -> None:
    package_root = tmp_path / "package"
    localizer_root = package_root / "game_map_localizer"
    localizer_root.mkdir(parents=True)
    (localizer_root / "GameMapLocalizer.exe").touch()

    window = GameMapIdentifierGUI.__new__(GameMapIdentifierGUI)
    window.project_config = SimpleNamespace(
        root_dir=package_root,
        app={"semantic_cv_project_dir": "../game_map_localizer"},
    )

    assert window._semantic_cv_project_root() == localizer_root
