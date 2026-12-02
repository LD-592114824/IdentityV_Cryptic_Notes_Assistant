from types import SimpleNamespace

import numpy as np
import pytest

from src.gui import GameMapIdentifierGUI
from src.recognition_profiles import NIGHTMARE_PROFILE


def installed_gui_without_sample_configs(tmp_path):
    gui = object.__new__(GameMapIdentifierGUI)
    gui.project_config = SimpleNamespace(root_dir=tmp_path, app={}, maps={})
    gui.recognition_profile = NIGHTMARE_PROFILE
    gui.cnn_classifier = SimpleNamespace(info=SimpleNamespace(labels=[
        *(f"nightmare_{n:02d}" for n in range(1,22)),
        "nightmare_custom_01", "nightmare_custom_02", "nightmare_custom_03",
    ]))
    gui.sample_db = SimpleNamespace(samples=[])
    return gui


@pytest.mark.parametrize("label,runtime", [
    ("nightmare_custom_01","nightmare_22"),
    ("nightmare_custom_02","nightmare_23"),
    ("nightmare_custom_03","nightmare_24"),
])
def test_installed_summary_keeps_high_confidence_custom_class_without_collection_metadata(tmp_path,label,runtime):
    gui = installed_gui_without_sample_configs(tmp_path)
    raw = {item:0.001 for item in gui.cnn_classifier.info.labels}
    raw[label] = 0.981
    scores = gui._normalize_cnn_scores(raw)
    summary = gui._summary_from_cnn(np.zeros((128,192,3),np.uint8),scores)
    assert len(summary.results) == 24
    assert {item.map_id for item in summary.results} == set(scores)
    assert summary.best.map_id == runtime
    assert summary.best.cnn_score == 0.981
    assert summary.is_reliable


def test_shared_variant_names_are_available_but_unmodelled_27_is_not(tmp_path):
    gui = installed_gui_without_sample_configs(tmp_path)
    assert gui._recognition_label_name("nightmare_25") == "噩梦模式布局 25"
    assert gui._recognition_label_name("nightmare_26") == "噩梦模式布局 26"
    assert gui._recognition_label_name("nightmare_27") is None
