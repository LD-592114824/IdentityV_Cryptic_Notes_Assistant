import pytest

from src.gui import semantic_cv_unconfigured_scale_step, semantic_cv_unconfigured_scale_window
from src.scale_store import scale_profile_app_config


def test_nightmare_basement_override_keeps_other_floors_and_profile_ranges():
    app = {
        'alignment_map_roi': [0, 0, 1474, 1332],
        'semantic_cv_unconfigured_base_scale_min': 0.5,
        'semantic_cv_unconfigured_base_scale_max': 0.8,
        'semantic_cv_unconfigured_scale_step': 0.01,
        'semantic_cv_unconfigured_scale_ranges': {'2nd': {'min': 0.6, 'max': 0.9}},
        'nightmare_semantic_cv_unconfigured_scale_ranges': {
            'b1': {'min': 1.0, 'max': 3.0, 'step': 0.01},
        },
    }
    nightmare = scale_profile_app_config(app, 'nightmare')
    assert semantic_cv_unconfigured_scale_window(nightmare, (1474, 1332), 'b1') == (1., 3., 1.)
    assert semantic_cv_unconfigured_scale_step(nightmare, 'b1') == 0.01
    assert semantic_cv_unconfigured_scale_window(nightmare, (1474, 1332), '1st') == (0.8, 1.6, 1.)
    assert semantic_cv_unconfigured_scale_window(nightmare, (1474, 1332), '2nd') == (0.6, 0.9, 1.)
    difficulty = scale_profile_app_config(app, 'difficulty')
    assert semantic_cv_unconfigured_scale_window(difficulty, (1474, 1332), '1st') == (0.5, 0.8, 1.)
    assert 'b1' not in difficulty['semantic_cv_unconfigured_scale_ranges']
    minimum, maximum, multiplier = semantic_cv_unconfigured_scale_window(nightmare, (1106, 999), 'b1')
    assert minimum == pytest.approx(multiplier)
    assert maximum == pytest.approx(3 * multiplier)
    assert semantic_cv_unconfigured_scale_step(nightmare, 'b1') == 0.01
