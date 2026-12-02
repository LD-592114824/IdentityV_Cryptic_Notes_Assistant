"""Boundary completion changes search canvas, not the entrance search domain."""
from pathlib import Path

import numpy as np
import pytest

from src.phosphorosis_shared_cv import SharedCVMatcher

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def padding():
    return SharedCVMatcher(ROOT).localizer._anchor_search_border_padding


@pytest.mark.parametrize('center', [(-28, 507), (200, -29), (850, 300), (300, 900), (-30, -40)])
def test_full_original_window_survives_each_template_edge(padding, center):
    template = (1200, 1100)
    observation = (475, 514)
    window = dict(predicted_top_left=list(center), radius_px=48)
    border = padding(template, observation, 1.490, window, 8)
    ph, pw = (round(n * float(np.float32(1.490))) for n in observation)
    cx, cy = center
    # Inclusive response bounds must accommodate the whole original 97x97 grid.
    assert cx + border - 48 >= 0 and cy + border - 48 >= 0
    assert cx + border + 48 <= template[1] + 2*border - pw
    assert cy + border + 48 <= template[0] + 2*border - ph
    assert window == dict(predicted_top_left=list(center), radius_px=48)
    assert border >= 8 and border % 64 == 0


def test_interior_keeps_original_padding_and_nearby_frames_reuse_bucket(padding):
    assert padding((1620, 1500), (300, 400), 1.490,
                   dict(predicted_top_left=[500, 500], radius_px=48), 8) == 8
    assert {padding((1620, 1500), (475, 514), 1.490,
                    dict(predicted_top_left=[x, 507], radius_px=48), 8)
            for x in (-19, -28, -29)} == {128}


def test_bad_off_map_anchor_does_not_allocate_huge_border(padding):
    for center in ((-10000, -10000), (10000, 10000)):
        assert padding((1620, 1500), (475, 514), 1.490,
                       dict(predicted_top_left=center, radius_px=48), 8) == 8
