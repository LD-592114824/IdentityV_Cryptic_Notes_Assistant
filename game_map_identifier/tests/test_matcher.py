from __future__ import annotations

import numpy as np

from src.matcher import combine_scores, template_match_score


def test_combine_scores_uses_weights() -> None:
    cfg = {"template_weight": 0.6, "feature_weight": 0.4}
    assert abs(combine_scores(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, cfg) - 0.6) < 1e-6


def test_template_match_identical_image_scores_high() -> None:
    image = np.zeros((80, 80), dtype=np.uint8)
    image[20:60, 30:50] = 255
    score, scale = template_match_score(image, image.copy(), {"enable_multiscale": False})
    assert score > 0.99
    assert scale == 1.0
