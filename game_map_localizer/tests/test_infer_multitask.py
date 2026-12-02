import numpy as np
import pytest

from deep_learning.infer_multitask import _unletterbox


def test_unletterbox_restores_original_shape_for_extreme_aspect_ratio() -> None:
    probability = np.ones((576, 960), dtype=np.float32)

    restored = _unletterbox(probability, (1332, 1474))

    assert restored.shape == (1332, 1474)
    assert np.allclose(restored, 1.0)


def test_unletterbox_rejects_empty_probability_map() -> None:
    with pytest.raises(ValueError, match="概率图为空"):
        _unletterbox(np.zeros((0, 960), dtype=np.float32), (1332, 1474))
