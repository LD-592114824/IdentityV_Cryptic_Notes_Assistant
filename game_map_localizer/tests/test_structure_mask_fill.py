from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from localize_frame import _fill_structure_mask_with_ignore


def test_fill_structure_mask_with_ignore_restores_mask_hole() -> None:
    structure_mask = np.array(
        [
            [255, 255, 255],
            [255,   0, 255],
            [255, 255, 255],
        ],
        dtype=np.uint8,
    )
    ignore_mask = np.array(
        [
            [0, 0, 0],
            [0, 255, 0],
            [0, 0, 0],
        ],
        dtype=np.uint8,
    )

    filled = _fill_structure_mask_with_ignore(structure_mask, ignore_mask)

    assert filled is not None
    assert filled.shape == structure_mask.shape
    assert np.array_equal(filled, np.full((3, 3), 255, dtype=np.uint8))
