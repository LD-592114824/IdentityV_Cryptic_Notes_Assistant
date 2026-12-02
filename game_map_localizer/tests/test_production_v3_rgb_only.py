from pathlib import Path
import csv
import sys

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deep_learning.data.multitask_rgb_dataset import MultitaskFogRGBDataset
from deep_learning.models.segformer_multitask_rgb import SegformerB0MultitaskRGB, known_bg_probability
from deep_learning.tools.convert_annotations_to_rgb_multitask_v3 import (
    AnnotationArrays,
    build_rgb_only_multitask_labels,
)

REPORTS = PROJECT_ROOT / "reports" / "production_v3_rgb152"
DATASET = Path("D:/IVH/multitask_dataset_v3_rgb152")


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_v3_manifest_is_deduped_after_keep_latest() -> None:
    rows = [row for row in _csv_rows(REPORTS / "dataset_manifest.csv") if row.get("status") == "ok"]

    assert len(rows) == 148
    assert len({row["sample_id"] for row in rows}) == 148
    assert len({row["image_hash"] for row in rows}) == 148
    assert "20260806_010219_280_map_01_1st" not in {row["sample_id"] for row in rows}
    assert "20260827_204221_463_map_01_1st" in {row["sample_id"] for row in rows}


def test_v3_dataset_returns_rgb_only_input() -> None:
    sample_id = _csv_rows(REPORTS / "dataset_manifest.csv")[0]["sample_id"]
    ds = MultitaskFogRGBDataset(DATASET, [sample_id], size=(64, 96), augment=False)
    item = ds[0]

    assert item["image"].shape == (3, 64, 96)
    assert "structure" not in item


def test_v3_label_mapping_uses_clean_unpainted_as_structure() -> None:
    shape = (8, 8)
    z = np.zeros(shape, np.uint8)
    arrays = AnnotationArrays(
        label=np.full(shape, 255, np.uint8),
        weight=z.copy(),
        probability=None,
        manual_fog=z.copy(),
        manual_bg=z.copy(),
        transition=z.copy(),
        auto_fog=z.copy(),
        auto_bg=z.copy(),
        auto_erase=z.copy(),
    )
    arrays.manual_bg[0, 0] = 255
    arrays.manual_fog[1, 1] = 255
    arrays.transition[2, 2] = 255
    arrays.auto_erase[3, 3] = 255

    semantic, sem_w, visibility, vis_w, structure, audit = build_rgb_only_multitask_labels(arrays)

    assert semantic[0, 0] == 0 and visibility[0, 0] == 0
    assert semantic[1, 1] == 0 and visibility[1, 1] == 2
    assert semantic[2, 2] == 0 and visibility[2, 2] == 1
    assert semantic[4, 4] == 1 and visibility[4, 4] == 0
    assert sem_w[3, 3] == 0 and vis_w[3, 3] == 0
    assert structure[4, 4] == 255
    assert audit["structure_pixels"] == 60


def test_v3_tiny_model_output_shapes_and_known_bg_product() -> None:
    model = SegformerB0MultitaskRGB(pretrained=False, tiny=True, decoder_hidden_size=64)
    outputs = model(torch.randn(1, 3, 64, 96))

    assert outputs.semantic_logits.shape == (1, 2, 64, 96)
    assert outputs.visibility_logits.shape == (1, 3, 64, 96)
    expected = torch.softmax(outputs.semantic_logits, dim=1)[:, 0] * torch.softmax(outputs.visibility_logits, dim=1)[:, 0]
    assert torch.allclose(known_bg_probability(outputs.semantic_logits, outputs.visibility_logits), expected)


def test_v3_split_excludes_frozen_test_from_cv() -> None:
    split_rows = _csv_rows(REPORTS / "development_test_split.csv")
    fold_rows = _csv_rows(REPORTS / "fold_assignments.csv")
    frozen = {row["sample_id"] for row in split_rows if row["split"] == "test"}
    development = {row["sample_id"] for row in split_rows if row["split"] == "development"}
    folded = {row["sample_id"] for row in fold_rows}

    assert len(development) == 124
    assert len(frozen) == 24
    assert folded == development
    assert not frozen & folded
