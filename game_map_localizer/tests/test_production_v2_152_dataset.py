from pathlib import Path
import csv
import sys

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deep_learning.data.multitask_dataset import build_distance_channel, corrupt_structure_prior
from deep_learning.models.segformer_multitask_5ch import SegformerB0Multitask5ch, known_bg_probability

REPORTS = PROJECT_ROOT / "reports" / "production_v2_152"
DATASET = Path("D:/IVH/fog_background_multitask_production_v2_152")


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_production_v2_manifest_has_152_unique_completed_samples() -> None:
    rows = _csv_rows(REPORTS / "dataset_manifest.csv")
    ok = [row for row in rows if row.get("status") == "ok"]

    assert len(ok) == 152
    assert len({row["sample_id"] for row in ok}) == 152
    hashes = [row["image_hash"] for row in ok]
    assert len(set(hashes)) == len(hashes)


def test_production_v2_batches_are_marked_from_v1_manifest() -> None:
    rows = [row for row in _csv_rows(REPORTS / "dataset_manifest.csv") if row.get("status") == "ok"]

    assert sum(row["annotation_batch"] == "repaired_old88" for row in rows) == 88
    assert sum(row["annotation_batch"] == "new_samples" for row in rows) == 64


def test_frozen_test_is_excluded_from_cv_folds() -> None:
    split_rows = _csv_rows(REPORTS / "development_test_split.csv")
    fold_rows = _csv_rows(REPORTS / "fold_assignments.csv")
    frozen = {row["sample_id"] for row in split_rows if row["split"] == "test"}
    development = {row["sample_id"] for row in split_rows if row["split"] == "development"}
    folded = {row["sample_id"] for row in fold_rows}

    assert len(development) == 128
    assert len(frozen) == 24
    assert folded == development
    assert not frozen & folded


def test_transition_and_fog_supervision_mapping() -> None:
    rows = [row for row in _csv_rows(REPORTS / "dataset_manifest.csv") if row.get("status") == "ok"]
    sample_id = max(rows, key=lambda row: int(row.get("transition_pixels") or 0))["sample_id"]
    semantic = cv2.imread(str(DATASET / "semantic_labels" / f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)
    visibility = cv2.imread(str(DATASET / "visibility_labels" / f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)
    visibility_weight = cv2.imread(str(DATASET / "visibility_weights" / f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)

    assert semantic is not None
    assert visibility is not None
    assert visibility_weight is not None
    assert np.count_nonzero((visibility == 1) & (visibility_weight > 0)) > 0
    assert not np.any((visibility == 2) & (semantic == 0))


def test_known_bg_probability_is_product_of_bg_and_clear() -> None:
    semantic_logits = torch.randn(2, 2, 8, 8)
    visibility_logits = torch.randn(2, 3, 8, 8)

    expected = torch.softmax(semantic_logits, dim=1)[:, 0] * torch.softmax(visibility_logits, dim=1)[:, 0]

    assert torch.allclose(known_bg_probability(semantic_logits, visibility_logits), expected)


def test_tiny_model_output_shapes_and_distance_corruption() -> None:
    model = SegformerB0Multitask5ch(pretrained=False, tiny=True, head_style="production")
    outputs = model(torch.randn(1, 5, 64, 96))

    assert outputs.semantic_logits.shape == (1, 2, 64, 96)
    assert outputs.visibility_logits.shape == (1, 3, 64, 96)

    structure = np.zeros((32, 32), dtype=np.uint8)
    structure[8:24, 8:24] = 255
    corrupted = corrupt_structure_prior(structure)
    distance = build_distance_channel(corrupted)

    assert corrupted.shape == structure.shape
    assert distance.shape == structure.shape
    assert np.isfinite(distance).all()

