import json
from pathlib import Path

from src.recognition_profiles import NIGHTMARE_PROFILE
from tools.train_cnn_classifier import CNN_TRAINING_MAP_IDS, NIGHTMARE_CNN_TRAINING_MAP_IDS, training_labels_for_manifest


def test_cnn_training_is_limited_to_base_layouts() -> None:
    assert CNN_TRAINING_MAP_IDS == {f"map_{index:02d}" for index in range(1, 23)}


def test_nightmare_training_requires_its_twenty_one_base_labels() -> None:
    assert NIGHTMARE_CNN_TRAINING_MAP_IDS == {f"nightmare_{index:02d}" for index in range(1, 22)}
    assert NIGHTMARE_CNN_TRAINING_MAP_IDS.isdisjoint(CNN_TRAINING_MAP_IDS)


def test_manifest_adds_new_independent_27_28_classes_without_empty_variant_classes(tmp_path) -> None:
    labels = [*(f"nightmare_{index:02d}" for index in range(1,22)),
              "nightmare_custom_01", "nightmare_custom_02", "nightmare_custom_03",
              "nightmare_27", "nightmare_28"]
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'collection_labels': labels + ['nightmare_custom_04','nightmare_custom_05']}), encoding='utf-8')
    samples = [(label, Path(f'{label}.png')) for label in labels]
    assert training_labels_for_manifest(NIGHTMARE_PROFILE, manifest, samples) == labels
