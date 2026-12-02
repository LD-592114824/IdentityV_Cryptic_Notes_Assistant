from pathlib import Path

import numpy as np

from src.profile_sample_store import ProfileSampleStore
from src.recognition_profiles import (
    DIFFICULTY_PROFILE,
    NIGHTMARE_PROFILE,
    canonical_profile_label,
    get_recognition_profile,
)
from src.gui import base_map_id_from_alignment, resolve_entry_template_path


def test_nightmare_profile_has_eighteen_layouts_and_three_floors() -> None:
    assert NIGHTMARE_PROFILE.labels == tuple(f"nightmare_{index:02d}" for index in range(1, 19))
    assert NIGHTMARE_PROFILE.entry_floor == "2nd"
    assert NIGHTMARE_PROFILE.entry_door == "second_floor_side_door"
    assert NIGHTMARE_PROFILE.floors == ("b1", "1st", "2nd")
    assert NIGHTMARE_PROFILE.architecture == DIFFICULTY_PROFILE.architecture == "resnet18"
    assert NIGHTMARE_PROFILE.pretrained is DIFFICULTY_PROFILE.pretrained is True


def test_profiles_use_isolated_samples_and_models(tmp_path: Path) -> None:
    assert NIGHTMARE_PROFILE.manifest_path(tmp_path) != DIFFICULTY_PROFILE.manifest_path(tmp_path)
    assert NIGHTMARE_PROFILE.sample_dir(tmp_path) != DIFFICULTY_PROFILE.sample_dir(tmp_path)
    assert NIGHTMARE_PROFILE.checkpoint_path(tmp_path) != DIFFICULTY_PROFILE.checkpoint_path(tmp_path)
    assert NIGHTMARE_PROFILE.onnx_path(tmp_path) != DIFFICULTY_PROFILE.onnx_path(tmp_path)
    assert NIGHTMARE_PROFILE.info_path(tmp_path) != DIFFICULTY_PROFILE.info_path(tmp_path)


def test_nightmare_sample_store_writes_profile_metadata(tmp_path: Path) -> None:
    store = ProfileSampleStore(tmp_path, NIGHTMARE_PROFILE)
    image = np.zeros((12, 16, 3), dtype=np.uint8)

    item = store.save(
        "nightmare_03",
        image,
        roi_version="test_roi",
        note="test",
    )

    manifest = store.read_manifest()
    assert item["entry_floor"] == "2nd"
    assert item["entry_door"] == "second_floor_side_door"
    assert manifest["profile"] == "nightmare"
    assert manifest["floors"] == ["b1", "1st", "2nd"]
    assert store.counts()["nightmare_03"] == 1


def test_profile_aliases_are_supported() -> None:
    assert get_recognition_profile("hard") is DIFFICULTY_PROFILE
    assert get_recognition_profile("nightmare_mode") is NIGHTMARE_PROFILE


def test_legacy_nightmare_custom_model_labels_map_to_formal_layouts() -> None:
    assert canonical_profile_label(NIGHTMARE_PROFILE, "nightmare_custom_01") == "nightmare_14"
    assert canonical_profile_label(NIGHTMARE_PROFILE, "nightmare_custom_05") == "nightmare_18"
    assert canonical_profile_label(NIGHTMARE_PROFILE, "nightmare_13") == "nightmare_13"


def test_nightmare_entry_example_resolves_by_layout_id(tmp_path: Path) -> None:
    entry_dir = tmp_path / "nightmare_entries"
    entry_dir.mkdir()
    expected = entry_dir / "nightmare_07.png"
    expected.write_bytes(b"example")

    resolved = resolve_entry_template_path(
        {"nightmare_recognition_entry_template_dir": str(entry_dir)},
        "nightmare_07_2nd",
    )

    assert resolved == expected


def test_base_map_id_supports_all_nightmare_floors() -> None:
    assert base_map_id_from_alignment("nightmare_03_b1") == "nightmare_03"
    assert base_map_id_from_alignment("nightmare_03_1st") == "nightmare_03"
    assert base_map_id_from_alignment("nightmare_03_2nd") == "nightmare_03"
