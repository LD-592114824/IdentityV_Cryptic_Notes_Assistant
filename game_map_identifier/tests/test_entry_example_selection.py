from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.entry_example_selection import EntryExampleSelectionStore


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_store_groups_samples_and_loads_existing_selection(tmp_path: Path) -> None:
    first = tmp_path / "samples" / "nightmare_01_a.png"
    second = tmp_path / "samples" / "nightmare_02_a.png"
    first.parent.mkdir()
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    sample_manifest = tmp_path / "samples.json"
    _write_json(
        sample_manifest,
        {
            "samples": [
                {"map_id": "nightmare_01", "sample_id": "one", "image": "samples/nightmare_01_a.png"},
                {"map_id": "nightmare_02", "sample_id": "two", "image": "samples/nightmare_02_a.png"},
                {"map_id": "unknown", "sample_id": "ignored", "image": "samples/missing.png"},
            ]
        },
    )
    output = tmp_path / "entry"
    _write_json(output / "selection_manifest.json", {"entries": {"nightmare_01": first.name}})

    store = EntryExampleSelectionStore(tmp_path, ("nightmare_01", "nightmare_02"), sample_manifest, output)

    assert [item.sample_id for item in store.samples_by_label["nightmare_01"]] == ["one"]
    assert store.selected_candidate("nightmare_01").path == first.resolve()
    assert store.selected_candidate("nightmare_02") is None


def test_store_can_normalize_legacy_sample_labels(tmp_path: Path) -> None:
    source = tmp_path / "samples" / "nightmare_custom_01_capture.png"
    source.parent.mkdir()
    source.write_bytes(b"custom")
    sample_manifest = tmp_path / "samples.json"
    _write_json(
        sample_manifest,
        {
            "samples": [
                {
                    "map_id": "nightmare_custom_01",
                    "sample_id": "custom-one",
                    "image": "samples/nightmare_custom_01_capture.png",
                }
            ]
        },
    )

    store = EntryExampleSelectionStore(
        tmp_path,
        ("nightmare_14",),
        sample_manifest,
        tmp_path / "entry",
        label_normalizer=lambda label: {"nightmare_custom_01": "nightmare_14"}.get(label, label),
    )

    assert [item.sample_id for item in store.samples_by_label["nightmare_14"]] == ["custom-one"]


def test_save_publishes_fixed_filename_and_updates_manifest(tmp_path: Path) -> None:
    source = tmp_path / "samples" / "nightmare_01_capture.png"
    source.parent.mkdir()
    source.write_bytes(b"chosen-image")
    sample_manifest = tmp_path / "samples.json"
    _write_json(
        sample_manifest,
        {"samples": [{"map_id": "nightmare_01", "sample_id": "one", "image": "samples/nightmare_01_capture.png"}]},
    )
    output = tmp_path / "entry"
    store = EntryExampleSelectionStore(tmp_path, ("nightmare_01",), sample_manifest, output)

    written = store.save({"nightmare_01": store.samples_by_label["nightmare_01"][0]})

    assert written == [output / "nightmare_01.png"]
    assert written[0].read_bytes() == b"chosen-image"
    manifest = json.loads((output / "selection_manifest.json").read_text(encoding="utf-8"))
    assert manifest["entries"] == {"nightmare_01": source.name}
    assert manifest["updated_at"]


def test_save_rejects_sample_from_another_class(tmp_path: Path) -> None:
    source = tmp_path / "samples" / "nightmare_01_capture.png"
    source.parent.mkdir()
    source.write_bytes(b"chosen-image")
    sample_manifest = tmp_path / "samples.json"
    _write_json(
        sample_manifest,
        {"samples": [{"map_id": "nightmare_01", "sample_id": "one", "image": "samples/nightmare_01_capture.png"}]},
    )
    store = EntryExampleSelectionStore(
        tmp_path,
        ("nightmare_01", "nightmare_02"),
        sample_manifest,
        tmp_path / "entry",
    )

    with pytest.raises(ValueError, match="不属于"):
        store.save({"nightmare_02": source})


def test_save_is_blocked_when_release_selection_is_locked(tmp_path: Path) -> None:
    source = tmp_path / "samples" / "nightmare_01_capture.png"
    source.parent.mkdir()
    source.write_bytes(b"chosen-image")
    sample_manifest = tmp_path / "samples.json"
    _write_json(
        sample_manifest,
        {"samples": [{"map_id": "nightmare_01", "sample_id": "one", "image": "samples/nightmare_01_capture.png"}]},
    )
    lock_path = tmp_path / "selection.lock.json"
    lock_path.write_text("{}", encoding="utf-8")
    store = EntryExampleSelectionStore(
        tmp_path,
        ("nightmare_01",),
        sample_manifest,
        tmp_path / "entry",
        selection_lock_path=lock_path,
    )

    with pytest.raises(PermissionError, match="已锁定"):
        store.save({"nightmare_01": store.samples_by_label["nightmare_01"][0]})


def test_partial_lock_allows_new_unlocked_labels(tmp_path: Path) -> None:
    locked_source = tmp_path / "samples" / "nightmare_01_capture.png"
    new_source = tmp_path / "samples" / "nightmare_14_capture.png"
    locked_source.parent.mkdir()
    locked_source.write_bytes(b"locked")
    new_source.write_bytes(b"new")
    sample_manifest = tmp_path / "samples.json"
    _write_json(
        sample_manifest,
        {
            "samples": [
                {"map_id": "nightmare_01", "sample_id": "one", "image": "samples/nightmare_01_capture.png"},
                {"map_id": "nightmare_14", "sample_id": "fourteen", "image": "samples/nightmare_14_capture.png"},
            ]
        },
    )
    lock_path = tmp_path / "selection.lock.json"
    _write_json(lock_path, {"entries": [{"label": "nightmare_01"}]})
    store = EntryExampleSelectionStore(
        tmp_path,
        ("nightmare_01", "nightmare_14"),
        sample_manifest,
        tmp_path / "entry",
        selection_lock_path=lock_path,
    )

    written = store.save({"nightmare_14": store.samples_by_label["nightmare_14"][0]})

    assert written == [tmp_path / "entry" / "nightmare_14.png"]
    with pytest.raises(PermissionError, match="nightmare_01"):
        store.save({"nightmare_01": store.samples_by_label["nightmare_01"][0]})
