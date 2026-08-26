import json
from pathlib import Path

import pytest

from tools.relabel_latest_profile_batch import relabel_latest_batch


def _write_manifest(root: Path, labels: list[str]) -> Path:
    sample_dir = root / "assets" / "samples"
    sample_dir.mkdir(parents=True)
    samples = []
    for index, label in enumerate(labels):
        sample_id = f"{label}_sample_{index}"
        image = sample_dir / f"{sample_id}.png"
        image.write_bytes(str(index).encode("ascii"))
        samples.append(
            {
                "sample_id": sample_id,
                "map_id": label,
                "map_name": label,
                "image": image.relative_to(root).as_posix(),
            }
        )
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps({"labels": ["nightmare_11", "nightmare_12"], "samples": samples}),
        encoding="utf-8",
    )
    return manifest


def test_relabel_latest_batch_updates_manifest_and_image_names(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path, ["nightmare_11", "nightmare_12", "nightmare_12"])

    relabel_latest_batch(
        tmp_path,
        manifest,
        source_label="nightmare_12",
        target_label="nightmare_13",
        count=2,
    )

    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["labels"][-1] == "nightmare_13"
    assert [sample["map_id"] for sample in payload["samples"]] == [
        "nightmare_11",
        "nightmare_13",
        "nightmare_13",
    ]
    for sample in payload["samples"][-2:]:
        assert sample["sample_id"].startswith("nightmare_13_")
        assert (tmp_path / sample["image"]).is_file()


def test_relabel_latest_batch_rejects_non_contiguous_source_batch(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path, ["nightmare_12", "nightmare_11", "nightmare_12"])

    with pytest.raises(RuntimeError, match="latest 2 samples"):
        relabel_latest_batch(
            tmp_path,
            manifest,
            source_label="nightmare_12",
            target_label="nightmare_13",
            count=2,
        )
