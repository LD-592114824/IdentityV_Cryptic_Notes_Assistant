from pathlib import Path

import localize_frame


def test_processed_template_cache_reuses_loaded_object(monkeypatch, tmp_path: Path) -> None:
    loaded = object()
    calls: list[tuple[Path, str]] = []

    def fake_load(template_dir: Path, map_id: str):
        calls.append((template_dir, map_id))
        return loaded

    monkeypatch.setattr(localize_frame, "load_processed_template", fake_load)
    localize_frame._PROCESSED_TEMPLATE_CACHE.clear()

    first = localize_frame._load_cached_processed_template(tmp_path, "map_24_1st")
    second = localize_frame._load_cached_processed_template(tmp_path, "map_24_1st")

    assert first is loaded
    assert second is loaded
    assert calls == [(tmp_path, "map_24_1st")]


def test_lossless_packaged_distance_field_loads_and_is_cached(tmp_path):
    import json
    import cv2
    import numpy as np
    from src.template_preprocessor import load_processed_template
    from src.utils import imwrite_unicode
    original, compressed = tmp_path / "original/map_24_1st", tmp_path / "compressed/map_24_1st"
    field = np.arange(600, dtype=np.float32).reshape(20, 30) / 13
    for folder in (original, compressed):
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text(json.dumps({"map_id": "map_24_1st", "crop_offset": [3, 4]}))
        imwrite_unicode(folder / "image.png", np.zeros((20, 30, 3), dtype=np.uint8))
        for name in ("corridor", "room", "map", "edge", "stair"):
            imwrite_unicode(folder / f"{name}_mask.png", np.zeros((20, 30), dtype=np.uint8))
    np.save(original / "distance_transform.npy", field)
    np.savez_compressed(compressed / "distance_transform.npz", distance_transform=field)
    old = load_processed_template(original.parent, "map_24_1st")
    new = load_processed_template(compressed.parent, "map_24_1st")
    assert np.array_equal(old.distance_transform, new.distance_transform)
    assert old.crop_offset == new.crop_offset == (3, 4)
    assert load_processed_template(compressed.parent, "map_24_1st") is new
