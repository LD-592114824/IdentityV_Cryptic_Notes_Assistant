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
