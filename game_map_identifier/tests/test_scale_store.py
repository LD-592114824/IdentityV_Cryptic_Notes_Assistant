import json

from src.scale_store import (
    SavedScale,
    add_confirmed_scale,
    delete_saved_scale,
    scale_resolution_display,
    scale_profile_app_config,
    saved_scale_records,
    update_saved_scale,
)


def _app_config() -> dict:
    return {
        "alignment_reference_capture_size": [2560, 1440],
        "semantic_cv_per_layout_scale_path": "config/baseline.json",
        "semantic_cv_confirmed_scale_path": "config/confirmed.json",
        "alignment_scale_config_path": "config/legacy.json",
    }


def _write_scale_files(root) -> None:
    config = root / "config"
    config.mkdir()
    (config / "baseline.json").write_text(
        json.dumps({"layouts": {"map_01_1st": {"scale": 0.625, "source": "reviewed"}}}), encoding="utf-8"
    )
    (config / "confirmed.json").write_text(
        json.dumps({"layouts": {"map_01_1st": {"1106x999": {"scale": 0.833, "roi_size": [1106, 999]}}}}),
        encoding="utf-8",
    )
    (config / "legacy.json").write_text(json.dumps({"scales": {"global": {"scale": 0.67}}}), encoding="utf-8")


def test_scale_store_reads_all_persistent_sources(tmp_path) -> None:
    _write_scale_files(tmp_path)

    records = saved_scale_records(tmp_path, _app_config())

    assert {(item.kind, item.map_id, item.resolution, item.scale) for item in records} == {
        ("baseline", "map_01_1st", "2560x1440", 0.625),
        ("confirmed", "map_01_1st", "1106x999", 0.833),
    }


def test_scale_store_updates_adds_and_deletes_resolution_records(tmp_path) -> None:
    _write_scale_files(tmp_path)
    app = _app_config()
    baseline = SavedScale("baseline", "map_01_1st", "2560x1440", 0.625)
    confirmed = SavedScale("confirmed", "map_01_1st", "1106x999", 0.833)

    update_saved_scale(tmp_path, app, baseline, 0.626)
    update_saved_scale(tmp_path, app, confirmed, 0.834)
    added = add_confirmed_scale(tmp_path, app, "MAP_02_2ND", "900x812", 0.79)
    delete_saved_scale(tmp_path, app, confirmed)

    records = saved_scale_records(tmp_path, app)
    values = {(item.kind, item.map_id, item.resolution): item.scale for item in records}
    assert values[("baseline", "map_01_1st", "2560x1440")] == 0.626
    assert ("confirmed", "map_01_1st", "1106x999") not in values
    assert values[("confirmed", "map_02_2nd", "900x812")] == added.scale == 0.79


def test_scale_store_displays_estimated_client_resolution() -> None:
    app = _app_config()
    app["alignment_map_roi"] = [0, 0, 1474, 1332]
    assert scale_resolution_display(app, SavedScale("confirmed", "map_01_1st", "1106x999", 0.833)) == (
        "ROI 1106x999 / client about 1920x1080"
    )


def test_scale_store_hides_reference_reuse_when_baseline_exists(tmp_path) -> None:
    app = _app_config()
    app["alignment_map_roi"] = [0, 0, 1474, 1332]
    _write_scale_files(tmp_path)

    confirmed_path = tmp_path / "config" / "confirmed.json"
    confirmed = json.loads(confirmed_path.read_text(encoding="utf-8"))
    confirmed["layouts"]["map_01_1st"]["1474x1332"] = {"scale": 0.625}
    confirmed_path.write_text(json.dumps(confirmed), encoding="utf-8")

    records = saved_scale_records(tmp_path, app)

    assert not any(
        record.kind == "confirmed"
        and record.map_id == "map_01_1st"
        and record.resolution == "1474x1332"
        for record in records
    )


def test_scale_store_keeps_latest_record_per_map_and_client_resolution(tmp_path) -> None:
    app = _app_config()
    app["alignment_map_roi"] = [0, 0, 1474, 1332]
    _write_scale_files(tmp_path)

    confirmed_path = tmp_path / "config" / "confirmed.json"
    confirmed = json.loads(confirmed_path.read_text(encoding="utf-8"))
    confirmed["layouts"]["map_10_1st"] = {
        "1105x999": {"scale": 0.8318, "confirmed_at": "2026-08-09T02:50:54+0800"},
        "1106x999": {"scale": 0.8344, "confirmed_at": "2026-08-09T12:15:23+0800"},
        "900x812": {"scale": 0.79, "confirmed_at": "2026-08-08T12:00:00+0800"},
    }
    confirmed_path.write_text(json.dumps(confirmed), encoding="utf-8")

    map_records = [record for record in saved_scale_records(tmp_path, app) if record.map_id == "map_10_1st"]

    assert {(record.resolution, record.scale) for record in map_records} == {
        ("1106x999", 0.8344),
        ("900x812", 0.79),
    }


def test_scale_store_sorts_records_by_map_number_and_floor(tmp_path) -> None:
    app = _app_config()
    config = tmp_path / "config"
    config.mkdir()
    (config / "baseline.json").write_text(
        json.dumps(
            {
                "layouts": {
                    "map_10_1st": {"scale": 0.63},
                    "map_02_2nd": {"scale": 0.62},
                    "map_02_1st": {"scale": 0.61},
                }
            }
        ),
        encoding="utf-8",
    )
    (config / "confirmed.json").write_text(json.dumps({"layouts": {}}), encoding="utf-8")

    records = saved_scale_records(tmp_path, app)

    assert [record.map_id for record in records] == ["map_02_1st", "map_02_2nd", "map_10_1st"]


def test_nightmare_scale_profile_uses_isolated_files(tmp_path) -> None:
    app = _app_config()
    app["nightmare_semantic_cv_per_layout_scale_path"] = "config/nightmare_baseline.json"
    app["nightmare_semantic_cv_confirmed_scale_path"] = "config/nightmare_confirmed.json"
    nightmare_app = scale_profile_app_config(app, "nightmare")

    saved = add_confirmed_scale(tmp_path, nightmare_app, "nightmare_14_b1", "1474x1332", 0.71)

    assert saved.map_id == "nightmare_14_b1"
    assert not (tmp_path / "config" / "confirmed.json").exists()
    data = json.loads((tmp_path / "config" / "nightmare_confirmed.json").read_text(encoding="utf-8"))
    assert data["layouts"]["nightmare_14_b1"]["1474x1332"]["scale"] == 0.71


def test_nightmare_scale_profile_requires_layout_search_ranges() -> None:
    app = _app_config()
    app["nightmare_semantic_cv_estimated_scale_ranges_path"] = "config/nightmare_ranges.json"
    app["nightmare_semantic_cv_estimated_scale_ranges_required"] = True

    nightmare_app = scale_profile_app_config(app, "nightmare")
    difficulty_app = scale_profile_app_config(app, "difficulty")

    assert nightmare_app["semantic_cv_estimated_scale_ranges_path"] == "config/nightmare_ranges.json"
    assert nightmare_app["semantic_cv_estimated_scale_ranges_required"] is True
    assert nightmare_app["semantic_cv_unconfigured_base_scale_min"] == 0.8
    assert nightmare_app["semantic_cv_unconfigured_base_scale_max"] == 1.6
    assert "semantic_cv_estimated_scale_ranges_required" not in difficulty_app


def test_nightmare_scale_records_sort_by_layout_then_floor(tmp_path) -> None:
    app = _app_config()
    app["nightmare_semantic_cv_per_layout_scale_path"] = "config/nightmare_baseline.json"
    app["nightmare_semantic_cv_confirmed_scale_path"] = "config/nightmare_confirmed.json"
    nightmare_app = scale_profile_app_config(app, "nightmare")
    config = tmp_path / "config"
    config.mkdir()
    (config / "nightmare_baseline.json").write_text(
        json.dumps(
            {
                "layouts": {
                    "nightmare_10_2nd": {"scale": 0.73},
                    "nightmare_02_2nd": {"scale": 0.72},
                    "nightmare_02_b1": {"scale": 0.70},
                    "nightmare_02_1st": {"scale": 0.71},
                }
            }
        ),
        encoding="utf-8",
    )

    records = saved_scale_records(tmp_path, nightmare_app)

    assert [record.map_id for record in records] == [
        "nightmare_02_b1",
        "nightmare_02_1st",
        "nightmare_02_2nd",
        "nightmare_10_2nd",
    ]


def test_difficulty_scale_profile_keeps_existing_paths() -> None:
    app = _app_config()

    difficulty_app = scale_profile_app_config(app, "difficulty")

    assert difficulty_app["semantic_cv_per_layout_scale_path"] == "config/baseline.json"
    assert difficulty_app["semantic_cv_confirmed_scale_path"] == "config/confirmed.json"
