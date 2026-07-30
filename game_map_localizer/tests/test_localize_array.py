from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import localize_frame
from src.color_segmenter import SegmentationResult
from src.masked_matcher import LocalizationResult
from src.template_preprocessor import ProcessedTemplate
from src.template_preprocessor import load_processed_template


def _segmentation(shape: tuple[int, int] = (8, 10)) -> SegmentationResult:
    masks = [np.full(shape, 255, dtype=np.uint8) for _ in range(7)]
    return SegmentationResult(*masks)


def _template(map_id: str = "map_01_1st") -> ProcessedTemplate:
    shape = (8, 10)
    mask = np.full(shape, 255, dtype=np.uint8)
    return ProcessedTemplate(
        map_id=map_id,
        image=np.zeros((*shape, 3), dtype=np.uint8),
        corridor_mask=mask,
        room_mask=mask,
        map_mask=mask,
        edge_mask=mask,
        yellow_door_mask=mask,
        stair_mask=mask,
        distance_transform=np.zeros(shape, dtype=np.float32),
        crop_offset=(3, 4),
        raw_path="fixture.png",
    )


def _install_pipeline_fakes(monkeypatch, result: LocalizationResult | None = None) -> None:
    segmentation = _segmentation()
    player = SimpleNamespace(center=None, markers={})
    monkeypatch.setattr(localize_frame, "extract_map_roi", lambda image, cfg: (image, (0, 0, 10, 8)))
    monkeypatch.setattr(localize_frame, "detect_player_icon", lambda roi, cfg: player)
    monkeypatch.setattr(
        localize_frame,
        "build_dynamic_ignore_mask",
        lambda roi, cfg, player_detection: np.zeros(roi.shape[:2], dtype=np.uint8),
    )
    monkeypatch.setattr(
        localize_frame,
        "build_static_ignore_mask",
        lambda shape, cfg: np.zeros(shape[:2], dtype=np.uint8),
    )
    monkeypatch.setattr(localize_frame, "segment_map", lambda roi, cfg, ignore_mask: segmentation)
    monkeypatch.setattr(localize_frame, "component_content_bbox", lambda *_args, **_kwargs: (0, 0, 10, 8))
    monkeypatch.setattr(
        localize_frame,
        "match_single_frame",
        lambda **_kwargs: result
        or LocalizationResult(
            map_id="map_01_1st",
            best_position=(12, 14),
            best_scale=0.7,
            confidence=0.2,
            low_confidence=False,
            top_k_candidates=[],
            player_roi=None,
            player_position_in_template=None,
        ),
    )


def test_localize_array_returns_core_result_without_writing(monkeypatch, tmp_path: Path) -> None:
    _install_pipeline_fakes(monkeypatch)
    template = _template()

    payload = localize_frame.localize_array(
        {"preprocess": {}, "processed_template_dir": str(tmp_path / "templates")},
        np.zeros((8, 10, 3), dtype=np.uint8),
        "map_01_1st",
        template=template,
        save_debug=False,
        output_dir=tmp_path / "must_not_exist",
    )

    assert payload["best_position"] == (12, 14)
    assert payload["best_scale"] == 0.7
    assert payload["observation_bbox"] == [0, 0, 10, 8]
    assert payload["template_crop_offset"] == [3, 4]
    assert payload["debug_paths"] == {}
    assert not (tmp_path / "must_not_exist").exists()


def test_supplied_template_is_not_loaded_again(monkeypatch, tmp_path: Path) -> None:
    _install_pipeline_fakes(monkeypatch)
    monkeypatch.setattr(
        localize_frame,
        "load_processed_template",
        lambda *_args: pytest.fail("cached template should be used"),
    )


def test_template_anchor_converts_different_screen_rois_before_matching(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _install_pipeline_fakes(monkeypatch)
    monkeypatch.setattr(
        localize_frame,
        "component_content_bbox",
        lambda *_args, **_kwargs: (50, 50, 10, 8),
    )
    seen = {}
    monkeypatch.setattr(
        localize_frame,
        "match_single_frame",
        lambda **kwargs: seen.update(kwargs)
        or LocalizationResult(
            map_id="map_01_1st",
            best_position=(30, 50),
            best_scale=0.7,
            confidence=0.2,
            low_confidence=False,
            top_k_candidates=[],
            player_roi=None,
            player_position_in_template=None,
        ),
    )

    payload = localize_frame.localize_array(
        {"preprocess": {}, "processed_template_dir": str(tmp_path)},
        np.zeros((100, 100, 3), dtype=np.uint8),
        "map_01_1st",
        template=_template(),
        search_anchor={
            "template_from_screen": [[0.7, 0.0, -589.0], [0.0, 0.7, -147.0]],
            "screen_origin": [850, 250],
            "position_radius": 50,
        },
    )

    # New ROI origin (850, 250) plus bbox (50, 50) reaches the same absolute
    # screen point (900, 300) as the original anchor capture.
    # The runtime template crop offset (3, 4) is also applied at reuse time,
    # rather than assuming the original anchor's crop offset (11, 13).
    assert payload["search_anchor_position"] == [38.0, 59.0]
    assert seen["search_window"] == (-12, 9, 101, 101)

    localize_frame.localize_array(
        {"preprocess": {}, "processed_template_dir": str(tmp_path)},
        np.zeros((8, 10, 3), dtype=np.uint8),
        "map_01_1st",
        template=_template(),
    )


def test_realtime_mode_can_skip_expensive_dynamic_icon_detection(monkeypatch, tmp_path: Path) -> None:
    _install_pipeline_fakes(monkeypatch)
    monkeypatch.setattr(
        localize_frame,
        "detect_player_icon",
        lambda *_args, **_kwargs: pytest.fail("player detector should be skipped"),
    )
    monkeypatch.setattr(
        localize_frame,
        "build_dynamic_ignore_mask",
        lambda *_args, **_kwargs: pytest.fail("dynamic ignore should be skipped"),
    )

    payload = localize_frame.localize_array(
        {
            "preprocess": {},
            "processed_template_dir": str(tmp_path),
            "realtime_skip_dynamic_ignore": True,
        },
        np.zeros((8, 10, 3), dtype=np.uint8),
        "map_01_1st",
        template=_template(),
    )

    assert payload["players"] == []


def test_localize_array_writes_debug_only_when_requested(monkeypatch, tmp_path: Path) -> None:
    _install_pipeline_fakes(monkeypatch)
    monkeypatch.setattr(localize_frame, "save_debug_images", lambda out_dir, **_kwargs: {"roi": str(out_dir / "roi.png")})

    payload = localize_frame.localize_array(
        {"preprocess": {}, "processed_template_dir": str(tmp_path)},
        np.zeros((8, 10, 3), dtype=np.uint8),
        "map_01_1st",
        template=_template(),
        save_debug=True,
        output_dir=tmp_path / "debug",
    )

    assert (tmp_path / "debug" / "result.json").exists()
    assert payload["debug_paths"]["roi"].endswith("roi.png")


def test_localize_image_keeps_file_wrapper_behavior(monkeypatch, tmp_path: Path) -> None:
    screenshot = np.zeros((8, 10, 3), dtype=np.uint8)
    monkeypatch.setattr(localize_frame, "project_root", lambda: tmp_path)
    monkeypatch.setattr(localize_frame, "load_yaml", lambda _path: {"output_dir": "outputs"})
    monkeypatch.setattr(localize_frame, "imread_unicode", lambda _path: screenshot)
    calls = []
    monkeypatch.setattr(
        localize_frame,
        "localize_array",
        lambda cfg, image, map_id, **kwargs: calls.append((cfg, image, map_id, kwargs)) or {"ok": True},
    )

    payload = localize_frame.localize_image("config.yaml", "frame.png", "map_01_1st", emit_console=False)

    assert payload == {"ok": True}
    assert calls[0][1] is screenshot
    assert calls[0][2] == "map_01_1st"
    assert calls[0][3]["save_debug"] is True
    assert calls[0][3]["output_dir"].parent == tmp_path / "outputs"


@pytest.mark.parametrize(
    ("cfg", "image", "map_id"),
    [
        ({}, None, "map_01_1st"),
        ({}, np.zeros((0, 0, 3), dtype=np.uint8), "map_01_1st"),
        ([], np.zeros((8, 10, 3), dtype=np.uint8), "map_01_1st"),
        ({}, np.zeros((8, 10, 3), dtype=np.uint8), ""),
    ],
)
def test_localize_array_rejects_invalid_inputs(cfg, image, map_id) -> None:
    with pytest.raises((TypeError, ValueError)):
        localize_frame.localize_array(cfg, image, map_id)


def test_legacy_processed_template_without_stair_mask_is_supported(tmp_path: Path) -> None:
    import cv2
    import json

    target = tmp_path / "map_legacy"
    target.mkdir()
    color = np.zeros((4, 5, 3), dtype=np.uint8)
    mask = np.full((4, 5), 255, dtype=np.uint8)
    for name, image in {
        "image.png": color,
        "corridor_mask.png": mask,
        "room_mask.png": mask,
        "map_mask.png": mask,
        "edge_mask.png": mask,
        "yellow_door_mask.png": mask,
    }.items():
        assert cv2.imwrite(str(target / name), image)
    np.save(target / "distance_transform.npy", np.zeros((4, 5), dtype=np.float32))
    (target / "meta.json").write_text(
        json.dumps({"map_id": "map_legacy", "crop_offset": [0, 0]}),
        encoding="utf-8",
    )

    template = load_processed_template(tmp_path, "map_legacy")

    assert template.stair_mask.shape == (4, 5)
    assert np.count_nonzero(template.stair_mask) == 0
