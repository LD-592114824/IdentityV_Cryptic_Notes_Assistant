"""Exercise deployed route loading, calibrated mapping, and exact floor crops."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.config import load_project_config
from src.gui import GameMapIdentifierGUI, imread_unicode, resolve_floor_template_path
from src.recognition_profiles import NIGHTMARE_PROFILE

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = (
    ("lianghapi", "fast", "nightmare_route_maps_lianghapi_rebuilt"),
    ("zhanshi", "fast", "nightmare_route_maps_zhanshi_rebuilt"),
    ("zhanshi", "full_coffin", "nightmare_route_maps_zhanshi_full_coffin_rebuilt"),
)
# Old layout 27 and its routes were retired on 2026-10-29.
MAP_IDS = [f"nightmare_{number}_{floor}" for number in range(14, 27) for floor in ("b1", "1st", "2nd")]


def runtime(version="lianghapi", variant="fast"):
    gui = object.__new__(GameMapIdentifierGUI)
    gui.project_config = load_project_config(root_dir=ROOT)
    gui.recognition_profile = NIGHTMARE_PROFILE
    gui._semantic_cv_affine_cache = {}
    gui.project_config.app["nightmare_route_map_version"] = version
    gui.project_config.app["nightmare_zhanshi_route_variant"] = variant
    return gui


@pytest.mark.parametrize("version,variant,directory", VERSIONS)
@pytest.mark.parametrize("map_id", MAP_IDS)
def test_deployed_routes_load_and_map_observed_points(version, variant, directory, map_id):
    gui = runtime(version, variant)
    record = gui._nightmare_route_affine_record(map_id)
    assert record is not None and record["visual_review_approved"]
    assert "piecewise" not in record and "regions" not in record
    expected = ROOT / "assets" / directory / (map_id.split("_")[1] + ".png")
    assert gui._resolve_route_template_path(map_id).resolve() == expected.resolve()
    assert gui._resolve_route_overlay_template_path(map_id).resolve() == expected.resolve()
    route = imread_unicode(expected)
    floor = map_id.split("_")[-1]
    template = imread_unicode(resolve_floor_template_path(gui.project_config.app, map_id, floor))
    assert route is not None and template is not None
    locate_size = template.shape[1], template.shape[0]
    route_size = route.shape[1], route.shape[0]
    assert list(route_size) == record["route_size"]
    matrix = np.asarray(record["matrix"], dtype=float)
    np.testing.assert_allclose(gui._new_layout_route_affine_matrix(map_id), matrix, atol=0.0001)
    np.testing.assert_allclose(gui._template_to_route_affine(map_id=map_id, locate_size=locate_size, route_size=route_size), matrix, atol=0.0001)
    points = np.asarray(record["template_points"], dtype=float)
    observed = np.asarray(record["route_points"], dtype=float)
    assert points.shape == observed.shape == (28, 2)
    predicted = np.c_[points, np.ones(len(points))] @ matrix.T
    assert np.max(np.linalg.norm(predicted - observed, axis=1)) < 1.5
    actual = [gui._map_clean_template_point_to_route(tuple(point), map_id=map_id, locate_size=locate_size, route_size=route_size) for point in points]
    np.testing.assert_allclose(actual, predicted, atol=0.001, rtol=0)


@pytest.mark.parametrize("map_id", MAP_IDS)
def test_lianghapi_single_is_exact_crop_and_keeps_marker_coordinates(map_id):
    gui = runtime()
    record = gui._nightmare_route_affine_record(map_id)
    combined = imread_unicode(ROOT / record["route_image"])
    single = imread_unicode(ROOT / record["single_floor_image"])
    x, y, width, height = record["single_floor_crop_rect"]
    assert np.array_equal(single, combined[y:y + height, x:x + width])
    assert np.array_equal(single, gui._nightmare_lianghapi_single_floor_image(combined, map_id))
    full_matrix = np.asarray(record["matrix"], dtype=float)
    single_matrix = np.asarray(record["single_floor_matrix"], dtype=float)
    expected_matrix = full_matrix.copy()
    expected_matrix[:, 2] -= [x, y]
    np.testing.assert_allclose(single_matrix, expected_matrix, atol=1e-10)
    points = np.asarray(record["template_points"], dtype=float)
    single_points = np.c_[points, np.ones(len(points))] @ single_matrix.T
    assert np.all(single_points >= [0, 0]) and np.all(single_points < [width, height])
    # The live display draws on the three-floor sheet before cropping. Exercise
    # that order, including an actual colored marker pixel in each floor.
    target = np.rint(np.r_[points[0], 1] @ full_matrix.T).astype(int)
    marked = combined.copy()
    marker_color = np.array([17, 231, 97], dtype=np.uint8)
    marked[target[1], target[0]] = marker_color
    cropped = gui._nightmare_lianghapi_single_floor_image(marked, map_id)
    assert np.array_equal(cropped[target[1] - y, target[0] - x], marker_color)


def test_earlier_layouts_keep_existing_calibration():
    backup = Path(r"D:\IVH\deployment_runs\nightmare_routes_14_27_20261002\backup\config")
    for name in ("nightmare_lianghapi_route_map_affines.json", "nightmare_zhanshi_route_map_affines.json", "nightmare_zhanshi_full_coffin_route_map_affines.json"):
        before = json.loads((backup / name).read_text(encoding="utf-8-sig"))["maps"]
        after = json.loads((ROOT / "config" / name).read_text(encoding="utf-8-sig"))["maps"]
        updated = set(MAP_IDS) | {f"nightmare_{n}_{floor}" for n in (27, 28) for floor in ("b1", "1st", "2nd")}
        assert {key: value for key, value in before.items() if key not in updated} == {key: value for key, value in after.items() if key not in updated}
