import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.cnn_recognition import CNNRecognitionService
from src.entry_example_selection import EntryExampleSelectionStore
from src.gui import GameMapIdentifierGUI, resolve_entry_template_path, resolve_floor_template_path
from src.nightmare_layout_catalog import NIGHTMARE_STRUCTURE_LABELS, nightmare_runtime_label, nightmare_structure_label
from src.recognition_profiles import NIGHTMARE_PROFILE
from src.config import load_project_config

ROOT = Path(__file__).resolve().parents[1]


def test_model_collection_labels_become_runtime_structures_without_new_variant_classes():
    service = object.__new__(CNNRecognitionService)
    service.profile = NIGHTMARE_PROFILE
    service.classifier = SimpleNamespace(predict_proba=lambda _image: [("nightmare_custom_02", 0.8), ("nightmare_21", 0.2)])
    assert service.predict_proba(np.zeros((2, 2, 3), np.uint8)) == [("nightmare_23", 0.8), ("nightmare_21", 0.2)]
    assert len(NIGHTMARE_STRUCTURE_LABELS) == 26
    info = json.loads((ROOT / "models/nightmare_map_cnn_info.json").read_text(encoding="utf-8"))
    assert tuple(nightmare_runtime_label(label) for label in info["labels"]) == NIGHTMARE_STRUCTURE_LABELS


def test_variant_groups_are_symmetric_and_27_is_not_a_variant():
    project = load_project_config(root_dir=ROOT)
    harness = SimpleNamespace(project_config=project)
    variants = GameMapIdentifierGUI._load_side_door_layout_variants(harness)
    assert variants["nightmare_23"] == variants["nightmare_25"] == ("nightmare_23", "nightmare_25")
    assert variants["nightmare_21"] == variants["nightmare_26"] == ("nightmare_21", "nightmare_26")
    assert "nightmare_27" not in variants
    assert variants["map_02"] == ("map_02", "map_27")


def test_clean_templates_and_preprocessed_active_floors_exist():
    project = load_project_config(root_dir=ROOT)
    for number in range(22, 29):
        for floor in ("b1", "1st", "2nd"):
            map_id = f"nightmare_{number}_{floor}"
            assert resolve_floor_template_path(project.app, map_id, floor).is_file()
            processed = ROOT.parent / "game_map_localizer/templates_processed" / map_id
            assert all((processed / name).is_file() for name in ("image.png", "corridor_mask.png", "room_mask.png", "edge_mask.png", "distance_transform.npy", "meta.json"))


def test_new_layouts_support_reviewed_routes_and_clean_template_selection():
    project = load_project_config(root_dir=ROOT)
    harness = object.__new__(GameMapIdentifierGUI)
    harness.project_config = project
    harness.recognition_profile = NIGHTMARE_PROFILE
    for version in ("lianghapi", "zhanshi", "clean_template"):
        project.app["nightmare_route_map_version"] = version
        # The original 27 was retired; new 27/28 are staged clean templates.
        for number in range(22, 27):
            for floor in ("b1", "1st", "2nd"):
                map_id = f"nightmare_{number}_{floor}"
                path = harness._resolve_route_template_path(map_id)
                record = harness._nightmare_route_affine_record(map_id)
                if version == "clean_template":
                    assert path == resolve_floor_template_path(project.app, map_id, floor)
                    assert record is None
                    # The overlay still has its reviewed route and matrix.
                    assert harness._route_overlay_affine_record(map_id) is not None
                else:
                    assert record is not None and record["visual_review_approved"]
                    assert path.resolve() == (ROOT / record["route_image"]).resolve()
                    assert path.suffix == ".png" and path.is_file()
                    np.testing.assert_allclose(harness._new_layout_route_affine_matrix(map_id), record["matrix"], atol=0.0001)


def test_new_entry_examples_and_selection_samples_are_available():
    project = load_project_config(root_dir=ROOT)
    store = EntryExampleSelectionStore(root=ROOT, labels=NIGHTMARE_STRUCTURE_LABELS, sample_manifest_path=ROOT / "config/nightmare_screenshot_samples.json", output_dir=ROOT / "assets/entry_templates/nightmare", selection_lock_path=ROOT / "config/nightmare_entry_examples.lock.json", label_normalizer=nightmare_structure_label)
    assert [len(store.samples_by_label[f"nightmare_{n}"]) for n in (22, 23, 24)] == [481, 444, 393]
    for number in (22, 23, 24):
        assert store.selected_candidate(f"nightmare_{number}") is not None
        assert not store.is_label_locked(f"nightmare_{number}")
    assert resolve_entry_template_path(project.app, "nightmare_25") == resolve_entry_template_path(project.app, "nightmare_23")
    assert resolve_entry_template_path(project.app, "nightmare_26") == resolve_entry_template_path(project.app, "nightmare_21")
    assert resolve_entry_template_path(project.app, "nightmare_27").is_file()
    assert resolve_entry_template_path(project.app, "nightmare_28").is_file()


def test_precise_calibration_reads_real_samples_and_marks_shared_provenance():
    from tools.launch_manual_point_calibration import _build_candidates
    candidates = _build_candidates()
    new = [item for item in candidates if item.sample_origin]
    counts = Counter(item.layout for item in new)
    assert counts == {"nightmare_22": 481, "nightmare_23": 444, "nightmare_24": 393, "nightmare_25": 444, "nightmare_26": 469}
    assert all(item.floor == "2nd" and item.roi_path.is_file() for item in new)
    assert all("共享" in item.sample_origin for item in new if item.layout in {"nightmare_25", "nightmare_26"})
    assert not any(item.layout == "nightmare_27" for item in new)
