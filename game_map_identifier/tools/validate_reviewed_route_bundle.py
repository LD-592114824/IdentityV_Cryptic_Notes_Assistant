"""Validate installed reviewed geometry and the GUI code embedded in its EXE."""
from pathlib import Path
import hashlib
import json
import types
import os

import numpy as np

from PyInstaller.archive.readers import CArchiveReader
from src.config import load_project_config
from src import gui as gui_module
from src.gui import GameMapIdentifierGUI, imread_unicode, resolve_floor_template_path
from src.recognition_profiles import NIGHTMARE_PROFILE

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "lianghapi": "nightmare_lianghapi_route_map_affines.json",
    "zhanshi_fast": "nightmare_zhanshi_route_map_affines.json",
    "zhanshi_full": "nightmare_zhanshi_full_coffin_route_map_affines.json",
}


def fingerprint(code):
    constants = tuple(fingerprint(value) if isinstance(value, types.CodeType) else value for value in code.co_consts)
    return code.co_code, code.co_names, code.co_varnames, constants


def code_named(code, name):
    for value in code.co_consts:
        if isinstance(value, types.CodeType) and value.co_name == name:
            return value
    raise KeyError(name)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_hud_choices(application: Path):
    """Execute the HUD and action adapter extracted from the installed EXE."""
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    from PySide6.QtCore import Qt,QPoint
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication,QPushButton
    from types import SimpleNamespace
    from src.presentation.qt.hud_window import HUDHost
    app=QApplication.instance() or QApplication([])
    pyz=CArchiveReader(str(application/'GameMapIdentifier.exe')).open_embedded_archive('PYZ.pyz')
    extracted=pyz.extract('src.presentation.qt.hud_window')
    class_code=code_named(extracted,'HUDHost')
    for name in ('_add_image_control','set_state','place_controls'):
        assert fingerprint(code_named(class_code,name))==fingerprint(getattr(HUDHost,name).__code__),name
    module=types.ModuleType('src.presentation.qt._installed_hud_qa');module.__package__='src.presentation.qt'
    exec(extracted,vars(module))
    adapter_module=types.ModuleType('src.ui_adapter._installed_adapter_qa');adapter_module.__package__='src.ui_adapter'
    import sys
    sys.modules[adapter_module.__name__]=adapter_module
    exec(pyz.extract('src.ui_adapter.hud_adapter'),vars(adapter_module))
    project=SimpleNamespace(app={'cheatsheet_width':600,'cheatsheet_height':790},maps={})
    pending=[];selected=[]
    owner=SimpleNamespace(project_config=project,winfo_screenwidth=lambda:1920,winfo_screenheight=lambda:1080,after_idle=pending.append)
    adapter=adapter_module.QtHUDAdapter(owner,project)
    image=np.full((120,180,3),80,np.uint8);sheet=np.full((220,400,3),90,np.uint8)
    regions=[('nightmare_17',(0,0,190,100)),('nightmare_18',(210,0,400,100)),('nightmare_21',(0,120,190,220))]
    adapter.show_image_confirmation_with_choices(image,'choose',sheet,regions,title='confirm',yes_text='yes',no_text='no',on_yes=lambda:None,on_no=lambda:None,on_choice=selected.append)
    saved=adapter._last_content
    commands=SimpleNamespace(hud_action=adapter.invoke,hud_collapse=lambda *a:None,hud_position=lambda *a:None)
    host=module.HUDHost(commands);alphas=[]
    try:
        for index,(map_id,_rect) in enumerate(regions):
            if index:adapter.restore_content(saved)
            host.set_state(adapter.state);app.processEvents();host.place_controls();app.processEvents()
            candidates=[control for control,_slot,region in host.controls if region is not None]
            button=candidates[index].findChild(QPushButton)
            assert button.geometry()==candidates[index].rect()
            alpha=button.grab().toImage().pixelColor(button.width()//2,button.height()//2).alpha()
            assert 0<alpha<=2
            alphas.append(alpha)
            QTest.mouseClick(button,Qt.MouseButton.LeftButton,pos=QPoint(button.width()//2,max(4,button.height()//5)))
            assert len(pending)==1;pending.pop()()
            assert selected[-1]==map_id
        assert selected==['nightmare_17','nightmare_18','nightmare_21']
        return {'success':True,'executed_hud_and_adapter_from_installed_exe':True,'selected_maps':selected,
                'full_area_clicks':True,'button_center_alpha':alphas}
    finally:
        host.close();app.processEvents()


def verify_routes(application: Path, workspace: Path):
    archive = CArchiveReader(str(application / "GameMapIdentifier.exe"))
    pyz = archive.open_embedded_archive("PYZ.pyz")
    gui_code = code_named(pyz.extract("src.gui"), "GameMapIdentifierGUI")
    methods = ("_nightmare_lianghapi_single_floor_image", "_nightmare_route_affine_record", "_resolve_route_template_path",
               "_map_clean_template_point_to_route", "_template_to_route_affine", "_render_semantic_cv_route_map")
    for name in methods:
        assert fingerprint(code_named(gui_code, name)) == fingerprint(getattr(GameMapIdentifierGUI, name).__code__), name
    gui = object.__new__(GameMapIdentifierGUI)
    gui.project_config = load_project_config(root_dir=workspace)
    # Standalone source helpers otherwise resolve relative paths against this
    # verifier's source checkout; frozen project_root() uses this workspace.
    gui.project_config.app["nightmare_clean_template_dir"] = str(workspace / gui.project_config.app["nightmare_clean_template_dir"])
    gui.recognition_profile = NIGHTMARE_PROFILE
    gui._semantic_cv_affine_cache = {}
    # Invoke the crop implementation recovered from the shipped EXE, using
    # its installed images and configs; no desktop/game capture is performed.
    crop = types.FunctionType(code_named(gui_code, methods[0]), vars(gui_module))
    gui._nightmare_lianghapi_single_floor_image = types.MethodType(crop, gui)
    pairs, crops, matrices, files, residuals = 0, 0, 0, {}, []
    for version, filename in CONFIGS.items():
        gui.project_config.app["nightmare_route_map_version"] = "lianghapi" if version == "lianghapi" else "zhanshi"
        gui.project_config.app["nightmare_zhanshi_route_variant"] = "full_coffin" if version == "zhanshi_full" else "fast"
        gui._semantic_cv_affine_cache = {}
        source_records = json.loads((ROOT / "config" / filename).read_text(encoding="utf-8"))["maps"]
        for number in range(14, 28):
            for floor in ("b1", "1st", "2nd"):
                map_id = f"nightmare_{number}_{floor}"
                record = gui._nightmare_route_affine_record(map_id)
                assert record and record["visual_review_approved"]
                assert record["matrix"] == source_records[map_id]["matrix"]
                route_path = gui._resolve_route_template_path(map_id)
                assert route_path == gui._resolve_route_overlay_template_path(map_id)
                assert route_path.resolve() == (application / record["route_image"]).resolve()
                assert sha(route_path) == sha(ROOT / source_records[map_id]["route_image"])
                route = imread_unicode(route_path)
                template = imread_unicode(resolve_floor_template_path(gui.project_config.app, map_id, floor))
                assert np.array_equal(template, imread_unicode(application / record["template_image"]))
                locate_size, route_size = template.shape[1::-1], route.shape[1::-1]
                matrix = np.asarray(record["matrix"], float)
                np.testing.assert_allclose(gui._template_to_route_affine(map_id=map_id, locate_size=locate_size, route_size=route_size), matrix, atol=0.0001)
                points = np.asarray(record["template_points"], float)
                predicted = np.c_[points, np.ones(len(points))] @ matrix.T
                actual = [gui._map_clean_template_point_to_route(tuple(point), map_id=map_id, locate_size=locate_size, route_size=route_size) for point in points]
                np.testing.assert_allclose(predicted, actual, rtol=0, atol=0.001)
                residuals.extend(np.linalg.norm(predicted - np.asarray(record["route_points"]), axis=1).tolist())
                pairs += len(points)
                matrices += 1
                files[record["route_image"]] = sha(route_path)
                if version == "lianghapi":
                    x, y, width, height = record["single_floor_crop_rect"]
                    single_path = application / record["single_floor_image"]
                    single = imread_unicode(single_path)
                    assert np.array_equal(single, route[y:y + height, x:x + width])
                    assert np.array_equal(single, gui._nightmare_lianghapi_single_floor_image(route, map_id))
                    expected_matrix = matrix.copy()
                    expected_matrix[:, 2] -= [x, y]
                    np.testing.assert_allclose(expected_matrix, record["single_floor_matrix"], atol=1e-10)
                    point = np.rint(predicted[0]).astype(int)
                    marked = route.copy()
                    marked[point[1], point[0]] = [17, 231, 97]
                    actual_crop = gui._nightmare_lianghapi_single_floor_image(marked, map_id)
                    assert np.array_equal(actual_crop[point[1] - y, point[0] - x], [17, 231, 97])
                    files[record["single_floor_image"]] = sha(single_path)
                    crops += 1
    assert matrices == 126 and pairs == 3528 and crops == 42 and len(files) == 84
    assert max(residuals) < 1.5
    return {"success": True, "runtime_affines": matrices, "projected_observed_pairs": pairs,
            "lianghapi_exact_crops_and_markers": crops, "frozen_gui_methods_match_current_source": list(methods),
            "crop_method_executed_from_shipped_exe": True,
            "max_fit_pair_error_target_px": max(residuals), "installed_route_sha256": files}
