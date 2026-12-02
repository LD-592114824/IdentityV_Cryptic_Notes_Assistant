"""Explicit release acceptance command; does not capture desktop pixels."""
from pathlib import Path
import json
import os
import sys
import traceback
from .distribution import atomic_json, install_root, runtime_root


def run(report_path):
    report = {"frozen": bool(getattr(sys, "frozen", False)), "success": False,
              "executable": sys.executable, "runtime_root": str(runtime_root())}
    try:
        import cv2
        import numpy as np
        import mss
        from .cnn_classifier import OpenCVDNNClassifier
        from .config import load_project_config
        from .gui import GameMapIdentifierGUI
        from .recognition_profiles import get_recognition_profile
        from types import SimpleNamespace
        config = load_project_config(root_dir=runtime_root())
        report["models"] = {}
        for name in ("map_cnn", "nightmare_map_cnn"):
            root = install_root() / "models"
            info = json.loads((root / f"{name}_info.json").read_text(encoding="utf-8"))
            width, height = info["image_size"]
            model = OpenCVDNNClassifier(root / f"{name}.onnx", root / f"{name}_info.json")
            prediction = model.predict_proba(np.zeros((height, width, 3), dtype=np.uint8))
            assert len(prediction) == len(info["labels"])
            assert all(np.isfinite(score) for _, score in prediction)
            assert abs(sum(score for _, score in prediction) - 1) < 0.001
            report["models"][name] = {"labels": len(prediction), "prediction_valid": True}
            # Verify the frozen GUI keeps every model-backed runtime class,
            # using the same config/resources that the installed app reads.
            gui = object.__new__(GameMapIdentifierGUI)
            gui.project_config = config
            gui.recognition_profile = get_recognition_profile("nightmare" if name == "nightmare_map_cnn" else "difficulty")
            gui.cnn_classifier = model
            gui.sample_db = SimpleNamespace(samples=[])
            scores = gui._normalize_cnn_scores(dict(prediction))
            summary = gui._summary_from_cnn(np.zeros((height, width, 3), dtype=np.uint8), scores)
            projected = {item.map_id for item in summary.results}
            assert projected == set(scores), f"GUI dropped model classes: {sorted(set(scores) - projected)}"
            assert summary.best.map_id == max(scores, key=scores.get)
            report["models"][name].update(gui_projection_valid=True, gui_classes=len(projected))
        with mss.mss() as screen:
            report["monitor_count"] = len(screen.monitors) - 1
        from .phosphorosis_joint import JointMatcher, JointSession
        from .user_package_policy import USER_PACKAGE_DEFAULTS
        from .utils import imread_unicode
        report['user_policy'] = {k:config.app.get(k) for k in USER_PACKAGE_DEFAULTS}
        assert all(config.app.get(k) == v for k,v in USER_PACKAGE_DEFAULTS.items())
        report['phosphorosis'] = {}
        for difficulty in ('difficulty', 'nightmare'):
            matcher = JointMatcher(runtime_root(), difficulty, app=config.app)
            floor = matcher.catalog.floor('10', -1)
            matcher.shared.template(floor)
            status = matcher.shared.template_cache_status[floor.key]
            assert status == 'bundled_disk_hit', status
            report['phosphorosis'][difficulty] = dict(maps=len(matcher.catalog.map_ids), cache=status)
            replay = os.environ.get('IVM_RELEASE_PHOSPHOROSIS_ROI', '')
            if replay and difficulty == 'difficulty':
                image = imread_unicode(Path(replay))
                from .phosphorosis_floor import read_floor_tabs
                reading = read_floor_tabs(image)
                x,y,w,h = reading.excluded_rect
                image[y:y+h,x:x+w] = 0
                result = matcher.match(image, floor_hint=reading.game_floor, game_view=True)
                assert [c.template.map_id for c in result.candidates[:2]] == ['10','14']
                assert result.candidates[0].score == result.candidates[1].score > .95
                session = JointSession()
                session.accept(session.generation, result)
                assert session.locked_map is None
                assert all(s.startswith('bundled_') for s in matcher.shared.template_cache_status.values())
                report['phosphorosis'][difficulty].update(score=result.candidates[0].score,
                    manual_lock=True, matches=len(matcher.last_details['shared_results']))
        from .route_reconstruction import MODES, template_catalog, read_image, reconstruct
        from .phosphorosis_routes import available_sources, missing_route_maps
        from .phosphorosis_templates import load_catalog
        # Qt is verified in its normal isolated GUI process (ICU differs from OpenCV).
        report['route_workshop']={}
        for mode in MODES:
            templates=template_catalog(runtime_root(),mode)
            assert templates, mode
            path=next(iter(templates.values()));clean=read_image(path)
            # Exercise the frozen OpenCV feature backend used by pairing.
            points,descriptors=cv2.SIFT_create(nfeatures=100).detectAndCompute(cv2.cvtColor(clean,cv2.COLOR_BGR2GRAY),None)
            assert descriptors is not None
            report['route_workshop'][mode]=dict(templates=len(templates),sift=True)
        report['display_routes']={}
        for difficulty in ('difficulty','nightmare'):
            catalog=load_catalog(runtime_root(),difficulty)
            sources=available_sources(runtime_root(),catalog)
            assert sources==['clean_template','lianghapi','zhanshi']
            report['display_routes'][difficulty]=dict(sources=sources,missing=missing_route_maps(runtime_root(),catalog))
        from .presentation.qt import theme
        assert (theme.ASSETS/'dialogs/warning.svg').is_file()
        # The new workshop modules must survive freezing and keep all edits in
        # template coordinates. This explicit acceptance run writes only to its
        # report directory, never to the user's saved route library.
        from .route_editor import from_builtin, load_draft
        from .sheet_floor_navigation import SheetContext, SheetFloorNavigator
        from .hotkey_text import capture, render
        from uuid import uuid4
        editor = from_builtin(runtime_root(), 'phosphorosis-nightmare', '09', '-2', 'lianghapi')
        w,h=editor.size
        editor.add('text',[(w*.4,h*.4)],text='出口\nExit',font_size=24)
        editor.add('path',[(w*.3,h*.3),(w*.4,h*.3)],width=6)
        work=Path(report_path).resolve().parent/('editor_smoke_'+uuid4().hex)
        editor.save_draft(work/'draft')
        restored=load_draft(runtime_root(),work/'draft')
        assert np.array_equal(editor.render(),restored.render())
        bundle=restored.export(work/'export')
        assert Path(bundle['job']['output'],'rebuilt.png').is_file()
        for name in ('select','pen','polyline','arrow','erase','marker','text','pan','delete','lock'):
            assert (theme.ASSETS/'editor'/(name+'.svg')).is_file(),name
        nav=SheetFloorNavigator();pixels=np.zeros((20,20,3),np.uint8)
        nav.sync(SheetContext('phosphorosis','nightmare','09','-1',1,1),pixels,lambda _:pixels+1)
        assert nav.next() and nav.view().floor=='-2' and nav.context.actual_floor=='-1'
        assert render(capture('地图 01 · 按G定位',{'observe':'G'}),{'observe':'L'})=='地图 01 · 按L定位'
        report['approved_workshop_ui']=dict(editor_draft_export=True,assets=True,floor_browsing=True,hotkey_text=True)
        report["success"] = True
    except Exception:
        report["error"] = traceback.format_exc()
    atomic_json(Path(report_path), report)
    return 0 if report["success"] else 1
