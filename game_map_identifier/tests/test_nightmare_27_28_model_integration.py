"""Cover model output -> HUD -> actual manual layout confirmation."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.config import load_project_config
from src.cnn_recognition import CNNRecognitionService
from src.gui import GameMapIdentifierGUI,load_entry_template
from src.nightmare_layout_catalog import NIGHTMARE_STRUCTURE_LABELS,NIGHTMARE_AMBIGUOUS_STRUCTURES
from src.recognition_profiles import NIGHTMARE_PROFILE
from src.ui_adapter.hud_adapter import QtHUDAdapter

ROOT=Path(__file__).resolve().parents[1]

def harness():
    gui=object.__new__(GameMapIdentifierGUI)
    gui.project_config=load_project_config(root_dir=ROOT)
    gui.recognition_profile=NIGHTMARE_PROFILE
    info=json.loads((ROOT/'models/nightmare_map_cnn_info.json').read_text(encoding='utf-8'))
    gui.cnn_classifier=SimpleNamespace(info=SimpleNamespace(labels=info['labels']))
    gui.sample_db=SimpleNamespace(samples=[])
    gui._ambiguous_map_groups={'nightmare_17_18_21_27':NIGHTMARE_AMBIGUOUS_STRUCTURES}
    gui._ambiguous_map_ids=NIGHTMARE_AMBIGUOUS_STRUCTURES
    gui._side_door_layout_variants=gui._load_side_door_layout_variants()
    gui._hotkeys=gui.project_config.app['hotkeys']
    gui.result_var=SimpleNamespace(set=lambda _:None)
    gui.status_var=SimpleNamespace(set=lambda _:None)
    gui._lock_main_recognition_preview=lambda:None
    gui._record_confirmed_window_capture_profile=lambda:None
    gui._is_global_key_down=lambda _:False
    gui._show_active_route_layout=lambda:None
    gui._schedule_route_overlay_warmup=lambda:None
    gui._recognition_confirm_pending=True
    return gui


@pytest.mark.parametrize('label',['nightmare_27','nightmare_28'])
def test_real_runtime_model_predictions_survive_gui_candidate_projection(label):
    gui=harness();service=CNNRecognitionService(ROOT,NIGHTMARE_PROFILE)
    image=load_entry_template(gui.project_config.app,label)
    probabilities=dict(service.classifier.predict_proba(image))
    scores=gui._normalize_cnn_scores(probabilities)
    summary=gui._summary_from_cnn(image,scores)
    assert len(summary.results)==26
    assert summary.best.map_id==label
    assert 0<scores[label]<=1
    assert summary.best.cnn_score==scores[label]
    assert summary.best.map_name==f'噩梦模式布局 {label[-2:]}'
    assert {r.map_id for r in summary.results}==set(NIGHTMARE_STRUCTURE_LABELS)


def test_family_is_symmetric_and_28_keeps_its_independent_confirmation():
    gui=harness()
    assert NIGHTMARE_AMBIGUOUS_STRUCTURES==('nightmare_17','nightmare_18','nightmare_21','nightmare_27')
    for label in NIGHTMARE_AMBIGUOUS_STRUCTURES:
        summary=SimpleNamespace(best=SimpleNamespace(map_id=label))
        assert gui._ambiguous_map_ids_for_summary(summary)==NIGHTMARE_AMBIGUOUS_STRUCTURES
        assert gui._is_ambiguous_family_present(summary)
    assert gui._ambiguous_map_ids_for_summary(SimpleNamespace(best=SimpleNamespace(map_id='nightmare_28')))==()


@pytest.mark.parametrize('label',['nightmare_27','nightmare_28'])
def test_new_model_classes_remain_in_summary_without_collection_metadata(tmp_path,label):
    gui=harness()
    gui.project_config=SimpleNamespace(root_dir=tmp_path,app={},maps={})
    raw={item:.001 for item in gui.cnn_classifier.info.labels};raw[label]=.981
    scores=gui._normalize_cnn_scores(raw)
    summary=gui._summary_from_cnn(np.zeros((128,192,3),np.uint8),scores)
    assert len(summary.results)==26
    assert summary.best.map_id==label and summary.best.cnn_score==.981
    assert summary.is_reliable


@pytest.fixture
def qapp():
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize('selected_label',NIGHTMARE_AMBIGUOUS_STRUCTURES)
def test_real_confirmation_image_click_locks_each_of_the_four_maps(qapp,selected_label):
    from PySide6.QtCore import Qt,QPoint
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QPushButton
    from src.presentation.qt.hud_window import HUDHost
    gui=harness();queue=[]
    owner=SimpleNamespace(project_config=gui.project_config,winfo_screenwidth=lambda:1920,
                          winfo_screenheight=lambda:1080,after_idle=queue.append)
    gui.cheatsheet=QtHUDAdapter(owner,gui.project_config)
    scores={r:.001 for r in NIGHTMARE_STRUCTURE_LABELS};scores['nightmare_17']=.95
    gui.last_cnn_scores=scores
    image=load_entry_template(gui.project_config.app,'nightmare_17')
    gui.last_summary=gui._summary_from_cnn(image,scores)
    gui._show_map_confirmation(gui.last_summary)
    assert gui._manual_map_select_active
    state=gui.cheatsheet.state
    assert len(state.choices)==4 and state.choices_image is not None
    commands=SimpleNamespace(hud_action=gui.cheatsheet.invoke,hud_collapse=lambda *_:None,hud_position=lambda *_:None)
    hud=HUDHost(commands)
    try:
        hud.set_state(state);qapp.processEvents();hud.place_controls();qapp.processEvents()
        choices=[item for item in hud.controls if item[2] is not None]
        assert len(choices)==4
        slot=NIGHTMARE_AMBIGUOUS_STRUCTURES.index(selected_label)
        window=choices[slot][0];button=window.findChild(QPushButton)
        assert button.geometry()==window.rect()
        button.clearFocus()
        alpha=button.grab().toImage().pixelColor(button.width()//2,button.height()//2).alpha()
        assert 0<alpha<=2
        QTest.mouseClick(button,Qt.MouseButton.LeftButton,pos=QPoint(button.width()//2,max(3,button.height()//5)))
        assert len(queue)==1;queue.pop()()
        assert gui.last_summary.best.map_id==selected_label
        assert gui._side_door_structure_confirmed
        assert gui._confirmed_alignment_map_id==f'{selected_label}_2nd'
        assert not gui._manual_map_select_active
        assert not gui._recognition_confirm_pending
    finally: hud.close()


def test_new_samples_and_selected_examples_are_known_by_developer_selector():
    from src.entry_example_selection import EntryExampleSelectionStore
    from src.nightmare_layout_catalog import nightmare_structure_label
    store=EntryExampleSelectionStore(root=ROOT,labels=NIGHTMARE_STRUCTURE_LABELS,
        sample_manifest_path=ROOT/'config/nightmare_screenshot_samples.json',
        output_dir=ROOT/'assets/entry_templates/nightmare',
        selection_lock_path=ROOT/'config/nightmare_entry_examples.lock.json',
        label_normalizer=nightmare_structure_label)
    assert len(store.samples_by_label['nightmare_27'])==614
    assert len(store.samples_by_label['nightmare_28'])==429
    for label in ('nightmare_27','nightmare_28'):
        assert store.selected_candidate(label) is not None
        assert not store.is_label_locked(label)
