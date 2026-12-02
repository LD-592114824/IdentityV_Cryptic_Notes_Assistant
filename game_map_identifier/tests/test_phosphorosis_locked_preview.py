"""Confirmed-map low-quality previews; unconfirmed missing anchors cannot search."""
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import json

import cv2
import numpy as np
import pytest

from src.phosphorosis_joint import JointMatcher, JointSession
from src.phosphorosis_floor import read_floor_tabs
from src.phosphorosis_runtime import JointController
from src.utils import imread_unicode

ROOT=Path(__file__).resolve().parents[1]


def stub_localizer(monkeypatch, *, scores=(.12,.31,.21,.19), confidence=.01):
    engine=JointMatcher(ROOT,'nightmare')
    engine.catalog.floors=tuple(t for t in engine.catalog.floors if t.map_id=='12')
    monkeypatch.setattr(engine.shared,'template',lambda _:SimpleNamespace(crop_offset=(0,0)))
    calls=[]
    def locate(config_path,image_path,map_id,**kwargs):
        calls.append(map_id)
        mask=np.full((40,50),255,np.uint8)
        kwargs['observation_callback'](SimpleNamespace(room_mask=mask,corridor_mask=mask,
            map_mask=mask,edge_mask=mask),(10,20,50,40))
        score=scores[int(map_id[-1])-1]
        return dict(best_position=[20,30],best_scale=1.49,confidence=confidence,
            top_k_candidates=[dict(score=score),dict(score=score-.01)],
            observation_bbox=[10,20,50,40])
    monkeypatch.setattr(engine.shared.localizer,'localize_image',locate)
    return engine,calls


@pytest.mark.parametrize('scores,expected',[( (.12,.31,.21,.19), 'low_score'),
                                           ((.8,.92,.84,.83), 'ambiguous_candidates')])
def test_locked_displays_highest_score_even_when_quality_gate_rejects(monkeypatch,scores,expected):
    engine,calls=stub_localizer(monkeypatch,scores=scores)
    result=engine.match(np.zeros((120,160,3),np.uint8),locked_map='12',game_view=True)
    assert not result.reason and result.warning
    assert result.candidates[0].template.game_floor==-2
    assert result.candidates[0].score==max(scores)
    assert engine.last_details['alignment_rejection']==expected
    assert len(calls)==4 and all('/12/' in c for c in calls)
    session=JointSession();session.locked_map='12'
    assert session.accept(session.generation,result) and session.best is result.candidates[0]


def test_unconfirmed_without_floor_and_anchor_never_attempts_alignment(monkeypatch):
    engine,calls=stub_localizer(monkeypatch)
    result=engine.match(np.zeros((120,160,3),np.uint8),game_view=True)
    assert result.reason and not result.candidates and not result.warning
    assert not calls


@pytest.mark.parametrize('invalid',['no_candidate','nonfinite'])
def test_lock_does_not_invent_missing_or_invalid_placement(monkeypatch,invalid):
    engine,_=stub_localizer(monkeypatch)
    original=engine.shared.localizer.localize_image
    def locate(*args,**kwargs):
        result=original(*args,**kwargs)
        if invalid=='no_candidate':
            result.update(best_position=None,top_k_candidates=[])
        else:
            result['best_position']=[float('nan'),30]
        return result
    monkeypatch.setattr(engine.shared.localizer,'localize_image',locate)
    result=engine.match(np.zeros((120,160,3),np.uint8),locked_map='12',game_view=True)
    assert result.reason and not result.candidates and not result.warning


def test_real_locked_low_quality_worker_renders_hud_overlay_and_new_round(tmp_path):
    from test_phosphorosis_joint import backend
    b=backend()
    b.project_config=SimpleNamespace(root_dir=tmp_path,app={'semantic_cv_development_roi_capture_enabled':True})
    joint=JointController(b)
    joint.difficulty='nightmare'
    engine=JointMatcher(ROOT,'nightmare')
    joint._engines['nightmare']=engine
    joint.catalog=engine.catalog
    joint.session.locked_map='12'
    # This capture has no confirmed identity; locking 12 deliberately exercises
    # a real low-quality localization. It is not used as a map-label assertion.
    image=imread_unicode(ROOT/'tests/fixtures/phosphorosis_observations/wide_entry_b1.png')
    joint.floor_reading=read_floor_tabs(image)
    joint.screen_roi=(830,41,image.shape[1],image.shape[0])
    joint.map_open=True
    joint.busy=True
    joint._start_worker(joint.session.generation,image,Event())
    payload=joint._queue.get(timeout=30)
    assert payload[3] is None
    assert payload[1].warning and not payload[1].reason
    joint._queue.put(payload);joint.drain()
    assert joint.phase=='confirmed' and joint.session.locked_map=='12'
    assert b.overlay_images and b.cheatsheet.state.image is not None
    assert '定位可信度较低' in joint.message
    assert b.cheatsheet.state.actions[0][1].startswith('新的一局')
    assert joint.hud_image is not None
    joint.close()
    capture=next(tmp_path.glob('assets/debug/semantic_cv_location/phosphorosis/*'))
    record=json.loads((capture/'result.json').read_text(encoding='utf-8'))
    assert record['warning'] and record['candidates'] and not record['reason']
