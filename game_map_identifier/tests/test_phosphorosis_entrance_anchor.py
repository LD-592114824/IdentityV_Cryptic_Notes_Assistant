"""Door prior restricts translation; it must not alter masks or identity state."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json

import cv2
import numpy as np
import pytest

from src.entrance_detection import EntranceDetection
from src.entrance_ncc import GLYPH_FILENAME
from src.phosphorosis_entrance_anchor import EntranceAnchors,search_window
from src.phosphorosis_joint import JointMatcher,JointSession,SearchCancelled
from src.phosphorosis_templates import load_catalog
from src.phosphorosis_floor import read_floor_tabs
from src.utils import imread_unicode

ROOT=Path(__file__).resolve().parents[1]

def roi(name='nightmare12_b1',scale=1):
    image=imread_unicode(ROOT/f'tests/fixtures/phosphorosis_observations/{name}.png')
    x,y,w,h=read_floor_tabs(image).excluded_rect;image[y:y+h,x:x+w]=0
    return image if scale==1 else cv2.resize(image,None,fx=scale,fy=scale)

def engine(enabled=True):
    app=json.loads((ROOT/'config/config.json').read_text(encoding='utf-8-sig'))
    return JointMatcher(ROOT,'nightmare',app={**app,'phosphorosis_entrance_anchor_enabled':enabled})

def test_anchors_cover_only_all_44_minus_one_templates_and_reject_changed_assets(tmp_path):
    anchors=EntranceAnchors(ROOT)
    floors=[f for diff in ('difficulty','nightmare') for f in load_catalog(ROOT,diff).floors]
    assert sum(anchors.template_point(f) is not None for f in floors)==44
    f=next(f for f in floors if f.game_floor==-1)
    changed=tmp_path/'changed.png';changed.write_bytes(b'different asset')
    assert anchors.template_point(replace(f,path=changed)) is None

def test_coordinate_conversion_accounts_for_both_crops_and_scale():
    # Door in ROI=(200,300); source-template=(600,800). Cropped ROI starts
    # at (80,160), processed template at (30,40); expected top-left=(391.2,551.4).
    anchor=dict(roi_point=(200,300),template_point=(600,800),radius_px=48)
    window=search_window(anchor,(80,160,300,400),(30,40),1.49)
    assert window['predicted_top_left']==pytest.approx((391.2,551.4))

@pytest.mark.parametrize('found,reason',[( [],'no_entrance'),
    ([EntranceDetection((10,10,30,30),.9),EntranceDetection((70,70,90,90),.8)],'multiple_entrances')])
def test_ambiguous_or_missing_door_never_selects_a_point(found,reason):
    a=EntranceAnchors(ROOT)
    a.detector=SimpleNamespace(detect=lambda *args,**kwargs:found)
    point,details=a.detect(np.zeros((100,100,3),np.uint8),lambda:None)
    assert point is None and details['skip_reason']==reason

def test_missing_glyph_reports_unavailable_without_crashing(tmp_path):
    a=EntranceAnchors(tmp_path)
    point,details=a.detect(np.zeros((100,100,3),np.uint8),lambda:None)
    assert point is None and details['skip_reason']=='detector_unavailable'

@pytest.mark.parametrize('scale',[1,.75,.5])
def test_real_roi_local_search_matches_global_winner_and_unchanged_masks(scale):
    image=roi(scale=scale)
    baseline=engine();fast=engine()
    # Confirmed-map path remains the original shared CV reference.
    full=baseline.match(image,locked_map='12',floor_hint=-1,game_view=True,canvas_scale=scale)
    local=fast.match(image,floor_hint=-1,game_view=True,canvas_scale=scale)
    assert not local.reason
    assert local.candidates[0].template.map_id==full.candidates[0].template.map_id=='12'
    a,b=local.candidates[0],full.candidates[0]
    assert (a.tx,a.ty,a.scale)==pytest.approx((b.tx,b.ty,b.scale),abs=.02)
    assert a.score==pytest.approx(b.score,abs=1e-5)
    assert baseline.last_preprocess.bounds==fast.last_preprocess.bounds
    for channel in ('room','corridor','edges'):
        assert np.array_equal(getattr(baseline.last_preprocess,channel),getattr(fast.last_preprocess,channel))
    details=fast.last_details
    assert details['entrance_anchor']['used'] and not details['entrance_anchor'].get('fallback')
    assert details['entrance_anchor']['detector']=='ncc'
    assert len(details['entrance_anchor']['windows'])==len(details['shared_results'])==20
    assert details['preprocess_cache']==dict(hits=19,misses=1)
    for key,result in details['shared_results'].items():
        window=details['entrance_anchor']['windows'][key]
        assert window['radius_px']==48
        if result['best_position'] is not None:
            assert max(abs(result['best_position'][i]-window['predicted_top_left'][i]) for i in range(2))<=48.5
    session=JointSession();session.accept(session.generation,local)
    assert session.locked_map is None

@pytest.mark.parametrize('floor,locked,game_view',[(-2,None,True),(-1,'12',True),(-1,None,False)])
def test_only_unconfirmed_real_minus_one_invokes_detector(monkeypatch,floor,locked,game_view):
    e=engine()
    def forbidden(*args,**kwargs):raise AssertionError('NCC is ineligible')
    monkeypatch.setattr(e.shared.entrance_anchors,'detect',forbidden)
    # Keep this routing test small; whole-catalog coverage is checked above.
    e.catalog=SimpleNamespace(floors=tuple(f for f in e.catalog.floors if f.map_id=='12'))
    e.match(roi(),floor_hint=floor,locked_map=locked,game_view=game_view)
    assert not e.last_details['entrance_anchor']['attempted']

def test_wrong_anchor_never_widens_or_retries(monkeypatch):
    e=engine();calls=[];searches=[]
    def wrong(*args,**kwargs):
        calls.append(True)
        return (10000,10000),dict(attempted=True,used=False)
    monkeypatch.setattr(e.shared.entrance_anchors,'detect',wrong)
    original=e.shared.localizer.localize_image
    def local_only(*args,**kwargs):
        assert kwargs['translation_anchor'] is not None
        searches.append(args[2]);return original(*args,**kwargs)
    monkeypatch.setattr(e.shared.localizer,'localize_image',local_only)
    result=e.match(roi(),floor_hint=-1,game_view=True)
    assert result.reason and not result.candidates
    assert len(calls)==1 and len(searches)==20
    assert not e.last_details['entrance_anchor']['fallback']
    assert 'entrance_local_results' not in e.last_details


def test_low_information_entry_keeps_all_tied_local_results_without_fallback(monkeypatch):
    e=engine(False)  # Obsolete config cannot disable the required anchor policy.
    original=e.shared.localizer.localize_image;calls=[]
    def local_only(*args,**kwargs):
        assert kwargs['translation_anchor'] is not None
        assert kwargs['config_data']['pre_match_window_fallback_enabled'] is False
        calls.append(args[2]);return original(*args,**kwargs)
    monkeypatch.setattr(e.shared.localizer,'localize_image',local_only)
    result=e.match(roi('entrance_unknown_b1'),floor_hint=-1,game_view=True)
    assert not result.reason and result.warning and len(result.candidates)==20
    assert len(calls)==20 and not e.last_details['entrance_anchor']['fallback']
    assert all(c.score==pytest.approx(.68851505,abs=1e-6) for c in result.candidates if int(c.template.map_id)<=15)
    assert sum(c.score==result.candidates[0].score for c in result.candidates)>1
    session=JointSession();session.accept(session.generation,result)
    assert session.best is not None and session.locked_map is None


@pytest.mark.parametrize('skip',['no_entrance','multiple_entrances','detector_unavailable'])
def test_unavailable_anchor_stops_before_cv_instead_of_searching_globally(monkeypatch,skip):
    e=engine()
    monkeypatch.setattr(e.shared.entrance_anchors,'detect',lambda *a:(None,dict(attempted=True,used=False,skip_reason=skip)))
    def forbidden(*a,**kw):raise AssertionError('Must not call CV without an anchor')
    monkeypatch.setattr(e.shared.localizer,'localize_image',forbidden)
    result=e.match(roi(),floor_hint=-1,game_view=True)
    assert result.reason and not result.candidates and not e.last_details['entrance_anchor']['fallback']


@pytest.mark.parametrize('floor',[None,-2,-3,-4])
def test_unknown_or_nonentry_floor_stops_before_any_search(monkeypatch,floor):
    e=engine()
    def forbidden(*a,**kw):raise AssertionError('Must not infer an entrance on this floor')
    monkeypatch.setattr(e.shared.entrance_anchors,'detect',forbidden)
    monkeypatch.setattr(e.shared.localizer,'localize_image',forbidden)
    result=e.match(roi(),floor_hint=floor,game_view=True)
    assert result.reason and not result.candidates


def test_templates_without_valid_annotations_are_never_globally_searched(monkeypatch):
    e=engine()
    monkeypatch.setattr(e.shared.entrance_anchors,'template_point',lambda f:None)
    def forbidden(*a,**kw):raise AssertionError('Missing template anchor cannot expand search')
    monkeypatch.setattr(e.shared.localizer,'localize_image',forbidden)
    result=e.match(roi(),floor_hint=-1,game_view=True)
    assert result.reason and len(e.last_details['entrance_anchor']['skipped_templates'])==20

def test_detector_cancellation_propagates_without_global_fallback():
    a=EntranceAnchors(ROOT)
    def cancel():raise SearchCancelled()
    with pytest.raises(SearchCancelled):a.detect(np.zeros((100,100,3),np.uint8),cancel)


def test_two_real_ncc_peaks_stop_before_any_map_search(monkeypatch):
    engine_under_test=engine()
    path=engine_under_test.shared.entrance_anchors.directory/GLYPH_FILENAME
    glyph=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    image=np.zeros((160,240,3),np.uint8)
    for x in (30,155):
        image[64:64+glyph.shape[0],x:x+glyph.shape[1]]=glyph
    def forbidden(*args,**kwargs):raise AssertionError('Ambiguous NCC peaks must not trigger map search')
    monkeypatch.setattr(engine_under_test.shared.localizer,'localize_image',forbidden)
    result=engine_under_test.match(image,floor_hint=-1,game_view=True)
    details=engine_under_test.last_details['entrance_anchor']
    assert result.reason and not result.candidates
    assert details['detector']=='ncc' and len(details['detections'])==2
    assert details['skip_reason']=='multiple_entrances' and details['fallback'] is False
