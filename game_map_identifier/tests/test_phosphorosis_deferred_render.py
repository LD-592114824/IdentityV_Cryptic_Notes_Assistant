import cv2
import numpy as np
import pytest

from src.phosphorosis_joint import Candidate, CandidateImages, render_candidate
from src.phosphorosis_shared_cv import SharedCVMatcher
from src.phosphorosis_templates import load_catalog
from src.phosphorosis_routes import display_images
from src.utils import imwrite_unicode
from test_phosphorosis_joint import ROOT


@pytest.mark.parametrize('difficulty,number,source', [
    ('nightmare','02','clean_template'),('nightmare','02','lianghapi'),
    ('nightmare','02','zhanshi'),('difficulty','09','zhanshi')])
def test_only_final_overlay_warps_and_player_refresh_does_not(monkeypatch,difficulty,number,source):
    catalog=load_catalog(ROOT,difficulty);floor=catalog.floor(number,-3)
    candidate=Candidate(floor,.9,.6,40,25,100,prepared=SharedCVMatcher(ROOT).template(floor))
    shape=(600,700,3)
    app={'phosphorosis_routes':{difficulty:{'source':source,'layout':'single'}}}
    players=[dict(player_id='1',template=[100,100],color_bgr=[0,255,255])]
    expected_sheet,expected_overlay,expected_notice=display_images(ROOT,catalog,candidate,render_candidate(candidate,shape),app,players)
    original=cv2.warpAffine;calls=[]
    def warp(*args,**kw):
        calls.append(True);return original(*args,**kw)
    monkeypatch.setattr(cv2,'warpAffine',warp)
    lazy=CandidateImages(candidate,shape)
    assert not calls
    sheet,overlay,notice=display_images(ROOT,catalog,candidate,lazy,app,players)
    assert len(calls)==1
    assert np.array_equal(sheet,expected_sheet) and np.array_equal(overlay,expected_overlay)
    assert notice==expected_notice
    count=len(calls)
    marked,unused,note=display_images(ROOT,catalog,candidate,lazy,app,players,render_overlay=False)
    assert len(calls)==count and unused is None
    assert np.array_equal(marked,expected_sheet) and note==notice


def test_custom_overlay_replaces_author_without_warping_either_base(monkeypatch,tmp_path):
    catalog=load_catalog(ROOT,'nightmare');floor=catalog.floor('02',-3)
    candidate=Candidate(floor,.9,.6,40,25,100,prepared=SharedCVMatcher(ROOT).template(floor))
    shape=(600,700,3);custom=np.zeros((400,450,3),np.uint8);custom[70:100,130:155]=(23,180,230)
    path=tmp_path/'custom.png';imwrite_unicode(path,custom)
    monkeypatch.setattr('src.custom_routes.resolve',lambda root,mode,number,floor,channel: {'path':path} if channel=='overlay' else None)
    expected=cv2.warpAffine(custom,candidate.matrix,(700,600))
    original=cv2.warpAffine;calls=[]
    def warp(*args,**kw):calls.append(True);return original(*args,**kw)
    monkeypatch.setattr(cv2,'warpAffine',warp)
    lazy=CandidateImages(candidate,shape)
    app={'phosphorosis_routes':{'nightmare':{'source':'lianghapi','layout':'single'}}}
    _,overlay,_=display_images(ROOT,catalog,candidate,lazy,app)
    assert len(calls)==1 and lazy._overlay is None
    assert np.array_equal(overlay,expected)
