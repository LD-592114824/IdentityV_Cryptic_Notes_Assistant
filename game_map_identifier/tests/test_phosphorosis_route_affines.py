"""Exercise real affine composition, author switching and shipped resource coverage."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.phosphorosis_joint import Candidate,Observation,JointMatcher,render_candidate
from src.phosphorosis_routes import (display_images,route_to_roi,available_sources,
    missing_route_maps,_packs,_floor_assets)
from src.phosphorosis_templates import load_catalog,catalog_directory
from src.phosphorosis_runtime import JointController
from src.ui_adapter.settings_adapter import SettingsAdapter
from src.utils import imread_unicode,imwrite_unicode
from test_phosphorosis_joint import ROOT,backend


def test_nonidentity_sheet_and_ghost_use_separate_affines(tmp_path):
    catalog=load_catalog(ROOT,'nightmare');floor=catalog.floor('12',-1)
    directory=catalog_directory(tmp_path,'nightmare');directory.mkdir(parents=True)
    a=np.float64([[.5,0,20],[0,.4,10]])
    b=np.float64([[.3,0,7],[0,.6,3]])
    pack={}
    for f in catalog.floors:
        if f.map_id!='12':continue
        sheet=np.full((200,220,3),40,np.uint8)
        ghost=np.zeros((240,260,3),np.uint8);ghost[58:69,32:43]=(20,220,60)
        imwrite_unicode(directory/f's{f.game_floor}.png',sheet)
        imwrite_unicode(directory/f'o{f.game_floor}.png',ghost)
        pack[str(f.game_floor)]={'template_sha256':f.sha256,'sheet':f's{f.game_floor}.png',
            'overlay':f'o{f.game_floor}.png','template_to_sheet':a.tolist(),'template_to_overlay':b.tolist()}
    path=directory/'routes.json'
    path.write_text(json.dumps({'lianghapi':{'12':pack}}),encoding='utf-8')
    candidate=Candidate(floor,.8,.7,15,8,100)
    base=(np.zeros((floor.height,floor.width,3),np.uint8),np.zeros((250,300,3),np.uint8))
    app={'phosphorosis_routes':{'nightmare':{'source':'lianghapi','layout':'single'}}}
    players=[{'player_id':'1','template':[100,100],'color_bgr':[0,255,255]}]
    sheet,ghost,note=display_images(tmp_path,catalog,candidate,base,app,players)
    assert not note and sheet[50,70].tolist()==[0,255,255]
    expected=cv2.warpAffine(imread_unicode(directory/'o-1.png'),route_to_roi(candidate.matrix,b),(300,250))
    assert np.array_equal(ghost,expected)
    # One physical template point has the same screen location in either route canvas.
    point=np.array([100.,100.,1.])
    for matrix in (a,b):
        route_point=matrix@point
        actual=route_to_roi(candidate.matrix,matrix)@np.r_[route_point,1.]
        np.testing.assert_allclose(actual,candidate.matrix@point,atol=1e-5)
    del pack['-1']['template_to_sheet']
    path.write_text(json.dumps({'lianghapi':{'12':pack}}),encoding='utf-8')
    sheet,ghost,note=display_images(tmp_path,catalog,candidate,base,app)
    assert note and sheet is base[0] and ghost is base[1]


@pytest.mark.parametrize('bad', [None,[[0,0,0],[0,0,0]],[[1,0,float('nan')],[0,1,0]]])
def test_invalid_affine_is_not_silently_assumed_identity(bad):
    with pytest.raises(ValueError):route_to_roi([[1,0,0],[0,1,0]],bad)


def test_installed_assets_have_explicit_verified_geometry():
    count=0
    for difficulty in ('difficulty','nightmare'):
        catalog=load_catalog(ROOT,difficulty,verify_hashes=True)
        assert available_sources(ROOT,catalog)==['clean_template','lianghapi','zhanshi']
        assert missing_route_maps(ROOT,catalog)=={'lianghapi':['18'] if difficulty=='nightmare' else [],
            'zhanshi':['09','14'] if difficulty=='difficulty' else []}
        directory=catalog_directory(ROOT,difficulty);packs=_packs(ROOT,difficulty)
        for author,maps in packs.items():
            for mid,floors in maps.items():
                for number,record in floors.items():
                    floor=catalog.floor(mid,int(number))
                    asset=_floor_assets(directory,packs,author,floor)
                    assert asset is not None
                    for kind in ('sheet','overlay'):
                        assert hashlib.sha256(asset[kind].read_bytes()).hexdigest()==record[kind+'_sha256']
                        image=imread_unicode(asset[kind])
                        assert image.shape[:2]==(floor.height,floor.width)
                        np.testing.assert_array_equal(asset[kind+'_matrix'],[[1,0,0],[0,1,0]])
                    count+=1
    assert count==340


@pytest.mark.parametrize('floor',[-1,-2])
def test_replay_author_switch_preserves_pose_lock_and_player(tmp_path,floor):
    b=backend();b.project_config.app_config_path=tmp_path/'config.json'
    joint=b._phosphorosis=JointController(b);joint.select_difficulty('nightmare')
    engine=JointMatcher(ROOT,'nightmare')
    roi=imread_unicode(ROOT/f'tests/fixtures/phosphorosis_observations/nightmare12_b{-floor}.png')
    try:
        from src.phosphorosis_floor import read_floor_tabs
        reading=read_floor_tabs(roi)
        match_roi=roi.copy();x,y,w,h=reading.excluded_rect;match_roi[y:y+h,x:x+w]=0
        result=engine.match(match_roi,locked_map='12' if floor==-2 else None,
            floor_hint=floor,game_view=True)
        c=result.candidates[0]
        assert c.template.map_id=='12' and c.template.game_floor==floor
        joint.session.accept(joint.session.generation,result)
        joint.session.confirm()
        joint._base_images=render_candidate(c,roi.shape)
        joint.screen_roi=(0,0,roi.shape[1],roi.shape[0]);joint.map_open=True
        # Detector produces template coordinates only after the chosen pose.
        report=engine.last_details['shared_results'][c.template.key]
        joint._players=engine.players_after_alignment(roi,c,report,1.,reading.excluded_rect)
        assert joint._players
        adapter=SettingsAdapter(b)
        original_players=json.dumps(joint._players,sort_keys=True)
        for source in ('lianghapi','zhanshi','clean_template','lianghapi'):
            adapter.save_phosphorosis_route('nightmare',{'source':source,'layout':'single'})
            expected_sheet,expected_ghost,note=display_images(ROOT,joint.catalog,c,joint._base_images,b.project_config.app,joint._players)
            assert not note and np.array_equal(joint.hud_image,expected_sheet)
            assert np.array_equal(b.overlay_images[-1][0],expected_ghost)
            assert joint.session.best is c and joint.session.locked_map=='12'
            assert json.dumps(joint._players,sort_keys=True)==original_players
            if source!='zhanshi':
                for player in joint._players:
                    x,y=np.rint(player['template']).astype(int)
                    assert joint.hud_image[y,x].tolist()==player['color_bgr']
        saved=json.loads(b.project_config.app_config_path.read_text(encoding='utf-8'))
        assert saved['phosphorosis_routes']['nightmare']['source']=='lianghapi'
    finally:joint.close()


@pytest.mark.parametrize('difficulty,mid,author,label', [
    ('difficulty','09','zhanshi','展十'), ('nightmare','18','lianghapi','凉哈皮')])
def test_missing_author_map_uses_its_own_clean_template(difficulty,mid,author,label):
    catalog=load_catalog(ROOT,difficulty);f=catalog.floor(mid,-1)
    c=Candidate(f,.8,.3,10,20,100)
    clean=imread_unicode(f.path);base=(clean,np.zeros((100,100,3),np.uint8))
    app={'phosphorosis_routes':{difficulty:{'source':author,'layout':'single'}}}
    sheet,ghost,note=display_images(ROOT,catalog,c,base,app)
    assert label in note and sheet is clean and ghost is base[1]
