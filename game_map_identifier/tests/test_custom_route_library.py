import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cv2
import pytest

from src.route_reconstruction import reconstruct,export_result,write_image,MODES
from src.custom_routes import save_route,resolve,library,manage,legacy,apply_phosphorosis
from test_user_route_reconstruction import base_image,identity_points


@pytest.fixture
def project(tmp_path):
    clean=base_image();source=clean.copy();cv2.line(source,(70,150),(400,150),(80,230,140),5)
    records=[]
    for mode in MODES:
        for f in (['b1','1st','2nd'] if mode.startswith('misfortune') else ['-1','-2','-3','-4']):
            path=tmp_path/'templates'/mode/(f+'.png');path.parent.mkdir(parents=True,exist_ok=True);write_image(path,clean)
            records.append(dict(mode=mode,map_id='09',floor=f,file=str(path.relative_to(tmp_path))))
    (tmp_path/'templates/catalog.json').write_text(json.dumps(dict(schema_version=1,templates=records)),encoding='utf-8')
    route=tmp_path/'input.png';write_image(route,source)
    def build(mode='phosphorosis-nightmare',f='-2'):
        result=reconstruct(clean,source,point_pairs=identity_points());out=tmp_path/('result_'+mode+f)
        export_result(result,clean,tmp_path/'templates'/mode/(f+'.png'),route,out,dict(mode=mode,map_id='09',floor=f))
        return [dict(floor=f,status='needs_visual_review',output=str(out))]
    return tmp_path,route,build


def test_explicit_review_and_duplicate_protection(project):
    root,source,build=project;jobs=build()
    with pytest.raises(ValueError,match='核对'):save_route(root,'测试','phosphorosis-nightmare','09',source,jobs,set())
    route=save_route(root,'测试','phosphorosis-nightmare','09',source,jobs,{'-2'})
    assert resolve(root,'phosphorosis-nightmare','09','-2','sheet')
    assert resolve(root,'phosphorosis-nightmare','09','-1','sheet') is None
    assert resolve(root,'phosphorosis-difficulty','09','-2','sheet') is None
    with pytest.raises(ValueError,match='同名'):save_route(root,'测试','phosphorosis-nightmare','09',source,jobs,{'-2'})
    manage(root,route['id'],'delete');assert resolve(root,'phosphorosis-nightmare','09','-2','overlay') is None


def test_channels_and_native_ghost_translation(project):
    root,source,build=project;jobs=build();route=save_route(root,'仅虚像','phosphorosis-nightmare','09',source,jobs,{'-2'},sheet=False)
    assert resolve(root,'phosphorosis-nightmare','09','-2','sheet') is None
    custom=resolve(root,'phosphorosis-nightmare','09','-2','overlay')
    sheet=np.zeros((420,520,3),np.uint8);ghost=np.zeros((600,700,3),np.uint8)
    candidate=SimpleNamespace(template=SimpleNamespace(map_id='09',game_floor=-2),matrix=np.array([[1.,0.,17.],[0.,1.,25.]]))
    a,b,_,used=apply_phosphorosis(root,SimpleNamespace(difficulty='nightmare'),candidate,sheet,ghost)
    assert a is sheet and not used
    assert np.array_equal(b,cv2.warpAffine(cv2.imread(str(custom['path'])),candidate.matrix,(700,600)))
    manage(root,route['id'],'apply',sheet=True,overlay=False)
    assert resolve(root,'phosphorosis-nightmare','09','-2','sheet')
    assert resolve(root,'phosphorosis-nightmare','09','-2','overlay') is None


def test_stale_template_falls_back_and_nightmare_identity(project):
    root,source,build=project;jobs=build('misfortune-nightmare','b1')
    save_route(root,'地下室','misfortune-nightmare','09',source,jobs,{'b1'})
    item=legacy(root,'nightmare_09_b1','overlay');assert item and np.allclose(item['matrix'],[[1,0,0],[0,1,0]])
    assert legacy(root,'nightmare_10_b1','overlay') is None
    path=root/'templates/misfortune-nightmare/b1.png';write_image(path,np.zeros((420,520,3),np.uint8))
    assert legacy(root,'nightmare_09_b1','overlay') is None


def test_failed_floor_requires_explicit_skip(project):
    root,source,build=project;jobs=build()+[dict(floor='-3',status='failed')]
    with pytest.raises(ValueError,match='跳过'):save_route(root,'部分','phosphorosis-nightmare','09',source,jobs,{'-2'})
    jobs[-1]['skipped']=True
    route=save_route(root,'部分','phosphorosis-nightmare','09',source,jobs,{'-2'})
    assert list(route['floors'])==['-2']


def test_legacy_player_marker_stays_in_native_coordinates(project):
    from src.gui import GameMapIdentifierGUI
    root,source,build=project;jobs=build('misfortune-nightmare','1st')
    save_route(root,'一楼','misfortune-nightmare','09',source,jobs,{'1st'})
    gui=object.__new__(GameMapIdentifierGUI);gui.tk=SimpleNamespace();gui.project_config=SimpleNamespace(root_dir=root,app={})
    image,title=gui._render_semantic_cv_route_map(map_id='nightmare_09_1st',floor_suffix='1st',result_data={},
        processed_dir=root,filtered_players={'1':((110.,250.),'1st',(20,150,250))},output_path=None)
    assert image[250,110].tolist()==[20,150,250]
    assert image.shape==(420,520,3)


def test_native_three_floor_sheet_keeps_other_floors_and_custom_active(project):
    from src.custom_routes import nightmare_sheet
    root,source,build=project;jobs=build('misfortune-nightmare','1st')
    save_route(root,'一楼','misfortune-nightmare','09',source,jobs,{'1st'})
    gui=SimpleNamespace(project_config=SimpleNamespace(root_dir=root,app={'nightmare_route_map_version':'clean_template','nightmare_cheatsheet_mode':'triple'}),
        _nightmare_route_affine_record=lambda *a:None,_resolve_nightmare_clean_template_path=lambda mid,f:root/'templates/misfortune-nightmare'/(f+'.png'))
    image=nightmare_sheet(gui,'nightmare_09_1st','1st',np.full((420,520,3),(50,120,200),np.uint8))
    assert image is not None and image.shape[0]>image.shape[1]
    assert np.any(np.all(image==(50,120,200),axis=2))
