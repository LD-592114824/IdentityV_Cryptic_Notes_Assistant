"""November assets must share one geometry through localization and rendering."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.config import load_project_config
from src.gui import (GameMapIdentifierGUI, resolve_floor_template_path,
    route_to_screen_roi_from_calibrated_affines, semantic_cv_scale_manager_record_for_map,
    semantic_cv_scale_manager_runtime)
from src.recognition_profiles import NIGHTMARE_PROFILE
from src.scale_store import scale_profile_app_config

ROOT = Path(__file__).resolve().parents[1]
MAPS = [f'nightmare_{n:02d}_{f}' for n in range(1,29) for f in ('b1','1st','2nd')]
VERSIONS = [('lianghapi','fast'), ('zhanshi','fast'), ('zhanshi','full_coffin')]


@pytest.fixture(scope='module')
def project():
    return load_project_config(root_dir=ROOT)


@pytest.mark.parametrize('mid',MAPS)
def test_uniform_scale_uses_new_geometry_at_reference_and_smaller_roi(project,mid):
    app = scale_profile_app_config(project.app,'nightmare')
    for roi,client in [((1474,1332),(2560,1440)),((1106,999),(1920,1080)),((1179,1066),(2048,1152))]:
        record=semantic_cv_scale_manager_record_for_map(ROOT,app,mid,roi,client)
        runtime=semantic_cv_scale_manager_runtime(app,roi,record)
        assert record.scale == pytest.approx(1.490)
        assert runtime['fixed_scale'] == pytest.approx(1.490)
        assert runtime['reference_scale'] == pytest.approx(1.490)
    data=json.loads((ROOT/'config/nightmare_confirmed_semantic_cv_scales.json').read_text(encoding='utf-8'))
    assert set(data['layouts'][mid]) == {'1474x1332'}  # obsolete geometry cannot win by resolution


@pytest.mark.parametrize('mid',MAPS)
@pytest.mark.parametrize('version,variant',VERSIONS)
def test_cheatsheet_and_ghost_map_same_player_point_after_version_switch(project,mid,version,variant):
    h=object.__new__(GameMapIdentifierGUI);h.tk=SimpleNamespace()
    h.project_config=SimpleNamespace(root_dir=ROOT,app=dict(project.app))
    h.recognition_profile=NIGHTMARE_PROFILE
    h.project_config.app.update(nightmare_route_map_version=version,nightmare_zhanshi_route_variant=variant)
    r=h._nightmare_route_affine_record(mid)
    assert r['source']=='user_approved_native_rebuild_20261108'
    assert Path(r['template_image'])==resolve_floor_template_path(h.project_config.app,mid,mid.rsplit('_',1)[1])
    assert h._resolve_route_template_path(mid)==ROOT/r['route_image']
    assert h._resolve_route_overlay_template_path(mid)==ROOT/r['overlay_image']
    assert 'piecewise' not in r and 'regions' not in r
    w,ht=r['template_size'];x,y,cw,ch=r['single_floor_crop_rect']
    assert (cw,ch)==(w,ht)
    m=h._template_to_route_affine(map_id=mid,locate_size=(w,ht),route_size=tuple(r['route_size']))
    np.testing.assert_array_equal(m,[[1,0,x],[0,1,y]])
    # Known ROI-to-template transform, independent of sheet placement.
    a=np.array([[1.49,0,-39.4],[0,1.49,101.7]],dtype=float)
    route_to_roi=route_to_screen_roi_from_calibrated_affines(roi_to_template=a,template_to_route=m)
    for p in ([w*.2,ht*.2],[w*.7,ht*.8],[w*.5,ht*.5]):
        route=h._map_clean_template_point_to_route(tuple(p),map_id=mid,locate_size=(w,ht),route_size=tuple(r['route_size']))
        np.testing.assert_allclose(np.asarray(route)-[x,y],p,atol=.001,rtol=0)
        roi=np.r_[route,1]@route_to_roi.T
        np.testing.assert_allclose(np.r_[roi,1]@a.T,p,atol=.002,rtol=0)


def test_other_modes_do_not_inherit_nightmare_scale(project):
    app=scale_profile_app_config(project.app,'difficulty')
    assert app['semantic_cv_per_layout_scale_path']=='config/per_layout_semantic_cv_scales.json'
    assert app['semantic_cv_confirmed_scale_path']=='config/confirmed_semantic_cv_scales.json'


def test_runtime_entry_and_transition_points_are_inside_new_templates(project):
    from PIL import Image
    for name in ('nightmare_basement_tp_points.json','nightmare_second_floor_side_door_entry_points.json',
                 'nightmare_first_floor_front_door_entry_points.json','nightmare_floor_transition_links.json'):
        data=json.loads((ROOT/'config'/name).read_text(encoding='utf-8'))
        assert data['geometry_revision']=='nightmare_20261108'
        for mid,value in data['maps'].items():
            if 'floor' in data:
                ps=[(data['floor'],r['point']) for r in (value if isinstance(value,list) else [value])]
            else:
                ps=[(floor,link[floor]) for links in value.values() for link in links
                    for floor in ('b1','1st','2nd') if floor in link]
            for floor,(x,y) in ps:
                w,h=Image.open(resolve_floor_template_path(project.app,mid+'_'+floor,floor)).size
                assert 0<=x<w and 0<=y<h, (mid,floor,x,y,w,h)


@pytest.mark.parametrize('version,variant',VERSIONS)
def test_overlay_only_renders_current_floor_and_does_not_reuse_other_floor_cache(project,version,variant):
    h=object.__new__(GameMapIdentifierGUI);h.tk=SimpleNamespace()
    h.project_config=SimpleNamespace(root_dir=ROOT,app=dict(project.app));h.recognition_profile=NIGHTMARE_PROFILE
    h.project_config.app.update(nightmare_route_map_version=version,nightmare_zhanshi_route_variant=variant,
                               semantic_cv_save_overlay_debug_image=False)
    for name in ('image','route_crop','affine','piecewise_route'):setattr(h,'_semantic_cv_'+name+'_cache',{})
    h._active_route_overlay_request_id=1;h._cancelled_route_overlay_request_id=0
    shown=[];h.route_overlay=SimpleNamespace(show_image=lambda image,roi,**kw:shown.append((image,roi)),hide=lambda:None)
    for floor in ('b1','1st','2nd','b1'):
        mid='nightmare_01_'+floor;r=h._nightmare_route_affine_record(mid);w,ht=r['template_size']
        h._last_alignment_map_screen_roi=(0,0,w+400,ht+800)
        result=dict(best_position=[0,0],best_scale=1.,mapping_mode='affine',
                    roi_to_template_affine=[[1,0,-200],[0,1,-400]],roi_to_template_affine_source_size=[w+400,ht+800])
        assert h._show_semantic_cv_route_overlay(map_id=mid,result_data=result,
            processed_dir=ROOT.parent/'game_map_localizer/templates_processed',output_path=Path('unused.png'))
        image,(x,y,sw,sh)=shown[-1]
        occupied=np.any(image>16,axis=2);ys,xs=np.where(occupied)
        assert xs.min()+x>=199 and xs.max()+x<=200+w
        assert ys.min()+y>=399 and ys.max()+y<=400+ht
    assert len(h._semantic_cv_route_crop_cache)==3
