"""Accepted new routes: version switching, marker crops and actual overlay math."""
from pathlib import Path
from types import SimpleNamespace
import json
import cv2
import numpy as np
import pytest
from src.config import load_project_config
from src.gui import GameMapIdentifierGUI,RouteMapOverlayWindow,resolve_floor_template_path
from src.recognition_profiles import NIGHTMARE_PROFILE
from src.utils import imread_unicode
from src.ui_adapter.settings_adapter import SettingsAdapter

ROOT=Path(__file__).resolve().parents[1]
MAPS=[f'nightmare_{n}_{f}' for n in (27,28) for f in ('b1','1st','2nd')]
VERSIONS=[('lianghapi','fast'),('zhanshi','fast'),('zhanshi','full_coffin')]

def harness():
    h=object.__new__(GameMapIdentifierGUI);h.tk=SimpleNamespace();h.project_config=load_project_config(root_dir=ROOT);h.recognition_profile=NIGHTMARE_PROFILE
    for name in ('image','route_crop','affine','piecewise_route'):setattr(h,'_semantic_cv_'+name+'_cache',{})
    h._active_route_overlay_request_id=1;h._cancelled_route_overlay_request_id=0
    h._side_door_structure_confirmed=False
    h._reset_route_overlay_for_route_version_change=lambda:None
    h._render_main_window_controls=lambda:None;h.status_var=SimpleNamespace(set=lambda value:None)
    shown=[];h.route_overlay=SimpleNamespace(show_image=lambda image,roi,**kw:shown.append((image.copy(),roi)),hide=lambda:None)
    h.project_config.app['semantic_cv_save_overlay_debug_image']=False
    return h,shown

@pytest.mark.parametrize('mid',MAPS)
def test_switches_map_players_and_render_current_route(mid):
    h,shown=harness();adapter=SettingsAdapter(h)
    adapter._persist=lambda changes:h.project_config.app.update(changes)
    hashes=[]
    for version,variant in VERSIONS+VERSIONS[:1]:
        adapter.save_route({'nightmare_route_map_version':version,'nightmare_zhanshi_route_variant':variant})
        record=h._nightmare_route_affine_record(mid);assert record['visual_review_approved']
        route=imread_unicode(h._resolve_route_template_path(mid))
        overlay=imread_unicode(h._resolve_route_overlay_template_path(mid))
        assert route.shape==overlay.shape and np.any(np.any(route!=overlay,axis=2))
        base=imread_unicode(resolve_floor_template_path(h.project_config.app,mid,mid.rsplit('_',1)[-1]));height,width=base.shape[:2]
        m=np.asarray(record['matrix']);actual=h._template_to_route_affine(map_id=mid,locate_size=(width,height),route_size=route.shape[1::-1])
        np.testing.assert_allclose(actual,m,atol=1e-4,rtol=0)
        points=np.asarray(record['template_points']);mapped=np.c_[points,np.ones(len(points))]@m.T
        for p,q in zip(points,mapped):np.testing.assert_allclose(h._map_clean_template_point_to_route(tuple(p),map_id=mid,locate_size=(width,height),route_size=route.shape[1::-1]),q,atol=.002,rtol=0)
        if version=='lianghapi':
            x,y,w,ch=record['single_floor_crop_rect'];marked=route.copy();p=np.rint(mapped[0]).astype(int)
            marked[p[1],p[0]]=[17,231,97]
            cropped=h._nightmare_lianghapi_single_floor_image(marked,mid)
            assert np.array_equal(cropped,marked[y:y+ch,x:x+w])
            assert np.array_equal(cropped[p[1]-y,p[0]-x],[17,231,97])
        h._last_alignment_map_screen_roi=(100,200,width,height)
        result={'best_position':[0,0],'best_scale':1.,'mapping_mode':'affine','roi_to_template_affine':[[1,0,0],[0,1,0]],'roi_to_template_affine_source_size':[width,height]}
        assert h._show_semantic_cv_route_overlay(map_id=mid,result_data=result,processed_dir=ROOT.parent/'game_map_localizer/templates_processed',output_path=Path('unused.png'))
        rendered,screen=shown[-1];assert rendered.size and screen[2:]==rendered.shape[1::-1]
        bgra=RouteMapOverlayWindow._native_overlay_bgra(rendered,image_is_rgb=True,threshold=16)
        assert (bgra[:,:,3]==0).any() and (bgra[:,:,3]>0).any()
        import hashlib
        hashes.append(hashlib.sha256(rendered.tobytes()).hexdigest())
    assert len(set(hashes[:3]))==3 and hashes[0]==hashes[-1]
    adapter.save_route({'nightmare_route_map_version':'clean_template'})
    assert h._resolve_route_template_path(mid)==resolve_floor_template_path(h.project_config.app,mid,mid.rsplit('_',1)[-1])
    assert h._resolve_route_overlay_template_path(mid).is_file()

@pytest.mark.parametrize('version,variant',VERSIONS)
@pytest.mark.parametrize('mid',MAPS)
def test_native_assets_and_matrices_have_approved_fingerprints(version,variant,mid):
    h,_=harness();h.project_config.app.update(nightmare_route_map_version=version,nightmare_zhanshi_route_variant=variant)
    r=h._nightmare_route_affine_record(mid)
    import hashlib
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(ROOT/r['route_image'])==r['route_sha256']
    assert digest(Path(r['template_image']))==r['template_sha256']
    np.testing.assert_array_equal(r['native_single_matrix'],[[1,0,0],[0,1,0]])
    assert imread_unicode(ROOT/r['native_single_image']).shape[:2]==tuple(reversed(r['template_size']))
