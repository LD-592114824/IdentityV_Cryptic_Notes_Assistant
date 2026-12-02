import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.phosphorosis_joint import Candidate,Observation
from src.phosphorosis_routes import available_sources,display_images
from src.phosphorosis_runtime import JointController
from src.phosphorosis_templates import catalog_directory
from src.ui_adapter.settings_adapter import SettingsAdapter
from src.utils import imwrite_unicode
from test_phosphorosis_joint import backend


def test_switch_vertical_three_floor_sheet_live_and_keep_overlay_and_lock(tmp_path):
    b=backend(); b.project_config.app_config_path=tmp_path/'config.json'
    joint=b._phosphorosis=JointController(b);joint.select_difficulty('nightmare')
    floor=joint.catalog.floor('12',-2)
    best=Candidate(floor,.9,.65,10,20,100)
    joint.session.accept(joint.session.generation,Observation((best,),'frame',5))
    sheet=np.full((floor.height,floor.width,3),85,np.uint8)
    overlay=np.full((240,320,3),40,np.uint8)
    joint._base_images=(sheet,overlay);joint.screen_roi=(5,5,320,240);joint.map_open=True
    joint.refresh_display();joint.confirm()
    before_overlay=b.overlay_images[-1][0].copy()
    adapter=SettingsAdapter(b)
    adapter.save_phosphorosis_route('nightmare',{'layout':'four'})
    assert joint.session.locked_map=='12' and joint.session.observation_count==1
    assert joint.hud_image.shape==(852,380,3)
    assert joint.hud_image[287,3].tolist()==[185,222,167]  # active B2 in middle row
    assert np.array_equal(b.overlay_images[-1][0],before_overlay)
    assert adapter.phosphorosis_route('difficulty')['layout']=='single'
    assert json.loads(b.project_config.app_config_path.read_text(encoding='utf8'))['phosphorosis_routes']['nightmare']['layout']=='four'
    with pytest.raises(ValueError):adapter.save_phosphorosis_route('nightmare',{'source':'zhanshi_fast'})
    b.cheatsheet.set_collapsed(True);joint.refresh_display()
    assert b.cheatsheet.is_collapsed
    joint.new_round()
    assert not b.cheatsheet.is_collapsed and joint.hud_image is None


def test_reviewed_artist_images_feed_sheet_and_overlay_separately(tmp_path):
    b=backend();joint=JointController(b);joint.select_difficulty('nightmare')
    directory=catalog_directory(tmp_path,'nightmare');directory.mkdir(parents=True)
    pack={}
    for f in (-1,-2,-3,-4):
        floor=joint.catalog.floor('12',f)
        sheet=np.full((floor.height,floor.width,3),50,np.uint8)
        ghost=np.zeros_like(sheet);ghost[25:35,20:30]=(30,230,60)
        imwrite_unicode(directory/f's{-f}.png',sheet);imwrite_unicode(directory/f'o{-f}.png',ghost)
        pack[str(f)]={'template_sha256':floor.sha256,'sheet':f's{-f}.png','overlay':f'o{-f}.png',
            'template_to_sheet':[[1,0,0],[0,1,0]],'template_to_overlay':[[1,0,0],[0,1,0]]}
    path=directory/'routes.json';path.write_text(json.dumps({'lianghapi':{'12':pack}}),encoding='utf8')
    assert available_sources(tmp_path,joint.catalog)==['clean_template','lianghapi']
    floor=joint.catalog.floor('12',-1);c=Candidate(floor,.9,.8,3,6,80)
    base=(np.zeros((floor.height,floor.width,3),np.uint8),np.zeros((150,200,3),np.uint8))
    app={'phosphorosis_routes':{'nightmare':{'source':'lianghapi','layout':'single'}}}
    sheet,overlay,note=display_images(tmp_path,joint.catalog,c,base,app)
    assert not note and np.all(sheet==50)
    assert np.array_equal(overlay,cv2.warpAffine(cv2.imread(str(directory/'o1.png')),c.matrix,(200,150)))
    marked, ghost, _ = display_images(tmp_path,joint.catalog,c,base,app,[
        {'player_id':'2','template':[60,50],'color_bgr':[20,150,250]}])
    assert marked[50,60].tolist() == [20,150,250] and np.all(sheet == 50)
    assert np.array_equal(ghost, overlay)
    clean,clean_ghost,note=display_images(tmp_path,joint.catalog,c,base,{})
    assert not note and clean is base[0] and np.array_equal(clean_ghost,overlay)
    pack['-1']['template_sha256']='wrong';path.write_text(json.dumps({'lianghapi':{'12':pack}}),encoding='utf8')
    sheet,overlay,note=display_images(tmp_path,joint.catalog,c,base,app)
    assert note and sheet is base[0] and overlay is base[1]


def test_first_g_zooms_before_matching_once_each_round(monkeypatch):
    from src import phosphorosis_runtime as runtime
    b=backend();joint=JointController(b);joint.select_difficulty('nightmare')
    monkeypatch.setattr(runtime,'focus_game',lambda app:123)
    focus=[True];monkeypatch.setattr(runtime,'game_has_focus',lambda hwnd:focus[0])
    events=[]
    from src.phosphorosis_floor import read_floor_tabs
    from src.utils import imread_unicode
    frame=imread_unicode(Path(__file__).parent/'fixtures/phosphorosis_observations/nightmare12_b1.png')
    def capture():
        joint.floor_reading=read_floor_tabs(frame)
        events.append('capture')
        return frame,(0,0,frame.shape[1],frame.shape[0])
    monkeypatch.setattr(joint,'_capture_roi',capture)
    b._send_game_map_toggle=lambda:events.append('open')
    b._send_game_map_zoom_out_step=lambda:events.append('wheel')
    def match(*args):events.append('match');joint.busy=False
    monkeypatch.setattr(joint,'_start_worker',match)
    def run():
        joint.observe()
        while b.scheduled:b.scheduled.pop(0)()
    run();assert events.count('wheel')==6 and events[-2:]==['capture','match']
    events.clear();run();assert events==['open','capture','match']
    joint.new_round();events.clear();joint.observe();b.scheduled.pop(0)()
    assert events.count('wheel')==1
    joint.new_round()
    while b.scheduled:b.scheduled.pop(0)()
    assert events.count('wheel')==1 and 'match' not in events
    focus[0]=False;events.clear();run()
    assert 'wheel' not in events and 'match' not in events and joint._first_zoom_pending
    focus[0]=True;events.clear();run()
    assert events.count('wheel')==6 and events[-1]=='match'
