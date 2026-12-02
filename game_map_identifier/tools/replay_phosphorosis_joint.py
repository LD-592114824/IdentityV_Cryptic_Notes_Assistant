"""Exercise matcher/controller/Qt HUD using template replays or --real-game fixtures."""
import argparse
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import sys
import time
import json
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from PySide6.QtGui import QFontDatabase,QFont
from PySide6.QtWidgets import QApplication,QPushButton
from test_phosphorosis_joint import backend
from src.phosphorosis_runtime import controller
from src.phosphorosis_templates import load_catalog
from src.ui_adapter.ui_commands import UICommands
from src.ui_adapter.app_state import snapshot
from src.presentation.qt.main_window import MainWindow
from src.utils import imread_unicode,imwrite_unicode

parser=argparse.ArgumentParser()
parser.add_argument('output',nargs='?',type=Path,default=ROOT/'reports/phosphorosis_joint_20261105')
parser.add_argument('--real-game',action='store_true')
parser.add_argument('--route-display',action='store_true')
args=parser.parse_args()
out=args.output
out.mkdir(parents=True,exist_ok=True)
app=QApplication.instance() or QApplication([])
for font in ('C:/Windows/Fonts/msyh.ttc','C:/Windows/Fonts/msyhbd.ttc'):
    if Path(font).exists():QFontDatabase.addApplicationFont(font)
app.setFont(QFont('Microsoft YaHei UI',10))
b=backend();b._qt_preview_game_mode='misfortune'
b.project_config.app_config_path=out/'replay_preferences.json'
b._scale_storage_app_config=lambda profile:dict(b.project_config.app)
errors=[];commands=UICommands(b,errors.append)
class Remote:
    def __init__(self):self.incoming=[]
    def send(self,message):
        name,args=message
        if name=='settings_request' and args and args[1] in ('snapshot','route'):
            from src.ui_adapter.settings_adapter import SettingsAdapter
            number,action,payload=args;adapter=SettingsAdapter(b)
            if action=='route':
                assert payload['game_mode']=='phosphorosis'
                adapter.save_phosphorosis_route(payload['profile'],payload['changes'])
            self.incoming.append(('settings_result',dict(request_id=number,action=action,ok=True,
                data={'settings':adapter.snapshot(payload.get('profile'))},message='')))
            return
        if name not in ('shutdown','settings_focus'):getattr(commands,name)(*args)
    def poll(self):return bool(self.incoming)
    def recv(self):return self.incoming.pop(0)
remote=Remote();window=MainWindow(remote=remote);window.show()
def sync():
    remote.incoming.extend([('state',snapshot(b)),('hud_state',b.cheatsheet.state)])
    window.refresh_state();app.processEvents()
def shot(name):
    sync();window.grab().save(str(out/(name+'.png')))
    if window.hud.controls:window.hud.controls[0][0].grab().save(str(out/(name+'_hud_action.png')))
def finish():
    deadline=time.monotonic()+40
    while joint.busy and time.monotonic()<deadline:
        if b.scheduled:b.scheduled.pop(0)()
        sync();time.sleep(.025)
    assert not joint.busy and not errors,(joint.message,errors)
    sync()
catalog=load_catalog(ROOT,'nightmare')
frame=[None]
expected_map='12' if args.real_game else '03'
def make_frame(floor):
    if args.real_game:
        return imread_unicode(ROOT/f'tests/fixtures/phosphorosis_observations/nightmare12_b{-floor}.png')
    source=imread_unicode(catalog.floor('03',floor).path)
    return cv2.warpAffine(source,np.float32([[.35,0,85],[0,.35,-60]]),(720,640))
frame[0]=make_frame(-1);b._replay_alignment_roi_provider=lambda:frame[0]
b._replay_alignment_canvas_scale=1.0 if args.real_game else .35*1.49
b._replay_alignment_game_view=args.real_game
commands.preview_mode('phosphorosis');joint=controller(b);commands.set_mode_selection('phosphorosis','nightmare');sync()
shot('01_idle');started=time.perf_counter();window.joint_button.click();finish();cold=(time.perf_counter()-started)*1000
assert joint.session.best.template.map_id==expected_map and joint.session.locked_map is None
shot('02_provisional');imwrite_unicode(out/'02_aligned_overlay.png',b.overlay_images[-1][0])
provisional=joint.state();assert window.hud.state.actions[0][1].startswith('确定地图')
strategies=[]
entrance_states=[]
if args.real_game:
    strategies.append(joint._engines['nightmare'].last_details['mask_strategy'])
    assert strategies[-1]=='misfortune_shared'
    entrance_states.append(dict(joint._engines['nightmare'].last_details['entrance_anchor']))
    assert entrance_states[-1]['used'] and not entrance_states[-1].get('fallback')
window.hud.controls[0][0].findChildren(QPushButton)[0].click()
while b.scheduled and joint.session.locked_map is None:b.scheduled.pop(0)()
assert joint.session.locked_map==expected_map;shot('03_confirmed')
frame[0]=make_frame(-2);window.joint_button.click();finish();locked=joint.state();shot('04_confirmed_other_floor')
assert joint.session.best.template.game_floor==-2 and joint.session.locked_map==expected_map
if args.real_game:
    strategies.append(joint._engines['nightmare'].last_details['mask_strategy'])
    assert strategies[-1]=='misfortune_shared'
    entrance_states.append(dict(joint._engines['nightmare'].last_details['entrance_anchor']))
    assert not entrance_states[-1]['attempted']
assert window.hud.state.actions[0][1].startswith('新的一局')
if args.route_display:
    old_overlay=b.overlay_images[-1][0].copy()
    window.navigate('route');sync();settings=window.settings_window
    assert settings.selected_game_mode=='phosphorosis' and settings.route_difficulty=='nightmare'
    settings.phos_layout_buttons['four'].click();sync()
    assert joint.hud_image.shape==(568,760,3) and joint.session.locked_map==expected_map
    assert np.array_equal(old_overlay,b.overlay_images[-1][0])
    assert not settings.phos_source_buttons['lianghapi'].isEnabled()
    shot('route_settings');imwrite_unicode(out/'four_floor_sheet.png',joint.hud_image)
    window.hud.body.grab().save(str(out/'four_floor_hud.png'))
    window.navigate('workbench');sync()
window.hud.controls[0][0].findChildren(QPushButton)[0].click()
while b.scheduled and joint.session.locked_map is not None:b.scheduled.pop(0)()
assert joint.session.locked_map is None and joint.session.best is None;shot('05_new_round')
window.resize(900,640);shot('06_compact_new_round')
reopened=None
if args.real_game:
    frame[0]=make_frame(-1);window.joint_button.click();finish()
    assert joint.session.locked_map is None and joint.session.best.template.map_id==expected_map
    strategies.append(joint._engines['nightmare'].last_details['mask_strategy'])
    assert strategies==['misfortune_shared','misfortune_shared','misfortune_shared']
    entrance_states.append(dict(joint._engines['nightmare'].last_details['entrance_anchor']))
    assert entrance_states[-1]['used'] and not entrance_states[-1].get('fallback')
    reopened=joint.state();shot('07_reopened_shared_cv')
    if args.route_display:
        window.hud.controls[1][0].findChildren(QPushButton)[0].click()
        while b.scheduled:b.scheduled.pop(0)()
        sync()
        assert window.hud.state.choices and joint.session.locked_map is None
        other=window.hud.state.choices[1][0]
        window.hud.body.grab().save(str(out/'candidate_picker.png'))
        window.hud.controls[3][0].findChildren(QPushButton)[0].click()
        while b.scheduled:b.scheduled.pop(0)()
        sync()
        assert joint.session.locked_map==other and joint.session.best.template.map_id==other
        assert window.hud.state.actions[0][1].startswith('新的一局')
report={'input':'real game screenshot ROI fixtures, nightmare 12, b1/b2' if args.real_game else 'synthetic crops/scale/translation from imported templates; NOT a real game capture',
        'cold_end_to_end_ms':round(cold,1),'unlocked_match_ms':round(provisional['elapsed_ms'],1),
        'locked_match_ms':round(locked['elapsed_ms'],1),'unlocked_candidates':len(provisional['candidates']),
        'confirmed_floor_transition':[-1,-2],'manual_lock_only':True,'hud_confirm_replaced_by_new_round':True,
        'new_round_cleared_lock_and_pose':True,'errors':errors,
        'mask_strategies':strategies,'entrance_anchor_states':entrance_states,
        'reopened_match_ms':round(reopened['elapsed_ms'],1) if reopened else None}
(out/'replay.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
window.close();joint.close();app.processEvents();print(json.dumps(report,ensure_ascii=True))
