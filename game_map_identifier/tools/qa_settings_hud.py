"""Repeatable screenshots from installed data; no game result is fabricated.

Backend export and Qt render are separate processes to preserve event loops.
"""
from __future__ import annotations
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
REPORTS=ROOT/'reports'


def export_backend():
    import cv2
    from src.config import load_project_config
    from src.preprocess import preprocess_config_from_dict
    from src.map_database import MapDatabase,create_orb_from_config
    from src.sample_database import ScreenshotSampleDatabase
    from src.gui import GameMapIdentifierGUI,load_entry_template
    from src.ui_adapter.settings_adapter import SettingsAdapter,cache_stats
    from src.ui_adapter.app_state import snapshot
    cfg=load_project_config();pre=preprocess_config_from_dict(cfg.app.get('preprocess'))
    db=MapDatabase(cfg.maps,pre,create_orb_from_config(cfg.app)).load(strict=False)
    b=GameMapIdentifierGUI(cfg,pre,db,ScreenshotSampleDatabase(cfg.root_dir,cfg.maps,pre),presentation_mode='qt')
    data=SettingsAdapter(b).snapshot();data['cache']=cache_stats(cfg.root_dir)
    data['main_state']=asdict(snapshot(b));data['hud_config']={k:cfg.app.get(k) for k in ('cheatsheet_width','cheatsheet_height','cheatsheet_alpha')}
    for map_id in ('nightmare_01_b1','nightmare_01','map_01_1st','map_01'):
        image=load_entry_template(cfg.app,map_id)
        if image is not None:
            cv2.imencode('.png',image)[1].tofile(str(REPORTS/'hud_actual_structure.png'))
            data['hud_image_map']=map_id;break
    (REPORTS/'settings_installed_data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    b._shutdown_application()
    from tools.qa_scale_selection import export
    export()
    print('Exported installed settings, Scale rows, cache stats and a real structure template')


def render(size):
    import os
    import cv2
    import numpy as np
    from PySide6.QtWidgets import QApplication,QMainWindow
    from PySide6.QtGui import QFontDatabase,QFont,QPainter
    from PySide6.QtCore import QTimer,QPoint,Qt
    from src.presentation.qt.settings_window import SettingsWindow,ConfirmationDialog
    from src.presentation.qt.hud_window import HUDHost
    from src.ui_adapter.hud_adapter import HUDState
    from src.ui_adapter.app_state import AppState
    data=json.loads((REPORTS/'settings_installed_data.json').read_text(encoding='utf-8'))
    scale_source=json.loads((REPORTS/'scale_qa_data.json').read_text(encoding='utf-8'))
    class Commands:
        def __getattr__(self,name):return lambda *args:None
        def settings_request(self,number,action,payload):
            if action not in ('scale_catalog','scale_preview'):return
            entry=scale_source[payload['profile']]
            result={'request_id':number,'action':action,'ok':True,'data':{},'message':''}
            if action=='scale_catalog':result['data']={'scale_catalog':entry['catalog']}
            else:
                floor=payload.get('floor') or payload['map_id'].rsplit('_',1)[1]
                preview=dict(entry['previews'][floor])
                if payload['map_id'].rsplit('_',1)[0]!=preview['selected_map_id'].rsplit('_',1)[0]:
                    result.update(ok=False,message='该 QA 导出仅包含布局 07 的底图')
                else:
                    raw=np.fromfile(str(REPORTS/preview.pop('image_file')),dtype=np.uint8)
                    preview['image']=cv2.imdecode(raw,cv2.IMREAD_COLOR);preview['selected_map_id']=payload['map_id']
                    result['data']={'scale_preview':preview}
            QTimer.singleShot(0,lambda:window.on_result(result))
    app=QApplication([]);font_id=QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc');app.setFont(QFont('Microsoft YaHei UI',10))
    parent=QMainWindow();window=SettingsWindow(parent,Commands());window.resize(*size);window.show()
    window.data=data;window.hotkey_draft=dict(data['hotkeys']);window.map_draft=data['map_binding'];window.scale_profile=data['profile'];window.cache=data['cache']
    scale=os.environ.get('QT_SCALE_FACTOR','1').replace('.','_')
    suffix=f'{size[0]}x{size[1]}_{scale}'
    jobs=[]
    for page in ('hotkeys','map_key','scale','cache','route'):
        def capture(p=page):
            window.select_page(p,request=False);window._populate()
            if p=='scale':
                window.accept_scale_catalog(scale_source[window.scale_profile]['catalog'])
                target='nightmare_07_2nd' if window.scale_profile=='nightmare' else 'map_07_2nd'
                for i in range(window.table.topLevelItemCount()):
                    group=window.table.topLevelItem(i)
                    for j in range(group.childCount()):
                        if group.child(j).data(0,Qt.ItemDataRole.UserRole)['map_id']==target:window.table.setCurrentItem(group.child(j));break
            app.processEvents();window.grab().save(str(REPORTS/f'qt_settings_{p}_{suffix}.png'))
        jobs.append(capture)
    def capture_record():
        window.select_page('scale',request=False);window.accept_scale_catalog(scale_source[window.scale_profile]['catalog']);window.new_scale()
        target='nightmare_07_b1' if window.scale_profile=='nightmare' else 'map_07_1st'
        window.map_edit.setCurrentIndex(window.map_edit.findData(target));window.resolution_edit.setCurrentIndex(window.resolution_edit.findData('1920x1080'));window.scale_edit.setText('1.0000');app.processEvents();window.grab().save(str(REPORTS/f'qt_settings_scale_new_{suffix}.png'))
    jobs.append(capture_record)
    def capture_binding():
        window.select_page('hotkeys',request=False);window.begin_capture('recognize');app.processEvents();window.grab().save(str(REPORTS/f'qt_settings_capture_{suffix}.png'))
    jobs.append(capture_binding)
    def capture_dialog():
        window.select_page('cache',request=False)
        dialog=ConfirmationDialog(window,'清理识别缓存？',f"删除 {data['cache']['count']:,} 个文件 · {window.format_bytes(data['cache']['bytes'])}\n清理后无法恢复。",'模板、路线图、识别样本、Scale 与设置会保留。');dialog.show();app.processEvents()
        # Widget renders composited for offscreen QA; no screenshot is used by UI.
        pix=window.grab();p=QPainter(pix);pos=QPoint((window.width()-dialog.width())//2,(window.height()-dialog.height())//2);p.drawPixmap(pos,dialog.grab());p.end();pix.save(str(REPORTS/f'qt_settings_cache_confirm_{suffix}.png'));dialog.close()
    jobs.append(capture_dialog)
    hud=HUDHost(Commands())
    def capture_hud():
        raw=np.fromfile(str(REPORTS/'hud_actual_structure.png'),dtype=np.uint8);image=cv2.imdecode(raw,cv2.IMREAD_COLOR)
        config=data['hud_config'];state=HUDState(revision=1,visible=True,title='侧门结构 · 待确认',message='确认侧门结构后可定位',image=image,actions=(('0','确认结构 '+data['hotkey_names']['confirm_structure']),('1','重新识别')),width=532,height=336,alpha=float(config['cheatsheet_alpha'] or .82),x=100,y=100)
        hud.set_state(state);app.processEvents();hud.place_controls();app.processEvents()
        pix=hud.body.grab();p=QPainter(pix);p.drawPixmap(0,0,hud.header.grab())
        for control,slot,region in hud.controls:
            origin=control.pos()-hud.body.pos();p.drawPixmap(origin,control.grab())
        p.end();pix.save(str(REPORTS/f'qt_hud_confirmation_{suffix}.png'))
    jobs.append(capture_hud)
    def step():
        if not jobs:hud.close();window.close();app.quit();return
        jobs.pop(0)();QTimer.singleShot(180,step)
    QTimer.singleShot(150,step);app.exec();print(f'Captured settings + HUD: {suffix}')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--export',action='store_true');parser.add_argument('--size',default='1120x760');args=parser.parse_args()
    if args.export:export_backend()
    else:render(tuple(map(int,args.size.split('x'))))
