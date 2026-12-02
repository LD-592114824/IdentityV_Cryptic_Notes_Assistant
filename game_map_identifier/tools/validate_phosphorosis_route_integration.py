"""Offline real-ROI G-flow replay and native Qt route-settings review artifacts."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from test_phosphorosis_joint import backend
from test_dual_mode_workspace import MemoryRemote,settings_data,deliver_settings
from src.phosphorosis_runtime import JointController
from src.phosphorosis_routes import route_to_roi,_packs,_floor_assets
from src.phosphorosis_templates import catalog_directory
from src.ui_adapter.settings_adapter import SettingsAdapter
from src.ui_adapter.app_state import snapshot
from src.utils import imread_unicode,imwrite_unicode

OUT=ROOT/'reports/phosphorosis_route_integration_20261108'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    b=backend();b.project_config.app_config_path=OUT/'replay_settings.json'
    joint=b._phosphorosis=JointController(b);joint.select_difficulty('nightmare')
    adapter=SettingsAdapter(b);rows=[];cards=[]
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
    try:
        for floor in (-1,-2):
            frame=imread_unicode(ROOT/f'tests/fixtures/phosphorosis_observations/nightmare12_b{-floor}.png')
            b._replay_alignment_roi_provider=lambda:frame
            b._replay_alignment_game_view=True
            joint.observe()
            deadline=time.monotonic()+30
            while joint.busy and time.monotonic()<deadline:
                if b.scheduled:b.scheduled.pop(0)()
                joint.drain();time.sleep(.005)
            assert not joint.busy,joint.message
            joint._player_worker.submit(lambda:None).result(timeout=30);joint.drain()
            assert joint.session.best.template.map_id=='12'
            assert joint.session.best.template.game_floor==floor
            if floor==-1:joint.confirm()
            candidate=joint.session.best
            for source in ('lianghapi','zhanshi'):
                adapter.save_phosphorosis_route('nightmare',{'source':source,'layout':'single'})
                assert not joint._display_notice
                sheet=joint.hud_image
                ghost=b.overlay_images[-1][0]
                stem=f'nightmare12_b{-floor}_{source}'
                imwrite_unicode(OUT/(stem+'_sheet.png'),sheet)
                imwrite_unicode(OUT/(stem+'_ghost.png'),ghost)
                composite=frame.copy();visible=np.any(ghost>16,axis=2)
                composite[visible]=np.rint(frame[visible]*.4+ghost[visible]*.6).astype(np.uint8)
                imwrite_unicode(OUT/(stem+'_alignment.png'),composite)
                asset=_floor_assets(catalog_directory(ROOT,'nightmare'),_packs(ROOT,'nightmare'),source,candidate.template)
                matrix=route_to_roi(candidate.matrix,asset['overlay_matrix'])
                errors=[]
                for player in joint._players:
                    point=np.r_[player['template'],1.]
                    route_point=asset['overlay_matrix']@point
                    errors.append(float(np.max(np.abs(matrix@np.r_[route_point,1.]-candidate.matrix@point))))
                rows.append(dict(floor=floor,source=source,template_to_sheet=asset['sheet_matrix'].tolist(),
                    template_to_overlay=asset['overlay_matrix'].tolist(),route_to_roi=matrix.tolist(),
                    template_to_roi=candidate.matrix.tolist(),players=joint._players,
                    max_coordinate_error_px=max(errors,default=0),locked_map=joint.session.locked_map))
                card=Image.new('RGB',(1200,650),'#17202a');draw=ImageDraw.Draw(card)
                draw.text((20,12),f'噩梦12 · {floor}楼 · '+('凉哈皮' if source=='lianghapi' else '展十'),font=font,fill='white')
                for img,box in ((sheet,(0,58,440,590)),(composite,(450,58,745,590))):
                    pic=Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB));pic.thumbnail(box[2:])
                    card.paste(pic,(box[0]+(box[2]-pic.width)//2,box[1]+(box[3]-pic.height)//2))
                card.save(OUT/(stem+'_review.jpg'),quality=94)
                if floor==-2:cards.append(card)
        board=Image.new('RGB',(1200,1300));board.paste(cards[0],(0,0));board.paste(cards[1],(0,650))
        board.save(OUT/'双版本贴合回放.jpg',quality=94)
        # Render the actual native settings component, using installed inventory.
        from PySide6.QtWidgets import QApplication
        from PySide6.QtGui import QFontDatabase,QFont
        from src.presentation.qt.main_window import MainWindow
        qt=QApplication.instance() or QApplication([])
        QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
        QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyhbd.ttc')
        qt.setFont(QFont('Microsoft YaHei UI',10))
        remote=MemoryRemote();window=MainWindow(remote=remote)
        remote.incoming.append(('state',snapshot(b)));window.show();window.refresh_state()
        window.navigate('route');data=settings_data()
        data['phosphorosis_routes']={d:adapter.phosphorosis_route(d) for d in ('difficulty','nightmare')}
        data['phosphorosis_templates']=adapter.phosphorosis_resources()
        deliver_settings(window,data);settings=window.settings_window
        settings.set_settings_mode('phosphorosis');settings.set_route_difficulty('nightmare')
        qt.processEvents();window.grab().save(str(OUT/'开发端路线设置.png'))
        window.close();qt.processEvents()
        (OUT/'validation.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'replays':len(rows),'max_coordinate_error_px':max(r['max_coordinate_error_px'] for r in rows)}))
    finally:joint.close()


if __name__=='__main__':main()
