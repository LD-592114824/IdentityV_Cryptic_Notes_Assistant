"""Render only the accepted Scale pages against real catalogs and clean images.

Read-only services supply runtime data. Settings are never saved by this tool.
Each DPI/size invocation runs in its own Qt process.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def export():
    import cv2
    from src.config import load_project_config
    from src.scale_store import scale_profile_app_config
    from src.ui_adapter.settings_adapter import SettingsAdapter
    cfg=load_project_config()
    backend=SimpleNamespace(project_config=cfg,_hotkeys=cfg.app['hotkeys'],recognition_profile=SimpleNamespace(key='nightmare'))
    backend._scale_storage_app_config=lambda profile:scale_profile_app_config(cfg.app,profile)
    adapter=SettingsAdapter(backend)
    data={}
    for profile,base,floors in [('nightmare','nightmare_07',['b1','1st','2nd']),('difficulty','map_07',['1st','2nd'])]:
        data[profile]={'settings':adapter.snapshot(profile),'catalog':adapter.scale_selection_catalog(profile),'previews':{}}
        for floor in floors:
            preview=adapter.scale_template_preview(profile,base+'_2nd',floor)
            image=preview.pop('image');filename=f'scale_qa_{base}_{floor}.png'
            cv2.imencode('.png',image)[1].tofile(str(ROOT/'reports'/filename))
            preview['image_file']=filename;data[profile]['previews'][floor]=preview
    (ROOT/'reports'/'scale_qa_data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Exported real Scale records, exact client catalog and floor images without writes')


def render(size):
    import os
    import numpy as np
    from PySide6.QtCore import QTimer,Qt
    from PySide6.QtGui import QFont,QFontDatabase,QImage
    from PySide6.QtWidgets import QApplication,QMainWindow
    from src.presentation.qt.settings_window import SettingsWindow
    source=json.loads((ROOT/'reports'/'scale_qa_data.json').read_text(encoding='utf-8'))
    app=QApplication([])
    QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc');app.setFont(QFont('Microsoft YaHei UI',10))
    parent=QMainWindow()
    class Commands:
        def settings_focus(self,*args):pass
        def settings_request(self,number,action,payload):
            profile=payload.get('profile','nightmare');entry=source[profile]
            data={}
            if action=='snapshot':data={'settings':entry['settings']}
            elif action=='scale_catalog':data={'scale_catalog':entry['catalog']}
            elif action=='scale_preview':
                floor=payload.get('floor') or payload['map_id'].rsplit('_',1)[1]
                preview=dict(entry['previews'][floor]);preview['selected_map_id']=payload['map_id']
                qimage=QImage(str(ROOT/'reports'/preview.pop('image_file'))).convertToFormat(QImage.Format.Format_RGBA8888)
                pixels=np.asarray(qimage.bits(),dtype=np.uint8).reshape(qimage.height(),qimage.bytesPerLine())[:,:qimage.width()*4].reshape(qimage.height(),qimage.width(),4)
                preview['image']=np.ascontiguousarray(pixels[:,:,[2,1,0,3]])
                data={'scale_preview':preview}
            QTimer.singleShot(0,lambda:window.on_result(dict(request_id=number,action=action,ok=True,data=data,message='')))
    window=SettingsWindow(parent,Commands());window.resize(*size);window.show();window.select_page('scale');window.open()
    suffix=f"{size[0]}x{size[1]}_{os.environ.get('QT_SCALE_FACTOR','1').replace('.','_')}"
    if app.platformName()=='windows':suffix+='_windows'
    checks=[]
    def capture(name):
        app.processEvents()
        if size[0]<1040:
            window.scroll.verticalScrollBar().setValue(window.scroll.verticalScrollBar().maximum())
            app.processEvents()
        window.grab().save(str(ROOT/'reports'/f'qt_scale_v2_{name}_{suffix}.png'))
        preview=window.template_preview
        checks.append(dict(state=name,horizontalOverflow=window.scroll.horizontalScrollBar().maximum(),verticalOverflow=window.scroll.verticalScrollBar().maximum(),bodyHeight=window.body.height(),viewportHeight=window.scroll.viewport().height(),formHeight=window.scale_form.geometry().height(),fieldsHeight=window.scale_form.itemAt(0).widget().height(),arrowVisible=preview.left.isVisible() and preview.right.isVisible(),footerVisible=window.footer.isVisible(),previewHeight=preview.height(),clientFieldWidth=window.resolution_edit.width(),imageSize=[preview.image.width(),preview.image.height()],floorLabel=preview.floor_label.text()))
        checks[-1].update(platform=app.platformName(),devicePixelRatio=window.devicePixelRatioF())
        assert window.scroll.horizontalScrollBar().maximum()==0
        assert window.resolution_edit.width()>=170
        assert window.table.horizontalScrollBar().maximum()==0
        for control in (preview.left,preview.right,preview.floor_label,window.scale_edit):
            rectangle=control.rect()
            top=control.mapTo(window.scroll.viewport(),rectangle.topLeft())
            bottom=control.mapTo(window.scroll.viewport(),rectangle.bottomRight())
            assert window.scroll.viewport().rect().contains(top) and window.scroll.viewport().rect().contains(bottom),f'Clipped {control.objectName() or type(control).__name__}: {top}, {bottom}; {checks[-1]}'
    def difficulty():
        window.change_scale_profile('difficulty')
        QTimer.singleShot(150,select_existing)
    def select_existing():
        # Use a genuine installed record with a known map ID, preserving its value.
        for i in range(window.table.topLevelItemCount()):
            group=window.table.topLevelItem(i)
            for j in range(group.childCount()):
                if group.child(j).data(0,Qt.ItemDataRole.UserRole)['map_id']=='map_07_2nd':window.table.setCurrentItem(group.child(j));break
        QTimer.singleShot(150,existing)
    def existing():
        capture('difficulty_existing');window.open_template_viewer();app.processEvents()
        window.scale_viewer.grab().save(str(ROOT/'reports'/f'qt_scale_v2_zoom_{suffix}.png'))
        window.scale_viewer.close();window.browse_scale_floor('previous');QTimer.singleShot(150,first_floor)
    def first_floor():
        capture('difficulty_first');window.new_scale();window.map_edit.setCurrentIndex(window.map_edit.findData('map_07_2nd'));window.resolution_edit.setCurrentIndex(window.resolution_edit.findData('1920x1080'));QTimer.singleShot(150,new_record)
    def new_record():
        capture('difficulty_new');window.resolution_edit.showPopup();app.processEvents()
        window.resolution_edit.view().window().grab().save(str(ROOT/'reports'/f'qt_scale_v2_clients_{suffix}.png'))
        window.resolution_edit.hidePopup();window.change_scale_profile('nightmare');QTimer.singleShot(150,nightmare)
    def nightmare():
        window.new_scale();window.map_edit.setCurrentIndex(window.map_edit.findData('nightmare_07_2nd'));window.resolution_edit.setCurrentIndex(window.resolution_edit.findData('1920x1080'));QTimer.singleShot(150,second_floor)
    def second_floor():
        capture('nightmare_second');window.browse_scale_floor('next');QTimer.singleShot(150,basement)
    def basement():
        capture('nightmare_basement');(ROOT/'reports'/f'scale_visual_checks_{suffix}.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8');window.close();parent.close();app.quit()
    def fail_hook(kind,value,traceback):
        sys.__excepthook__(kind,value,traceback);app.exit(1)
    sys.excepthook=fail_hook
    QTimer.singleShot(200,difficulty);status=app.exec()
    if status:raise SystemExit(status)
    print('PASS: Scale visual captures '+suffix)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--export',action='store_true');parser.add_argument('--size',default='1120x760');args=parser.parse_args()
    export() if args.export else render(tuple(map(int,args.size.split('x'))))
