"""Exercise real Windows choice hit surfaces, callbacks and no-activation."""
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from PySide6.QtCore import QTimer,Qt,QPoint
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication,QWidget,QPushButton
from src.presentation.qt.hud_window import HUDHost
from src.ui_adapter.hud_adapter import QtHUDAdapter
from src.config import load_project_config
from src.gui import GameMapIdentifierGUI,load_entry_template
from src.nightmare_layout_catalog import NIGHTMARE_AMBIGUOUS_STRUCTURES


def main():
    output = Path(sys.argv[1])
    output.mkdir(parents=True,exist_ok=True)
    app=QApplication([])
    under=QWidget(None,Qt.WindowType.Window|Qt.WindowType.WindowStaysOnTopHint)
    under.setWindowTitle('HUD choice acceptance');under.resize(820,950);under.move(70,50);under.show();under.activateWindow()
    u=ctypes.windll.user32
    u.GetForegroundWindow.restype=wintypes.HWND
    u.WindowFromPoint.argtypes=[wintypes.POINT];u.WindowFromPoint.restype=wintypes.HWND
    u.GetAncestor.argtypes=[wintypes.HWND,wintypes.UINT];u.GetAncestor.restype=wintypes.HWND
    get=u.GetWindowLongPtrW;get.argtypes=[wintypes.HWND,ctypes.c_int];get.restype=ctypes.c_ssize_t
    source=object.__new__(GameMapIdentifierGUI);source.project_config=load_project_config(root_dir=ROOT)
    source._active_ambiguous_map_ids=NIGHTMARE_AMBIGUOUS_STRUCTURES
    sheet,regions=source._make_ambiguous_entry_contact_sheet()
    image=load_entry_template(source.project_config.app,'nightmare_17')
    pending=[];selected=[]
    project=SimpleNamespace(app=dict(source.project_config.app,cheatsheet_width=600,cheatsheet_height=790,cheatsheet_x=110,cheatsheet_y=70),maps={})
    owner=SimpleNamespace(project_config=project,winfo_screenwidth=lambda:1920,winfo_screenheight=lambda:1080,after_idle=pending.append)
    adapter=QtHUDAdapter(owner,project)
    adapter.show_image_confirmation_with_choices(image,'识别置信度 0.255\n当前侧门结构是否正确？',sheet,regions,title='请选择地图',yes_text='是，结构正确（Return）',no_text='否，重新识别',on_yes=lambda:None,on_no=lambda:None,on_choice=selected.append)
    content=adapter._last_content
    commands=SimpleNamespace(hud_action=adapter.invoke,hud_collapse=lambda *a:None,hud_position=lambda *a:None)
    hud=HUDHost(commands);report={'success':False};errors=[];foreground=[]

    def start():
        foreground.append(int(u.GetForegroundWindow() or 0))
        hud.set_state(adapter.state)
        QTimer.singleShot(400,check)

    def check():
        try:
            assert int(u.GetForegroundWindow() or 0)==foreground[0], 'HUD stole foreground'
            checks=0
            for index,(map_id,_region) in enumerate(regions):
                if index:
                    adapter.restore_content(content);hud.set_state(adapter.state)
                    app.processEvents();hud.place_controls();app.processEvents()
                choices=[item for item in hud.controls if item[2] is not None]
                assert len(choices)==len(regions)
                for control,_slot,_rect in choices:
                    flags=int(get(int(control.winId()),-20))
                    assert flags & 0x08000000 and not flags & 0x20
                    bounds=wintypes.RECT();u.GetWindowRect(wintypes.HWND(int(control.winId())),ctypes.byref(bounds))
                    for fx,fy in ((.15,.15),(.5,.5),(.85,.85)):
                        point=wintypes.POINT(round(bounds.left+(bounds.right-bounds.left)*fx),round(bounds.top+(bounds.bottom-bounds.top)*fy))
                        target=u.WindowFromPoint(point)
                        assert int(u.GetAncestor(target,2) or 0)==int(control.winId()), f'{map_id} example is not natively hit-testable'
                        checks+=1
                control=choices[index][0];button=control.findChild(QPushButton)
                assert button.geometry()==control.rect()
                # Send Qt test events only to our acceptance widget. No global
                # mouse movement or input is delivered to the game/other apps.
                QTest.mouseClick(button,Qt.MouseButton.LeftButton,pos=QPoint(button.width()//2,max(4,button.height()//5)))
                assert len(pending)==1;pending.pop()()
                assert selected[-1]==map_id
            assert selected==list(NIGHTMARE_AMBIGUOUS_STRUCTURES)
            assert int(u.GetForegroundWindow() or 0)==foreground[0]
            report.update(success=True,selected_maps=selected,native_example_hit_tests=checks,
                          noactivate_and_focus_preserved=True,full_image_area_clickable=True)
        except Exception:
            import traceback
            errors.append(traceback.format_exc());report['error']=errors[-1]
        finally:
            hud.close();under.close();app.quit()
    QTimer.singleShot(200,start);app.exec()
    (output/'native_choice_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))
    return 0 if report['success'] else 1


if __name__=='__main__':
    raise SystemExit(main())
