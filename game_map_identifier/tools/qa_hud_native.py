"""Check real Windows HUD handles without sending keyboard/mouse input."""
import ctypes
from ctypes import wintypes
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtCore import QTimer,Qt
from PySide6.QtWidgets import QApplication,QWidget
from src.presentation.qt.hud_window import HUDHost
from src.ui_adapter.hud_adapter import HUDState


def main():
    app=QApplication([])
    under=QWidget(None,Qt.WindowType.Window|Qt.WindowType.WindowStaysOnTopHint);under.setWindowTitle('HUD native QA');under.resize(600,450);under.move(100,100);under.show();under.activateWindow()
    u=ctypes.windll.user32
    u.GetForegroundWindow.restype=wintypes.HWND
    u.WindowFromPoint.argtypes=[wintypes.POINT];u.WindowFromPoint.restype=wintypes.HWND
    u.GetAncestor.argtypes=[wintypes.HWND,wintypes.UINT];u.GetAncestor.restype=wintypes.HWND
    get=u.GetWindowLongPtrW;get.argtypes=[wintypes.HWND,ctypes.c_int];get.restype=ctypes.c_ssize_t
    commands=SimpleNamespace(hud_action=lambda *a:None,hud_collapse=lambda *a:None,hud_position=lambda *a:None)
    hud=HUDHost(commands);results=[]
    def start():
        results.append(int(u.GetForegroundWindow() or 0))
        hud.set_state(HUDState(revision=1,visible=True,message='Native HUD QA',actions=(('0','confirm'),),width=400,height=300,x=150,y=150,alpha=.82))
        QTimer.singleShot(350,check)
    def check():
        try:
            assert int(u.GetForegroundWindow() or 0)==results[0],'HUD show changed foreground'
            for widget,passive in [(hud.body,True),(hud.header,False),(hud.controls[0][0],False)]:
                style=int(get(int(widget.winId()),-20))
                assert style & 0x08000000,'missing WS_EX_NOACTIVATE'
                assert bool(style & 0x20)==passive,'wrong input transparency'
            rect=wintypes.RECT();u.GetWindowRect(wintypes.HWND(int(hud.body.winId())),ctypes.byref(rect))
            target=u.WindowFromPoint(wintypes.POINT(rect.left+50,rect.top+90))
            assert int(u.GetAncestor(target,2) or 0)==int(under.winId()),f'passive body hit root={int(u.GetAncestor(target,2) or 0)} expected={int(under.winId())} body={int(hud.body.winId())} point={(rect.left+50,rect.top+90)}'
            for widget in (hud.header,hud.controls[0][0]):
                u.GetWindowRect(wintypes.HWND(int(widget.winId())),ctypes.byref(rect))
                target=u.WindowFromPoint(wintypes.POINT((rect.left+rect.right)//2,(rect.top+rect.bottom)//2))
                assert int(u.GetAncestor(target,2) or 0)==int(widget.winId()),'HUD control is not hit-testable'
            print('PASS: Windows NOACTIVATE flags / unchanged foreground / passive body hit-through / active control hit tests')
        except Exception as exc:
            results.append(exc)
        finally:hud.close();under.close();app.quit()
    QTimer.singleShot(250,start);app.exec()
    if len(results)>1:raise results[-1]


if __name__=='__main__':main()
