"""Exercise actual Win32 enumeration policy, not a stubbed window resolver."""
from types import SimpleNamespace

import pytest
from src import capture


class FakeWindows:
    def __init__(self, titles):
        self.titles = titles

    def IsWindowVisible(self, hwnd): return True
    def IsIconic(self, hwnd): return False
    def GetWindowTextLengthW(self, hwnd): return len(self.titles[hwnd])
    def GetWindowTextW(self, hwnd, buffer, length): buffer.value = self.titles[hwnd]
    def GetWindowThreadProcessId(self, hwnd, pid): pid._obj.value = hwnd
    def EnumWindows(self, callback, parameter):
        for hwnd in self.titles:
            callback(hwnd, parameter)


@pytest.mark.parametrize('title', ['第五人格摸金助手', '管理员: 第五人格地图识别工具（管理员）',
                                  '第五人格摸金工具', 'Identity V SampleLabeler'])
def test_larger_assistant_window_never_supplies_game_client_size(monkeypatch, title):
    monkeypatch.setattr(capture.ctypes, 'windll', SimpleNamespace(user32=FakeWindows({1:title, 2:'第五人格'})))
    monkeypatch.setattr(capture, '_client_rect_for_window',
                        lambda hwnd: (0,0,2560,1440) if hwnd==1 else (100,80,1280,720))
    target = capture._find_game_client_window({})
    assert target.hwnd == 2
    assert target.size == (1280,720)


def test_assistant_alone_is_not_a_game_and_custom_exclusions_survive(monkeypatch):
    windows=FakeWindows({1:'第五人格摸金助手', 2:'第五人格回放预览'})
    monkeypatch.setattr(capture.ctypes, 'windll', SimpleNamespace(user32=windows))
    monkeypatch.setattr(capture, '_client_rect_for_window', lambda hwnd:(0,0,2560,1440))
    assert capture._find_game_client_window({'game_window_excluded_title_fragments':['回放预览']}) is None
