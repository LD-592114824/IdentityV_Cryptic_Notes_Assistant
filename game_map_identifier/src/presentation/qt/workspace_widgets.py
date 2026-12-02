"""Shared native Qt composition for the approved dual-mode Figma workspace."""
from functools import lru_cache
import json

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon, QPainter, QColor, QPixmap
from PySide6.QtWidgets import QWidget, QFrame, QLabel, QPushButton, QHBoxLayout, QVBoxLayout

from . import theme as t

MODES = {'misfortune': '厄运之女', 'phosphorosis': '磷光症'}
DIFFICULTIES = {'difficulty': '困难', 'nightmare': '噩梦'}
NAVIGATION = (('workbench', '识别工作台', 'locate'), ('hotkeys', '操作与热键', 'keyboard'),
              ('display', '显示与叠加', 'display'), ('route', '路线图', 'route'), ('cache', '存储与缓存', 'storage'))
_manifest = json.loads((t.ASSETS/'settings/manifest.json').read_text(encoding='utf-8'))
_extra = {'keyboard': _manifest['13_2']['导航图标：hotkeys'],
          'route': _manifest['13_2']['导航图标：route'],
          'storage': _manifest['13_2']['导航图标：cache'],
          'mouse': _manifest['13_2']['鼠标按键分组图标'],
          'reset': _manifest['13_2']['恢复默认图标']}

@lru_cache(maxsize=96)
def glyph(name, color=None, size=24):
    """Reuse approved SVGs; tint monochrome masks without changing geometry."""
    if name.endswith(('-mono', '-color')) or name in {'back','trash','pending','layers'}:
        path = t.ASSETS/'modes'/(name+'.svg')
    elif name in _extra:
        path = t.ASSETS/'settings'/_extra[name]
    else:
        path = t.ASSETS/t.ICON[name]
    source = QIcon(str(path)).pixmap(QSize(size*2, size*2))
    if color and not source.isNull():
        painter = QPainter(source)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        painter.fillRect(source.rect(), QColor(color))
        painter.end()
    source.setDevicePixelRatio(2)
    return QIcon(source)

def icon_label(name, size=24, color=None):
    item = QLabel(); item.setFixedSize(size, size)
    item.setPixmap(glyph(name, color, size).pixmap(QSize(size, size)))
    return item

def text(value, role='body', wrap=False):
    item = QLabel(value); item.setObjectName(role); item.setWordWrap(wrap)
    if wrap: item.setMinimumWidth(0)
    return item

def panel(parent=None, horizontal=False, padding=24, gap=16):
    item = QFrame(parent); item.setObjectName('workspacePanel')
    layout = (QHBoxLayout if horizontal else QVBoxLayout)(item)
    layout.setContentsMargins(padding,padding,padding,padding); layout.setSpacing(gap)
    return item, layout

def control(caption, callback=None, icon=None, primary=False):
    item = QPushButton(caption); item.setMinimumHeight(44)
    if icon: item.setIcon(glyph(icon, t.CANVAS if primary else t.SECONDARY, 20)); item.setIconSize(QSize(20,20))
    if primary: item.setProperty('role','primary')
    if callback: item.clicked.connect(lambda _=False: callback())
    return item

def select(item, selected):
    if item.property('selected') != selected:
        item.setProperty('selected',selected); item.style().unpolish(item); item.style().polish(item)

def page_header(title, symbol, callback=None):
    item = QWidget(); row = QHBoxLayout(item); row.setContentsMargins(0,0,0,0); row.setSpacing(16)
    tile = QFrame(); tile.setObjectName('workspaceEmblem'); tile.setFixedSize(48,48)
    center=QHBoxLayout(tile); center.setContentsMargins(12,12,12,12); center.addWidget(icon_label(symbol,24,t.ACCENT))
    row.addWidget(tile)
    labels=QVBoxLayout(); labels.setSpacing(2)
    heading=text(title,'workspaceTitle'); labels.addWidget(heading)
    labels.addWidget(text('从地图识别到路线指引，保持每一步清晰。','muted'))
    row.addLayout(labels,1)
    if callback: row.addWidget(control('返回工作台',callback,'back'))
    item.setMinimumHeight(62)
    return item, row, heading

class ModeSelector(QWidget):
    def __init__(self, on_mode, on_difficulty=None, *, pending=False):
        super().__init__(); row=QHBoxLayout(self); row.setContentsMargins(0,0,0,0); row.setSpacing(16)
        modes, group=panel(horizontal=True,padding=10,gap=8); self.buttons={}; self.difficulties={}
        for key,name in MODES.items():
            item=control(name+(' · 即将开放' if pending and key=='phosphorosis' else ''),lambda k=key:on_mode(k))
            item.setProperty('role','mode'); group.addWidget(item,1); self.buttons[key]=item
        row.addWidget(modes,5)
        if on_difficulty:
            levels, group=panel(horizontal=True,padding=10,gap=8)
            for key,name in DIFFICULTIES.items():
                item=control(name,lambda k=key:on_difficulty(k));item.setProperty('role','mode')
                group.addWidget(item,1);self.difficulties[key]=item
            row.addWidget(levels,3)
        self.update_selection('misfortune','difficulty')

    def update_selection(self, mode, difficulty, enabled=True):
        for key,item in self.buttons.items():
            select(item,key==mode);item.setEnabled(enabled)
            item.setIcon(glyph(key+'-mono', t.CANVAS if key==mode else t.SECONDARY,20));item.setIconSize(QSize(20,20))
        for key,item in self.difficulties.items():select(item,key==difficulty);item.setEnabled(enabled)
