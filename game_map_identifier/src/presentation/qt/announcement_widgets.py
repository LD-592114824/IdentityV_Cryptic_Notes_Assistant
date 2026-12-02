"""Shared native controls and original SVG exports from the approved Figma UI."""
from __future__ import annotations

import json
import math

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QIcon, QTransform, QTextBlockFormat, QTextCursor
from PySide6.QtWidgets import QLabel, QTextEdit, QToolButton, QSizePolicy

from . import theme as t

ASSETS = t.ASSETS / "announcements"
MANIFEST = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))


def asset(state: str, slot: str) -> QIcon:
    return QIcon(str(ASSETS / MANIFEST[state][slot]["file"]))


class AnnouncementButton(QToolButton):
    """40px toolbar entrance; the dot means an available newer version."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("role", "announcementEntry")
        self.setFixedSize(40, 40)
        self.setIconSize(QSize(20, 20))
        self.setAccessibleName("公告与更新")
        self.dot = QLabel(self)
        self.dot.setFixedSize(6, 6)
        self.dot.move(28, 4)
        self.dot.setPixmap(asset("entry", "img").pixmap(QSize(6, 6)))
        self.dot.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.set_update_available(False)

    def set_update_available(self, available: bool):
        self.setProperty("updatesAvailable", available)
        self.setIcon(asset("entry", "imgFrame") if available else asset("available", "imgFrame4"))
        self.dot.setVisible(available)
        self.setToolTip("公告与更新 · 有新版本" if available else "公告与更新")
        self.style().unpolish(self)
        self.style().polish(self)


class IconLabel(QLabel):
    """SVG-based status glyph; the loading state rotates the original asset."""
    def __init__(self, state: str, slot: str, size: int, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.size = size
        self.angle = 0
        self.timer = QTimer(self)
        self.timer.setInterval(80)
        self.timer.timeout.connect(self._spin)
        self.set_asset(state, slot)

    def set_asset(self, state: str, slot: str, animated=False):
        key = (state, slot, animated)
        if getattr(self, "_asset_key", None) == key:
            return
        self._asset_key = key
        self.timer.stop()
        self.angle = 0
        # The exported glyph is 20px; larger Figma slots add breathing room.
        glyph_size = min(self.size, 20)
        self.original = asset(state, slot).pixmap(QSize(glyph_size, glyph_size))
        self.setPixmap(self.original)
        if animated:
            self.timer.start()

    def _spin(self):
        if not self.isVisible():
            return
        self.angle = (self.angle + 24) % 360
        rotated = self.original.transformed(QTransform().rotate(self.angle), Qt.TransformationMode.SmoothTransformation)
        self.setPixmap(rotated)


class BodyText(QTextEdit):
    """Selectable plain text with the Figma 14px / 24px paragraph rhythm."""
    def __init__(self, text: str, parent=None):
        super().__init__(parent)
        self.setObjectName("announcementParagraph")
        self.setReadOnly(True)
        self.setAcceptRichText(False)
        self.setFrameShape(QTextEdit.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        font = self.font()
        font.setPixelSize(14)
        self.setFont(font)
        self.setPlainText(text)
        self.document().setDocumentMargin(0)
        cursor = QTextCursor(self.document())
        cursor.select(QTextCursor.SelectionType.Document)
        fmt = QTextBlockFormat()
        fmt.setLineHeight(24, QTextBlockFormat.LineHeightTypes.FixedHeight.value)
        cursor.mergeBlockFormat(fmt)
        self.document().documentLayout().documentSizeChanged.connect(self._fit_height)
        self._fit_height()

    def _fit_height(self, *_):
        height = max(24, math.ceil(self.document().size().height()))
        if height != self.height():
            self.setFixedHeight(height)

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self.document().setTextWidth(max(1, self.viewport().width()))
        self._fit_height()
