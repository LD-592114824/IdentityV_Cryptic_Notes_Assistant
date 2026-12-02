"""Clean-template presentation; browsing floors never edits the Scale identity."""
from __future__ import annotations

from PySide6.QtCore import Qt, QSize, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap, QPainter, QColor
from PySide6.QtWidgets import (
    QWidget, QFrame, QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QToolButton, QSizePolicy, QSizeGrip,
)

from . import theme as t
from .image_arrays import display_rgb
from .main_window import TitleBar, label


class TemplateImage(QWidget):
    def __init__(self):
        super().__init__()
        self.source = None
        self.message = '选择布局后查看底图'
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(0, 0)
        self.setAccessibleName('布局干净底图')

    def set_image(self, array=None, message=''):
        self.source = None
        self.message = message
        if array is not None:
            rgb = display_rgb(array)
            height, width, channels = rgb.shape
            fmt = QImage.Format.Format_RGBA8888 if channels == 4 else QImage.Format.Format_RGB888
            self.source = QPixmap.fromImage(QImage(rgb.data, width, height, rgb.strides[0], fmt).copy())
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        if self.source is not None:
            # Fit the full image; no capture coordinates or crop participate.
            size = self.source.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap((self.width()-size.width())//2, (self.height()-size.height())//2,
                               size.width(), size.height(), self.source)
        else:
            painter.setPen(QColor(t.SECONDARY))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)


def floor_button(direction, large=False):
    size = 44 if large else 32
    filename = ('zoom_img1.svg' if direction == 'previous' else 'zoom_img2.svg') if large else (
        'current_img8.svg' if direction == 'previous' else 'current_img9.svg')
    item = QToolButton()
    item.setProperty('role', 'scaleFloor')
    item.setIcon(QIcon(str(t.ASSETS/'scale'/filename)))
    item.setIconSize(QSize(size, size))
    item.setFixedSize(size, size)
    item.setToolTip('上一楼层' if direction == 'previous' else '下一楼层')
    item.setAccessibleName(item.toolTip())
    return item


class FloorPreview(QFrame):
    previous = Signal()
    next = Signal()
    enlarge = Signal()

    def __init__(self, large=False):
        super().__init__()
        self.setObjectName('scaleViewer' if large else 'scalePreview')
        col = QVBoxLayout(self)
        col.setContentsMargins(12, 20, 12, 12) if large else col.setContentsMargins(10, 8, 10, 5)
        col.setSpacing(16 if large else 4)
        self.expand_button = None
        if not large:
            self.setMinimumWidth(320)
            self.setFixedHeight(163)
            header = QHBoxLayout()
            header.addWidget(label('干净模板', 'scalePreviewTitle'))
            header.addStretch()
            self.expand_button = QToolButton()
            self.expand_button.setProperty('role', 'scaleExpand')
            self.expand_button.setIcon(QIcon(t.icon_path('maximize')))
            self.expand_button.setIconSize(QSize(14, 14))
            self.expand_button.setFixedSize(28, 26)
            self.expand_button.setAccessibleName('放大干净底图')
            self.expand_button.setToolTip('放大查看当前楼层')
            self.expand_button.clicked.connect(self.enlarge)
            header.addWidget(self.expand_button)
            col.addLayout(header)
        row = QHBoxLayout()
        row.setSpacing(12 if large else 8)
        self.left = floor_button('previous', large)
        self.right = floor_button('next', large)
        self.left.clicked.connect(self.previous)
        self.right.clicked.connect(self.next)
        self.image = TemplateImage()
        if not large:
            self.image.setFixedHeight(96)
        row.addWidget(self.left)
        row.addWidget(self.image, 1)
        row.addWidget(self.right)
        col.addLayout(row, 1)
        self.floor_label = label('请选择布局', 'scaleFloorLabel')
        self.floor_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.floor_label.setFixedHeight(24 if large else 20)
        if large:
            self.floor_label.setProperty('large', True)
        col.addWidget(self.floor_label)
        self.set_preview()

    def set_preview(self, preview=None, message='选择布局后查看底图'):
        valid = preview is not None and preview.get('image') is not None
        self.image.set_image(preview['image'] if valid else None, message)
        self.floor_label.setText(
            f"当前楼层 · {preview['floor_label']}   {preview['floor_index']+1} / {preview['floor_count']}"
            if valid else '加载中' if message=='正在加载…' else '未选择布局' if message=='选择布局后查看底图' else '底图不可用')
        can_switch = valid and preview['floor_count'] > 1
        self.left.setEnabled(can_switch)
        self.right.setEnabled(can_switch)
        if self.expand_button:
            self.expand_button.setEnabled(valid)


class TemplateViewer(QDialog):
    """Nonmodal viewer sharing the parent's current preview and request guards."""
    previous = Signal()
    next = Signal()

    def __init__(self, parent):
        super().__init__(parent, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setObjectName('scaleTemplateViewer')
        self.setWindowTitle('干净模板')
        self.setMinimumSize(480, 420)
        self.resize(620, 560)
        self.setStyleSheet(t.QSS)
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        self.titlebar = TitleBar(self, '干净模板', False)
        self.titlebar.layout().itemAt(0).widget().hide()
        self.titlebar.layout().setContentsMargins(20, 0, 18, 0)
        self.titlebar.setFixedHeight(48)
        col.addWidget(self.titlebar)
        self.preview = FloorPreview(large=True)
        self.preview.previous.connect(self.previous)
        self.preview.next.connect(self.next)
        col.addWidget(self.preview, 1)
        # A resize grip overlays only its own corner, not the main layout.
        self.grip = QSizeGrip(self)
        self.grip.setFixedSize(12, 12)

    def set_preview(self, preview=None, message='正在加载…', map_id=''):
        base = map_id.rsplit('_', 1)[0] if map_id else ''
        title = '干净模板' + (' · '+base if base else '')
        self.setWindowTitle(title)
        self.titlebar.layout().itemAt(1).widget().setText(title)
        self.preview.set_preview(preview, message)

    def resizeEvent(self, event):
        self.grip.move(self.width()-12, self.height()-12)
        super().resizeEvent(event)
