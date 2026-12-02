"""Approved Figma dialog surfaces, shared by the workshop and backend notices."""
from PySide6.QtCore import Qt, QEvent, QTimer, QSize, QUrl
from PySide6.QtGui import QColor, QIcon, QDesktopServices
from PySide6.QtWidgets import (QApplication, QDialog, QFrame, QWidget, QLabel,
    QVBoxLayout, QHBoxLayout, QPushButton, QPlainTextEdit)

from . import theme as t
from .workspace_widgets import text, control, icon_label

STYLE = t.QSS + f"""
QDialog#appDialog {{background:transparent;}}
QFrame#dialogCard {{background:{t.SURFACE};border:1px solid {t.STROKE};border-radius:16px;}}
QFrame#dialogIcon {{background:{t.ACCENT_TINT};border-radius:12px;}}
QFrame#dialogSummary {{background:{t.CANVAS};border-radius:8px;}}
QLabel#dialogTitle {{font-size:22px;font-weight:700;}}
QLabel#dialogBody {{font-size:13px;color:{t.SECONDARY};}}
QLabel#dialogError {{font-size:13px;color:{t.ERROR};}}
QPlainTextEdit {{background:{t.CANVAS};border:1px solid {t.STROKE};border-radius:8px;padding:10px;selection-background-color:{t.ACCENT_TINT};}}
QPushButton[role='draft'] {{min-height:104px;max-height:104px;padding:0;}}
QPushButton[role='draft'][selected='true'] {{background:{t.ACCENT_TINT};border-color:{t.ACCENT};}}
QCheckBox {{spacing:8px;}}
QCheckBox::indicator {{width:16px;height:16px;border:1px solid {t.STROKE};border-radius:4px;background:{t.CANVAS};}}
QCheckBox::indicator:checked {{background:{t.ACCENT};image:url('{(t.ASSETS/'modes/route-tick-mono.svg').as_posix()}');}}
QFrame#appToast {{background:{t.SURFACE_RAISED};border:1px solid {t.ACCENT};border-radius:12px;}}
"""


def dialog_icon(name, size=24):
    path=t.ASSETS/'dialogs'/(name+'.svg')
    if not path.is_file():return icon_label(name,size,t.ACCENT)
    label=QLabel();label.setFixedSize(size,size)
    label.setPixmap(QIcon(str(path)).pixmap(QSize(size,size)))
    return label


def commands_for(widget):
    while widget is not None:
        if getattr(widget,'commands',None) is not None:return widget.commands
        if getattr(widget,'host',None) is not None and getattr(widget.host,'commands',None):return widget.host.commands
        widget=widget.parentWidget()


def restore_focus(owner):
    commands=commands_for(owner)
    if commands:
        modal=QApplication.activeModalWidget()
        window=owner.window()
        settings=getattr(window,'current_section','workbench')!='workbench'
        commands.settings_focus(bool(modal or settings))


class AppDialog(QDialog):
    """Parented native dialog with a real dark surface, scrim and safe focus."""
    def __init__(self,parent,title,icon='info',width=520):
        super().__init__(parent)
        self.owner=parent;self.busy=False;self.setWindowTitle(title);self.setObjectName('appDialog')
        self.setWindowFlags(Qt.WindowType.Dialog|Qt.WindowType.FramelessWindowHint)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet(STYLE);self.setFixedWidth(width)
        outer=QVBoxLayout(self);outer.setContentsMargins(0,0,0,0)
        self.card=QFrame();self.card.setObjectName('dialogCard');outer.addWidget(self.card)
        self.layout_=QVBoxLayout(self.card);self.layout_.setContentsMargins(32,32,32,32);self.layout_.setSpacing(16)
        header=QHBoxLayout();tile=QFrame();tile.setObjectName('dialogIcon');tile.setFixedSize(56,56)
        tile_layout=QHBoxLayout(tile);tile_layout.setContentsMargins(14,14,14,14);tile_layout.addWidget(dialog_icon(icon,28))
        header.addWidget(tile);header.addStretch();self.close_button=QPushButton();self.close_button.setAccessibleName('关闭对话框');self.close_button.setProperty('role','chrome')
        self.close_button.setIcon(QIcon(str(t.ASSETS/'dialogs/close.svg')));self.close_button.setIconSize(QSize(24,24));self.close_button.setFixedSize(32,32);self.close_button.clicked.connect(self.reject);header.addWidget(self.close_button);self.layout_.addLayout(header)
        self.heading=text(title,'dialogTitle',True);self.heading.setTextFormat(Qt.TextFormat.PlainText);self.layout_.addWidget(self.heading)
        self.body=QVBoxLayout();self.body.setSpacing(16);self.layout_.addLayout(self.body)
        self.error=text('','dialogError',True);self.error.setTextFormat(Qt.TextFormat.PlainText);self.error.hide();self.layout_.addWidget(self.error)
        self.actions=QHBoxLayout();self.actions.setSpacing(12);self.layout_.addLayout(self.actions)
        self.scrim=None;self.initial_focus=None
        self.finished.connect(self._finished)

    def paragraph(self,message,role='dialogBody'):
        label=text(message,role,True);label.setTextFormat(Qt.TextFormat.PlainText);self.body.addWidget(label);return label

    def buttons(self,cancel='取消',confirm=None,callback=None,destructive=False):
        self.actions.addStretch();self.cancel_button=control(cancel,self.reject);self.cancel_button.setMinimumWidth(110);self.cancel_button.setDefault(True);self.cancel_button.setAutoDefault(False);self.actions.addWidget(self.cancel_button)
        self.initial_focus=self.cancel_button
        if confirm:
            self.confirm_button=control(confirm,callback or self.accept,primary=not destructive);self.confirm_button.setMinimumWidth(150);self.confirm_button.setAutoDefault(False)
            if destructive:self.confirm_button.setProperty('role','destructive')
            self.actions.addWidget(self.confirm_button)
        return getattr(self,'confirm_button',None)

    def set_error(self,message):
        self.error.setText(str(message));self.error.setVisible(bool(message));self.adjustSize()

    def set_failure(self,message,details):
        self.set_error(message)
        if not hasattr(self,'failure_details'):
            self.failure_toggle=control('查看详细信息');self.layout_.insertWidget(self.layout_.count()-1,self.failure_toggle)
            self.failure_details=QPlainTextEdit();self.failure_details.setReadOnly(True);self.failure_details.setFixedHeight(100);self.failure_details.hide();self.layout_.insertWidget(self.layout_.count()-1,self.failure_details)
            self.failure_copy=control('复制详情');self.failure_copy.hide();self.layout_.insertWidget(self.layout_.count()-1,self.failure_copy)
            def expand():
                visible=not self.failure_details.isVisible();self.failure_details.setVisible(visible);self.failure_copy.setVisible(visible);self.failure_toggle.setText('收起详情' if visible else '查看详细信息');self.adjustSize()
            self.failure_toggle.clicked.connect(expand);self.failure_copy.clicked.connect(lambda:QApplication.clipboard().setText(self.failure_details.toPlainText()))
        self.failure_details.setPlainText(str(details));self.adjustSize()

    def set_busy(self,busy=True):
        self.busy=busy;self.close_button.setVisible(not busy)

    def reject(self):
        if not self.busy:super().reject()

    def closeEvent(self,event):
        if self.busy:event.ignore()
        else:super().closeEvent(event)

    def showEvent(self,event):
        window=self.owner.window()
        if self.scrim is None:
            self.scrim=QWidget(window);self.scrim.setObjectName('modalScrim');self.scrim.setStyleSheet('QWidget#modalScrim {background:rgba(0,0,0,158);}')
            self.scrim.setGeometry(window.rect());self.scrim.show();self.scrim.raise_();window.installEventFilter(self)
        self.adjustSize();self.move(window.mapToGlobal(window.rect().center())-self.rect().center())
        commands=commands_for(self.owner)
        if commands:commands.settings_focus(True)
        super().showEvent(event)
        if self.initial_focus:self.initial_focus.setFocus(Qt.FocusReason.OtherFocusReason)

    def eventFilter(self,watched,event):
        if self.scrim and event.type()==QEvent.Type.Resize:self.scrim.setGeometry(watched.rect())
        return False

    def _finished(self,_):
        if self.scrim:
            self.owner.window().removeEventFilter(self);self.scrim.hide();self.scrim.deleteLater();self.scrim=None
        QTimer.singleShot(0,self.owner,lambda:restore_focus(self.owner))


def notice(parent,title,message,details='',*,retry=None,retry_label='重试',icon='warning'):
    """Nonblocking to the Qt event loop; retains the originating editor on failure."""
    dialog=AppDialog(parent,title,icon)
    dialog.paragraph(message)
    if details:
        toggle=control('查看详细信息');dialog.body.addWidget(toggle)
        detail=QPlainTextEdit(str(details));detail.setReadOnly(True);detail.setFixedHeight(124);detail.hide();dialog.body.addWidget(detail)
        copy=control('复制详情');copy.hide();dialog.body.addWidget(copy)
        def expand():
            visible=not detail.isVisible();detail.setVisible(visible);copy.setVisible(visible);toggle.setText('收起详情' if visible else '查看详细信息');dialog.adjustSize()
        toggle.clicked.connect(expand)
        copy.clicked.connect(lambda:(QApplication.clipboard().setText(str(details)),copy.setText('已复制')))
        dialog.detail=detail;dialog.detail_toggle=toggle;dialog.copy_button=copy
    dialog.buttons('关闭提示',retry_label if retry else None)
    if retry:dialog.accepted.connect(lambda:QTimer.singleShot(0,retry))
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dialog.open();return dialog


class Toast(QFrame):
    def __init__(self,parent,message,detail='',path=None):
        super().__init__(parent);self.setObjectName('appToast');self.setStyleSheet(STYLE)
        row=QHBoxLayout(self);row.setContentsMargins(16,14,16,14);row.setSpacing(12);row.addWidget(dialog_icon('check',24))
        col=QVBoxLayout();col.addWidget(text(message));sub=text(detail,'secondary',True);sub.setTextFormat(Qt.TextFormat.PlainText);col.addWidget(sub);row.addLayout(col,1)
        if path:row.addWidget(control('打开文件夹',lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))))
        self.setFixedWidth(min(568,max(320,parent.width()-40)));self.adjustSize();self.move(max(12,parent.width()-self.width()-24),max(12,parent.height()-self.height()-24));self.show();self.raise_()
        QTimer.singleShot(6500,self.deleteLater)


def backend_notice(parent,payload):
    title=str(payload.get('title','操作未完成'));detail=str(payload.get('message',''))
    if '楼层' in detail:heading='未能识别当前楼层';message='请确认游戏地图和右侧楼层页签完整显示，再重试。本次尚未更新定位。'
    elif '没有' in title or '无法对齐' in title:heading='还没有可用的地图截图';message=detail
    elif '保存' in title:heading='设置尚未保存成功';message='请检查磁盘空间和文件夹权限，返回原界面重新保存。'
    elif '切换' in title:heading='这个模式暂时无法启用';message='所需识别资源未能载入，请检查安装文件是否完整。'
    elif '冲突' in title:heading='这个快捷键已被使用';message=detail
    else:heading=title;message=detail if payload.get('level')=='info' else '本次操作未完成，请返回原界面检查后重试。'
    return notice(parent,heading,message,detail if detail!=message else '',icon='info' if payload.get('level')=='info' else 'warning')
