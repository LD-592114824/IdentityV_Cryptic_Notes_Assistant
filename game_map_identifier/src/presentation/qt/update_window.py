"""Approved Figma announcement workbench, backed by the signed update service."""
from __future__ import annotations

from datetime import datetime
import os
import json
import threading

from PySide6.QtCore import QEvent, QSize, Qt, Signal, QObject, QTimer
from PySide6.QtWidgets import (
    QDialog, QWidget, QFrame, QLabel, QVBoxLayout, QHBoxLayout, QScrollArea,
    QStackedWidget, QPushButton, QToolButton, QGraphicsOpacityEffect,
)
from ...distribution import VERSION, install_root
from ...software_updates import fetch_envelope, version_tuple, download_installer, launch_update
from . import theme as t
from .main_window import TitleBar, label, rule
from .announcement_widgets import asset, IconLabel, BodyText


class Events(QObject):
    result = Signal(object)
    downloaded = Signal(object)
    progress = Signal(int)


class AnnouncementTitleBar(TitleBar):
    def __init__(self, window):
        # Reuse the workbench's native drag behavior with the announcement chrome.
        QWidget.__init__(self)
        self.window = window
        self._drag = None
        self.setObjectName("announcementTitlebar")
        self.setFixedHeight(40)
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 0, 8, 0)
        row.setSpacing(8)
        row.addWidget(IconLabel("available", "imgFrame2", 16))
        row.addWidget(label("公告与更新", "brand"))
        row.addStretch()
        close = QToolButton()
        close.setProperty("role", "announcementChrome")
        close.setIcon(asset("available", "imgFrame1"))
        close.setIconSize(QSize(20, 20))
        close.setFixedSize(32, 32)
        close.setToolTip("收起公告窗口")
        close.setAccessibleName("收起公告窗口")
        close.clicked.connect(window.hide)
        row.addWidget(close)

    def mouseDoubleClickEvent(self, event):  # noqa: N802
        QWidget.mouseDoubleClickEvent(self, event)


class UpdateWindow(QDialog):
    """Network work remains in worker threads; every widget update is a Qt slot."""
    def __init__(self, parent):
        super().__init__(parent)
        self.owner = parent
        self.setObjectName("releaseDialog")
        self.setWindowTitle("公告与更新")
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setMinimumSize(560, 500)
        self.resize(680, 562)
        self.setStyleSheet(t.QSS)
        root = install_root()
        release_file = root / "release.json"
        config_file = root / "update_config.json"
        self.current_version = json.loads(release_file.read_text(encoding="utf-8-sig"))["version"] if release_file.exists() else VERSION
        self.config = json.loads(config_file.read_text(encoding="utf-8-sig")) if config_file.exists() else {}
        self.envelope = None
        self.busy = False
        self.phase = "checking"
        self.last_error = ""
        self._notes_key = None
        self._download_percent = 0
        self.events = Events(self)
        self.events.result.connect(self._checked)
        self.events.downloaded.connect(self._downloaded)
        self.events.progress.connect(self._progressed)
        self._build()
        self._shade = QWidget(self.owner)
        self._shade.setObjectName("announcementDimmer")
        self._shade.setStyleSheet("background:rgba(18,23,29,174); border:none")
        self._shade.hide()
        self.owner.installEventFilter(self)
        self._set_phase("checking" if self.config.get("feed_url") else "offline")
        if self.config.get("feed_url"):
            QTimer.singleShot(5000, lambda: self.check(False))

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = QFrame()
        self.canvas.setObjectName("announcementCanvas")
        layout.addWidget(self.canvas)
        root = QVBoxLayout(self.canvas)
        root.setContentsMargins(1, 1, 1, 1)
        root.setSpacing(0)
        root.addWidget(AnnouncementTitleBar(self))

        hero = QWidget()
        hero.setFixedHeight(108)
        col = QVBoxLayout(hero)
        col.setContentsMargins(24, 24, 24, 24)
        col.setSpacing(8)
        heading = QHBoxLayout()
        heading.setSpacing(12)
        self.status_icon = IconLabel("available", "imgFrame2", 24)
        heading.addWidget(self.status_icon)
        self.status = label("", "announcementTitle")
        heading.addWidget(self.status)
        heading.addStretch()
        self.check_button = QToolButton()
        self.check_button.setProperty("role", "announcementChrome")
        self.check_button.setFixedSize(32, 32)
        self.check_button.setIcon(asset("available", "imgFrame"))
        self.check_button.setIconSize(QSize(20, 20))
        self.check_button.setToolTip("检查更新")
        self.check_button.setAccessibleName("检查更新")
        self.check_opacity = QGraphicsOpacityEffect(self.check_button)
        self.check_button.setGraphicsEffect(self.check_opacity)
        self.check_button.clicked.connect(lambda: self.check(True))
        heading.addWidget(self.check_button)
        col.addLayout(heading)
        meta = QHBoxLayout()
        meta.setSpacing(8)
        meta.addWidget(label(f"当前 {self.current_version}", "announcementMeta"))
        self.version_arrow = IconLabel("available", "imgFrame3", 14)
        meta.addWidget(self.version_arrow)
        self.new_version = label("", "announcementVersion")
        meta.addWidget(self.new_version)
        meta.addStretch()
        self.published_date = label("正式版", "announcementMuted")
        meta.addWidget(self.published_date)
        col.addLayout(meta)
        root.addWidget(hero)
        root.addWidget(rule())

        self.body = QStackedWidget()
        self.body.setObjectName("announcementBody")
        self.body.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        article = QWidget()
        content = QVBoxLayout(article)
        content.setContentsMargins(24, 20, 24, 20)
        content.setSpacing(16)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(IconLabel("available", "imgFrame4", 16))
        row.addWidget(label("更新内容", "announcementSection"))
        row.addStretch()
        row.addWidget(label("正式发布", "announcementMuted"))
        content.addLayout(row)
        self.scroll = QScrollArea()
        self.scroll.setObjectName("announcementScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content.addWidget(self.scroll, 1)
        self.body.addWidget(article)
        self.empty = QWidget()
        empty = QVBoxLayout(self.empty)
        empty.setContentsMargins(24, 20, 24, 20)
        empty.setSpacing(16)
        empty.addStretch()
        self.empty_icon = IconLabel("checking", "imgFrame3", 32)
        empty.addWidget(self.empty_icon, 0, Qt.AlignmentFlag.AlignHCenter)
        self.empty_title = label("", "announcementSection")
        self.empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty.addWidget(self.empty_title)
        self.empty_hint = label("", "announcementBodyText")
        self.empty_hint.setWordWrap(True)
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty.addWidget(self.empty_hint)
        empty.addStretch()
        self.body.addWidget(self.empty)
        root.addWidget(self.body, 1)
        root.addWidget(rule())

        self.footer = QStackedWidget()
        self.footer.setFixedHeight(124)
        normal = QWidget()
        box = QVBoxLayout(normal)
        box.setContentsMargins(24, 16, 24, 16)
        box.setSpacing(16)
        info = QWidget()
        info.setFixedHeight(20)
        inf = QHBoxLayout(info)
        inf.setContentsMargins(0, 0, 0, 0)
        inf.setSpacing(8)
        self.info_icon = IconLabel("available", "imgFrame7", 16)
        inf.addWidget(self.info_icon)
        self.info = label("", "announcementMeta")
        inf.addWidget(self.info)
        inf.addStretch()
        self.package_size = label("", "announcementMuted")
        inf.addWidget(self.package_size)
        box.addWidget(info)
        actions = QWidget()
        actions.setFixedHeight(40)
        row = QHBoxLayout(actions)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)
        self.install_hint = label("", "announcementMuted")
        row.addWidget(self.install_hint)
        row.addStretch()
        self.later = QPushButton("稍后")
        self.later.setProperty("role", "announcementSecondary")
        self.later.setFixedSize(88, 40)
        self.later.clicked.connect(self.hide)
        row.addWidget(self.later)
        self.update_button = QPushButton("下载并更新")
        self.update_button.setProperty("role", "announcementPrimary")
        self.update_button.setFixedSize(160, 40)
        self.update_button.setIconSize(QSize(20, 20))
        self.update_button.clicked.connect(self._primary_action)
        row.addWidget(self.update_button)
        box.addWidget(actions)
        box.addStretch()
        self.footer.addWidget(normal)

        transfer = QWidget()
        box = QVBoxLayout(transfer)
        box.setContentsMargins(24, 16, 24, 16)
        box.setSpacing(8)
        progress_header = QWidget()
        progress_header.setFixedHeight(20)
        row = QHBoxLayout(progress_header)
        row.setContentsMargins(0, 0, 0, 0)
        self.progress_title = label("", "announcementProgressLabel")
        row.addWidget(self.progress_title)
        row.addStretch()
        self.progress_size = label("", "announcementMeta")
        row.addWidget(self.progress_size)
        box.addWidget(progress_header)
        from PySide6.QtWidgets import QProgressBar
        self.progress = QProgressBar()
        self.progress.setObjectName("announcementProgress")
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(4)
        box.addWidget(self.progress)
        transfer_actions = QWidget()
        transfer_actions.setFixedHeight(40)
        row = QHBoxLayout(transfer_actions)
        row.setContentsMargins(0, 0, 0, 0)
        self.transfer_hint = label("", "announcementMeta")
        row.addWidget(self.transfer_hint)
        row.addStretch()
        self.collapse = QPushButton("收起")
        self.collapse.setProperty("role", "announcementSecondary")
        self.collapse.setFixedSize(88, 40)
        self.collapse.clicked.connect(self.hide)
        row.addWidget(self.collapse)
        box.addWidget(transfer_actions)
        box.addStretch()
        self.footer.addWidget(transfer)
        root.addWidget(self.footer)

    def _show_announcement(self, announcement):
        if announcement == self._notes_key:
            return
        self._notes_key = announcement
        old = self.scroll.takeWidget()
        if old is not None:
            old.deleteLater()
        document = QWidget()
        document.setObjectName("announcementDocument")
        col = QVBoxLayout(document)
        col.setContentsMargins(0, 0, 8, 0)
        col.setSpacing(16)
        # Plain text remains plain text. Short section headings are layout only;
        # signed server content is neither HTML nor executable markup.
        for block in str(announcement).strip().split("\n\n"):
            lines = block.splitlines()
            if not lines:
                continue
            title = lines[0].strip()
            has_heading = len(lines) > 1 and 0 < len(title) <= 24 and not title.startswith(("-", "*", "•"))
            if has_heading:
                section = QWidget()
                layout = QVBoxLayout(section)
                layout.setContentsMargins(0, 0, 0, 0)
                layout.setSpacing(4)
                header = QHBoxLayout()
                header.setSpacing(8)
                slot = "imgFrame5" if "下载" in title or "更新体验" in title else "imgFrame6" if "提醒" in title else "imgFrame4"
                header.addWidget(IconLabel("available", slot, 16))
                caption = label(title, "announcementSection")
                caption.setWordWrap(True)
                header.addWidget(caption, 1)
                layout.addLayout(header)
                layout.addWidget(BodyText("\n".join(lines[1:])))
                col.addWidget(section)
            else:
                col.addWidget(BodyText(block))
        if not str(announcement).strip():
            col.addWidget(BodyText("当前版本暂无公告内容。"))
        col.addStretch()
        self.scroll.setWidget(document)

    def _has_update(self):
        return bool(self.envelope and version_tuple(self.envelope["release"]["version"]) > version_tuple(self.current_version))

    def _set_phase(self, phase):
        self.phase = phase
        names = {
            "available": "发现新版本", "checking": "正在检查更新",
            "latest": "已是最新版本", "downloading": "正在下载更新",
            "verifying": "正在校验安装包", "offline": "检查未完成", "failed": "下载未完成",
        }
        self.status.setText(names[phase])
        self.status_icon.set_asset(phase, "imgFrame2" if phase == "available" else "imgFrame3", phase == "checking")
        self.status.setToolTip(self.last_error)
        transfer = phase in ("downloading", "verifying")
        self.check_button.setEnabled(not self.busy and phase not in ("checking", "downloading", "verifying"))
        self.check_opacity.setOpacity(1 if self.check_button.isEnabled() else .35)
        self.footer.setCurrentIndex(1 if transfer else 0)
        self.version_arrow.setVisible(self._has_update())
        self.new_version.setVisible(self._has_update())
        release = self.envelope["release"] if self.envelope else {}
        self.new_version.setText(f"新版 {release.get('version', '')}")
        published = release.get("published_at", "")
        try:
            published = datetime.fromisoformat(published.replace("Z", "+00:00")).astimezone().strftime("%Y.%m.%d")
        except (ValueError, AttributeError):
            published = str(published)[:10]
        self.published_date.setText(published or "正式版")
        self.package_size.setText(f"{release.get('size', 0) / 1024**2:.0f} MiB" if self._has_update() else "")
        if phase in ("checking", "offline"):
            self.body.setCurrentIndex(1)
            self.empty_icon.set_asset(phase, "imgFrame3", phase == "checking")
            self.empty_title.setText("正在获取最新公告" if phase == "checking" else "暂时无法连接更新服务")
            self.empty_hint.setText("连接成功后将在这里显示更新内容。" if phase == "checking" else "检查网络后重试，当前版本仍可正常使用。")
            self.empty_hint.setToolTip(self.last_error)
        else:
            self.body.setCurrentIndex(0)
            self._show_announcement(release.get("announcement", ""))
        if transfer:
            self.progress_title.setText(f"下载中 · {self._download_percent}%" if phase == "downloading" else "下载完成 · 校验中")
            size = release.get("size", 0) / 1024**2
            self.progress_size.setText(f"约 {size * self._download_percent / 100:.0f} / {size:.0f} MiB" if phase == "downloading" else f"{size:.0f} / {size:.0f} MiB")
            self.transfer_hint.setText("完成后将关闭软件并安装新版。" if phase == "downloading" else "校验通过后将退出软件并安装。")
            return
        self.install_hint.setText("建议在本局结束后更新" if phase in ("available", "failed") else "")
        self.later.setText("稍后" if phase in ("available", "failed") else "关闭")
        self.info.setToolTip(self.last_error)
        self.info.setStyleSheet(f"color:{t.ERROR if phase == 'failed' else t.SECONDARY}")
        captions = {"available": "下载并更新", "failed": "重试下载", "offline": "重试检查", "checking": "检查中…", "latest": "已是最新版"}
        self.update_button.setText(captions[phase])
        button_slot = "imgFrame8" if phase in ("available", "latest", "failed") else "imgFrame5"
        self.update_button.setIcon(asset(phase, button_slot))
        self.update_button.setEnabled(not self.busy and phase in ("available", "offline", "failed"))
        info = {
            "available": ("available", "imgFrame7", "下载后自动校验安装包"),
            "latest": ("latest", "imgFrame7", "可随时在这里查看最新公告"),
            "checking": ("checking", "imgFrame4", "正在连接更新服务…"),
            "offline": ("offline", "imgFrame4", "当前版本仍可正常使用"),
            "failed": ("failed", "imgFrame3", "更新未完成，可重试；当前版本继续运行"),
        }
        state, slot, text = info[phase]
        self.info_icon.set_asset(state, slot)
        self.info.setText(text)

    def _primary_action(self):
        self.check(True) if self.phase == "offline" else self.download()

    def open_panel(self):
        self.show()
        self.raise_()
        self.activateWindow()
        if not self.busy:
            self.check(True)

    def check(self, manual):
        if self.busy:
            return
        if not self.config.get("feed_url"):
            self.last_error = "正式更新服务尚未配置。"
            self._set_phase("offline")
            if manual:
                self.show()
            return
        self.busy = True
        self.last_error = ""
        self._set_phase("checking")

        def work():
            try:
                self.events.result.emit((manual, fetch_envelope(self.config), None))
            except Exception as exc:
                self.events.result.emit((manual, None, str(exc) or type(exc).__name__))
        threading.Thread(target=work, daemon=True, name="release-check").start()

    def _checked(self, result):
        manual, envelope, error = result
        self.busy = False
        self.last_error = error or ""
        if error:
            self._set_phase("offline")
        elif envelope:
            # Keep the latest signed announcement even when already up to date.
            self.envelope = envelope
            self._set_phase("available" if self._has_update() else "latest")
            entrance = getattr(self.owner, "announcement_button", None)
            if entrance is not None:
                entrance.set_update_available(self._has_update())
            if self._has_update():
                self.show()
        else:
            self._set_phase("latest")
        if manual:
            self.show()

    def download(self):
        if not self._has_update() or self.busy:
            return
        self.busy = True
        self.last_error = ""
        self._download_percent = 0
        self.progress.setValue(0)
        self._set_phase("downloading")
        envelope = self.envelope

        def work():
            try:
                installer = download_installer(envelope, self.config, self.events.progress.emit)
                self.events.downloaded.emit((str(installer), None))
            except Exception as exc:
                self.events.downloaded.emit((None, str(exc) or type(exc).__name__))
        threading.Thread(target=work, daemon=True, name="release-download").start()

    def _progressed(self, value):
        if self.phase not in ("downloading", "verifying"):
            return
        percent = min(100, max(0, value))
        if percent == self._download_percent and (percent >= 100) == (self.phase == "verifying"):
            return
        self._download_percent = percent
        self.progress.setValue(self._download_percent)
        self._set_phase("verifying" if value >= 100 else "downloading")

    def _downloaded(self, result):
        path, error = result
        if not error:
            try:
                self._set_phase("verifying")
                launch_update(self.envelope, path, self.config, [os.getpid(), os.getppid()])
                self.hide()
                self.owner.close()
                return
            except Exception as exc:
                error = str(exc) or type(exc).__name__
        self.busy = False
        self.last_error = error
        self._set_phase("failed")

    def showEvent(self, event):  # noqa: N802
        self._shade.setGeometry(self.owner.rect())
        self._shade.show()
        self._shade.raise_()
        self.move(self.owner.frameGeometry().center() - self.rect().center())
        super().showEvent(event)
        self.body.setFocus()

    def hideEvent(self, event):  # noqa: N802
        self._shade.hide()
        super().hideEvent(event)

    def eventFilter(self, watched, event):  # noqa: N802
        if watched is self.owner and event.type() == QEvent.Type.Resize:
            self._shade.setGeometry(self.owner.rect())
        return super().eventFilter(watched, event)

    def reject(self):
        self.hide()

    def closeEvent(self, event):  # noqa: N802
        # Closing an announcement must not delete a running download's receiver.
        event.ignore()
        self.hide()
