"""Figma Map Workbench / Dark tokens and Qt stylesheet."""

from pathlib import Path

CANVAS = "#111715"
TITLEBAR = "#111715"
SURFACE = "#19211E"
SURFACE_RAISED = "#222C27"
STROKE = "#34423A"
TEXT = "#F0F3ED"
SECONDARY = "#B3BDB4"
MUTED = "#8D9C91"
ACCENT = "#B6DDC8"
ACCENT_HOVER = "#C7E8D7"
ACCENT_PRESSED = "#94BDA8"
ACCENT_TINT = "#293D32"
SUCCESS = "#7DBD9B"
WARNING = "#D3BC8D"
ERROR = "#E9A3A0"
DISABLED = "#222C27"
FOCUS = "#9BDED6"

ASSETS = Path(__file__).with_name("assets")
ICON = {
    "pause": "pause.svg", "play": "play.svg", "info": "info.svg", "recognize": "recognize.svg",
    "locate": "locate.svg", "recognition_empty": "recognition_empty.svg",
    "location_empty": "location_empty.svg", "display": "display.svg",
    "save": "save.svg", "settings": "settings.svg",
    "recognition_roi": "recognition_roi.svg", "location_roi": "location_roi.svg",
    "confirm": "confirm.svg",
    "minimize": "minimize.svg", "maximize": "maximize.svg", "close": "close.svg", "chevron": "chevron.svg",
}


def icon_path(name: str) -> str:
    return str(ASSETS / ICON[name])


QSS = f"""
* {{ font-family: 'Microsoft YaHei UI'; color: {TEXT}; }}
QMainWindow, QWidget#canvas {{ background: {CANVAS}; }}
QWidget#titlebar, QWidget#statusbar {{ background: {TITLEBAR}; }}
QFrame#hairline {{ background: {STROKE}; max-height: 1px; min-height: 1px; }}
QFrame#verticalRule {{ background: {STROKE}; min-width: 1px; max-width: 1px; }}
QLabel#brand {{ font-size: 13px; font-weight: 500; }}
QLabel#pageTitle {{ font-size: 22px; font-weight: 700; }}
QLabel#sectionTitle {{ font-size: 16px; font-weight: 700; }}
QLabel#stateTitle {{ font-size: 17px; font-weight: 700; }}
QLabel#resultTitle {{ font-size: 20px; font-weight: 700; }}
QLabel#eyebrow {{ font-size: 12px; color: {SECONDARY}; }}
QLabel#muted {{ color: {MUTED}; font-size: 12px; }}
QLabel#secondary {{ color: {SECONDARY}; font-size: 12px; }}
QLabel#value {{ color: {ACCENT}; font-size: 13px; font-weight: 500; }}
QPushButton, QToolButton {{ background: {SURFACE}; border: 1px solid {STROKE}; border-radius: 7px; padding: 0 12px; font-size: 13px; font-weight: 500; min-height: 38px; }}
QPushButton:hover, QToolButton:hover {{ background: {SURFACE_RAISED}; border-color: {ACCENT}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {ACCENT_PRESSED}; }}
QPushButton:focus, QToolButton:focus {{ border: 2px solid {FOCUS}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {MUTED}; background: {DISABLED}; border-color: {STROKE}; }}
QPushButton[role='primary'] {{ background: {ACCENT}; color: {CANVAS}; border: none; font-size: 15px; }}
QPushButton[role='primary']:hover {{ background: {ACCENT_HOVER}; }}
QPushButton[role='primary']:pressed {{ background: {ACCENT_PRESSED}; }}
QPushButton[role='primary']:disabled {{ background: {DISABLED}; color: {MUTED}; border: 1px solid {STROKE}; }}
QPushButton[role='profile'] {{ background: transparent; border: none; min-height: 32px; color: {SECONDARY}; }}
QPushButton[role='profile'][selected='true'] {{ background: {ACCENT_TINT}; color: {ACCENT}; font-weight: 700; }}
QPushButton[role='chrome'], QToolButton[role='chrome'] {{ background: transparent; border: none; min-height: 28px; padding: 0; color: {SECONDARY}; }}
QPushButton[role='chrome']:hover, QToolButton[role='chrome']:hover {{ background: {SURFACE_RAISED}; }}
QFrame#profileContainer {{ background: {SURFACE}; border-radius: 7px; }}
QFrame#previewContainer {{ background: {SURFACE}; border: 1px solid {STROKE}; border-radius: 8px; }}
QWidget#previewHeader {{ background: {SURFACE}; }}
QLabel#previewImage {{ background: {CANVAS}; border-radius: 4px; }}
QWidget#previewEmpty {{ background: {CANVAS}; border-radius: 4px; }}
QLabel#previewBadge {{ background: {SURFACE_RAISED}; color: {SECONDARY}; border-radius: 14px; padding: 4px 10px; font-size: 12px; }}
QLabel#previewBadge[active='true'] {{ background: {ACCENT_TINT}; color: {ACCENT}; }}
QSlider::groove:horizontal {{ height: 4px; background: {SURFACE_RAISED}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -5px 0; background: {ACCENT}; border-radius: 7px; }}
QSlider::handle:horizontal:hover {{ background: {ACCENT_HOVER}; }}
QMenu {{ background: {SURFACE}; border: 1px solid {STROKE}; padding: 5px; }}
QMenu::item {{ padding: 8px 18px; }}
QMenu::item:selected {{ background: {ACCENT_TINT}; color: {ACCENT}; }}
QToolButton::menu-indicator {{ image: none; width: 0px; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ width: 7px; background: transparent; }}
QScrollBar::handle:vertical {{ background: {STROKE}; border-radius: 3px; }}
QWidget#settingsSidebar {{ background: {TITLEBAR}; border-right: 1px solid {STROKE}; }}
QLabel#settingsTitle {{ font-size: 25px; font-weight: 700; }}
QPushButton[role='nav'] {{ border: none; background: transparent; text-align: left; padding-left: 18px; min-height: 45px; color: {SECONDARY}; }}
QPushButton[role='nav'][selected='true'] {{ background: {ACCENT_TINT}; color: {ACCENT}; border-left: 3px solid {ACCENT}; }}
QPushButton[role='nav']:hover {{ background: {SURFACE_RAISED}; }}
QPushButton[selected='true'], QToolButton[selected='true'] {{ background: {ACCENT_TINT}; border-color: {ACCENT}; color: {ACCENT}; }}
QPushButton[role='binding'] {{ background: {SURFACE_RAISED}; color: {ACCENT}; text-align: left; }}
QPushButton[role='binding'][capturing='true'] {{ background: {ACCENT_TINT}; border: 2px solid {FOCUS}; }}
QPushButton[role='danger'] {{ color: {ERROR}; border-color: {ERROR}; background: {SURFACE_RAISED}; }}
QPushButton[role='danger']:hover {{ background: {SURFACE}; }}
QPushButton[role='danger']:disabled {{ color: {MUTED}; border-color: {STROKE}; }}
QFrame#settingsSurface {{ background: {SURFACE}; border: 1px solid {STROKE}; border-radius: 8px; }}
QWidget#settingsContent, QScrollArea QWidget#scrollContent {{ background: {CANVAS}; }}
QLabel#settingsHint {{ color: {SECONDARY}; font-size: 13px; }}
QLabel#cacheNumber {{ font-size: 30px; font-weight: 700; }}
QLabel#warningBox {{ color: {WARNING}; background: {SURFACE}; border: 1px solid {WARNING}; border-radius: 6px; padding: 14px; }}
QLineEdit {{ background: {SURFACE_RAISED}; border: 1px solid {STROKE}; border-radius: 6px; padding: 8px 12px; min-height: 21px; selection-background-color: {ACCENT_TINT}; }}
QLineEdit:focus {{ border: 2px solid {ACCENT}; }}
QLineEdit:read-only {{ color: {MUTED}; }}
QTreeWidget {{ background: {SURFACE}; border: 1px solid {STROKE}; border-radius: 8px; outline: none; alternate-background-color: {TITLEBAR}; }}
QTreeWidget::item {{ min-height: 38px; border-bottom: 1px solid {STROKE}; }}
QTreeWidget::item:selected {{ background: {ACCENT_TINT}; color: {ACCENT}; }}
QTreeWidget::branch {{ background: transparent; }}
QHeaderView::section {{ background: {SURFACE_RAISED}; color: {SECONDARY}; border: none; padding: 10px 12px; font-size: 12px; }}
QRadioButton {{ spacing: 12px; font-size: 14px; padding: 10px; min-height: 32px; }}
QRadioButton::indicator {{ width: 14px; height: 14px; border: 1px solid {MUTED}; border-radius: 8px; }}
QRadioButton::indicator:checked {{ background: {ACCENT}; border: 3px solid {ACCENT_TINT}; }}
QRadioButton[selected='true'] {{ background: {ACCENT_TINT}; color: {ACCENT}; border-radius: 7px; }}
QPushButton[role='route'] {{ border: none; background: transparent; text-align: left; padding: 10px; min-height: 32px; }}
QPushButton[role='route'][selected='true'] {{ background: {ACCENT_TINT}; color: {ACCENT}; }}
QDialog#confirmationDialog {{ background: {SURFACE_RAISED}; border: 1px solid {STROKE}; border-top: 3px solid {ERROR}; border-radius: 10px; }}
QPushButton[role='destructive'] {{ background: {ERROR}; border-color: {ERROR}; color: {CANVAS}; }}
QPushButton[role='destructive']:hover {{ background: #E49B9B; }}
QPushButton[role='destructive']:pressed {{ background: #B96C6C; }}
"""

# Scale/Selector, 32px inline floor buttons and 44px viewer buttons from Figma.
QSS += f"""
QComboBox {{ background: {SURFACE_RAISED}; border: 1px solid {STROKE}; border-radius: 7px; padding: 0 13px; font-size: 13px; min-height: 37px; }}
QComboBox:hover {{ border-color: {ACCENT}; }}
QComboBox:focus {{ border: 2px solid {FOCUS}; }}
QComboBox:disabled {{ background: {DISABLED}; color: {MUTED}; }}
QComboBox::drop-down {{ border: none; width: 30px; }}
QComboBox::down-arrow {{ image: url('{(ASSETS/'scale'/'new_img.svg').as_posix()}'); width: 14px; height: 14px; }}
QComboBox::down-arrow:disabled {{ image: url('{(ASSETS/'scale'/'current_img.svg').as_posix()}'); }}
QComboBox QAbstractItemView {{ background: {SURFACE_RAISED}; border: 1px solid {STROKE}; selection-background-color: {ACCENT_TINT}; selection-color: {ACCENT}; padding: 5px; outline: none; }}
QComboBox QAbstractItemView::item {{ min-height: 30px; padding: 3px 10px; }}
QTreeWidget#scaleRecords QScrollBar::add-line:vertical, QTreeWidget#scaleRecords QScrollBar::sub-line:vertical {{ height: 0; border: none; background: transparent; }}
QTreeWidget#scaleRecords QScrollBar::handle:vertical {{ background: {ACCENT}; min-height: 28px; border-radius: 3px; }}
QTreeWidget#scaleRecords QScrollBar::add-page:vertical, QTreeWidget#scaleRecords QScrollBar::sub-page:vertical,
QScrollArea#scaleScroll QScrollBar::add-page:vertical, QScrollArea#scaleScroll QScrollBar::sub-page:vertical {{ background: transparent; }}
QScrollArea#scaleScroll QScrollBar::add-line:vertical, QScrollArea#scaleScroll QScrollBar::sub-line:vertical {{ height: 0; background: transparent; border: none; }}
QScrollArea#scaleScroll QScrollBar::handle:vertical {{ min-height: 28px; }}
QLabel#scaleFieldLabel {{ font-size: 12px; color: {SECONDARY}; }}
QLabel#scaleDetailTitle {{ font-size: 15px; }}
QFrame#scalePreview {{ background: {SURFACE}; border: 1px solid {STROKE}; border-radius: 7px; }}
QDialog#scaleTemplateViewer {{ background: {CANVAS}; border: 1px solid {STROKE}; border-radius: 8px; }}
QFrame#scaleViewer {{ background: {CANVAS}; }}
QLabel#scalePreviewTitle, QLabel#scaleFloorLabel {{ font-size: 13px; color: {TEXT}; }}
QLabel#scaleFloorLabel[large='true'] {{ font-size: 15px; }}
QToolButton[role='scaleFloor'] {{ min-height: 0; padding: 0; border: none; background: transparent; border-radius: 6px; }}
QToolButton[role='scaleFloor']:hover {{ border: 1px solid {ACCENT}; }}
QToolButton[role='scaleFloor']:pressed {{ border: 2px solid {ACCENT_PRESSED}; }}
QToolButton[role='scaleFloor']:focus {{ border: 2px solid {FOCUS}; }}
QToolButton[role='scaleExpand'] {{ min-height: 0; padding: 0; background: {SURFACE_RAISED}; border-radius: 7px; }}
"""

# Announcement/Entry and Announcement/PrimaryAction, accepted 2026-10-05.
QSS += f"""
QToolButton[role='announcementEntry'] {{ min-height: 0; padding: 0; border-radius: 6px; }}
QToolButton[role='announcementEntry'][updatesAvailable='true'] {{ border-color: {ACCENT}; }}
QToolButton[role='announcementEntry']:hover {{ background: {SURFACE_RAISED}; border-color: {STROKE}; }}
QToolButton[role='announcementEntry'][updatesAvailable='true']:hover {{ border-color: {ACCENT}; }}
QToolButton[role='announcementEntry']:pressed {{ background: {ACCENT_TINT}; }}
QToolButton[role='announcementEntry']:focus {{ border: 2px solid {FOCUS}; }}
QDialog#releaseDialog {{ background: transparent; }}
QFrame#announcementCanvas {{ background: {CANVAS}; border: 1px solid {STROKE}; border-radius: 8px; }}
QWidget#announcementTitlebar {{ background: {TITLEBAR}; border-top-left-radius: 8px; border-top-right-radius: 8px; }}
QWidget#announcementDocument, QStackedWidget#announcementBody {{ background: transparent; }}
QLabel#announcementTitle {{ font-size: 24px; font-weight: 700; }}
QLabel#announcementSection {{ font-size: 14px; font-weight: 500; }}
QLabel#announcementBodyText {{ font-size: 14px; color: {SECONDARY}; }}
QLabel#announcementMeta {{ font-size: 12px; color: {SECONDARY}; }}
QLabel#announcementMuted {{ font-size: 12px; color: {MUTED}; }}
QLabel#announcementVersion, QLabel#announcementProgressLabel {{ font-size: 12px; color: {ACCENT}; }}
QTextEdit#announcementParagraph {{ background: transparent; border: none; padding: 0; font-size: 14px; color: {SECONDARY}; selection-background-color: {ACCENT_TINT}; }}
QScrollArea#announcementScroll {{ background: transparent; border: none; }}
QScrollArea#announcementScroll QScrollBar::add-line:vertical, QScrollArea#announcementScroll QScrollBar::sub-line:vertical {{ height: 0; border: none; }}
QScrollArea#announcementScroll QScrollBar::handle:vertical {{ min-height: 28px; }}
QToolButton[role='announcementChrome'] {{ min-height: 0; padding: 0; border: none; background: transparent; border-radius: 4px; }}
QToolButton[role='announcementChrome']:hover {{ background: {SURFACE_RAISED}; }}
QToolButton[role='announcementChrome']:pressed {{ background: {ACCENT_TINT}; }}
QToolButton[role='announcementChrome']:focus {{ border: 2px solid {FOCUS}; }}
QToolButton[role='announcementChrome']:disabled {{ background: transparent; }}
QPushButton[role='announcementSecondary'] {{ min-height: 0; padding: 0; background: {CANVAS}; color: {SECONDARY}; border-radius: 6px; }}
QPushButton[role='announcementSecondary']:hover {{ background: {SURFACE_RAISED}; border-color: {STROKE}; }}
QPushButton[role='announcementSecondary']:pressed {{ background: {SURFACE}; }}
QPushButton[role='announcementSecondary']:focus {{ border: 2px solid {FOCUS}; }}
QPushButton[role='announcementPrimary'] {{ min-height: 0; padding: 0; background: {ACCENT}; color: {CANVAS}; border: none; border-radius: 6px; font-size: 13px; }}
QPushButton[role='announcementPrimary']:hover {{ background: {ACCENT_HOVER}; }}
QPushButton[role='announcementPrimary']:pressed {{ background: {ACCENT_PRESSED}; }}
QPushButton[role='announcementPrimary']:focus {{ border: 2px solid {FOCUS}; }}
QPushButton[role='announcementPrimary']:disabled {{ background: {DISABLED}; color: {MUTED}; border: 1px solid {STROKE}; }}
QProgressBar#announcementProgress {{ min-height: 0; border: none; border-radius: 2px; background: {SURFACE_RAISED}; }}
QProgressBar#announcementProgress::chunk {{ border-radius: 2px; background: {ACCENT}; }}
"""

# Approved dual-mode workspace. Native controls retain keyboard/focus behavior.
QSS += f"""
QWidget#canvas {{ font-size:14px; }}
QLabel#body {{ font-size:14px; }}
QLabel#workspaceTitle {{ font-size:26px; font-weight:700; color:{TEXT}; }}
QLabel#resultTitle {{ font-size:18px; font-weight:500; }}
QLabel#sectionTitle {{ font-size:18px; font-weight:500; }}
QFrame#workspacePanel {{ background:{SURFACE}; border:none; border-radius:12px; }}
QFrame#workspaceEmblem {{ background:{ACCENT_TINT}; border-radius:12px; }}
QLabel#workspaceNote {{ background:{ACCENT_TINT}; color:{ACCENT}; border-radius:8px; padding:14px; font-size:13px; }}
QPushButton[role='mode'] {{ background:transparent; color:{SECONDARY}; border:1px solid {STROKE}; border-radius:8px; padding:0 10px; }}
QPushButton[role='mode'][selected='true'] {{ background:{ACCENT}; color:{CANVAS}; border:none; }}
QPushButton[role='nav'] {{ padding:0 10px; font-size:13px; }}
QPushButton[role='nav'][selected='true'] {{ border:none; border-radius:8px; background:{ACCENT_TINT}; color:{ACCENT}; }}
QFrame#settingsSurface {{ border:none; border-radius:12px; }}
QLabel#previewBadge {{ border-radius:6px; font-size:12px; }}
QSlider::handle:horizontal {{ width:12px; height:12px; margin:-4px 0; border-radius:6px; }}
"""
