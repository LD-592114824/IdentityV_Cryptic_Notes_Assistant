"""Approved 2026-11-05 workbench layout; all images remain live backend data."""
from PySide6.QtCore import Qt, QSize
from PySide6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QStackedWidget, QScrollArea, QFrame, QSizeGrip
from . import theme as t
from .workspace_widgets import NAVIGATION, ModeSelector, text, control, panel, page_header, icon_label, glyph, select


def build(window):
    from .main_window import TitleBar, Preview, ActionButton, DisplayRow, label, rule
    w=window
    w.selected_game_mode='misfortune';w.reserved_difficulty='difficulty';w.current_section='workbench'
    root=QWidget();root.setObjectName('canvas');w.setCentralWidget(root)
    outer=QVBoxLayout(root);outer.setContentsMargins(0,0,0,0);outer.setSpacing(0)
    titlebar=TitleBar(w);titlebar.setFixedHeight(38);outer.addWidget(titlebar);outer.addWidget(rule())
    shell=QHBoxLayout();shell.setContentsMargins(0,0,0,0);shell.setSpacing(0);outer.addLayout(shell,1)
    w.sidebar=QWidget();w.sidebar.setFixedWidth(204);nav=QVBoxLayout(w.sidebar)
    nav.setContentsMargins(20,20,20,20);nav.setSpacing(8)
    nav.addWidget(text('摸金助手','sectionTitle'));nav.addWidget(text('地图识别 · 路线指引','muted'));nav.addSpacing(30)
    w.nav_buttons={}
    for index,(key,name,symbol) in enumerate(NAVIGATION):
        if index==1:nav.addWidget(text('偏好设置','muted'))
        item=control(name,lambda k=key:w.navigate(k),symbol);item.setProperty('role','nav');nav.addWidget(item);w.nav_buttons[key]=item
    nav.addStretch(1)
    w.service_label=text('本地运行','secondary');nav.addWidget(w.service_label)
    nav.addWidget(text('设置与样本保存在本机','muted'))
    nav.addWidget(control('帮助与声明 ↗',w.commands.open_copyright))
    from .announcement_widgets import AnnouncementButton
    w.announcement_button=AnnouncementButton();w.announcement_button.clicked.connect(lambda:w.update_window.open_panel());nav.addWidget(w.announcement_button)
    shell.addWidget(w.sidebar)
    w.workspace_stack=QStackedWidget();shell.addWidget(w.workspace_stack,1)
    scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    w.workbench_page=scroll;w.workspace_stack.addWidget(scroll)
    w.workbench=QWidget();w.workbench.setObjectName('canvas');scroll.setWidget(w.workbench)
    work=QVBoxLayout(w.workbench);work.setContentsMargins(28,26,28,20);work.setSpacing(16)
    header,row,w.heading=page_header('识别工作台','locate');work.addWidget(header)
    w.pause_button=control('暂停',lambda:w._run(w.commands.toggle_pause),'pause');w.pause_button.setFixedWidth(92);row.addWidget(w.pause_button)
    w.compact_display_button=control('显示设置',lambda:w.navigate('display'),'display');w.compact_display_button.hide()
    w.mode_selector=ModeSelector(w.select_mode,w.select_difficulty)
    w.profile_buttons=w.mode_selector.difficulties;work.addWidget(w.mode_selector)
    w.mode_pages=QStackedWidget();work.addWidget(w.mode_pages,1)
    legacy=QWidget();w.mode_pages.addWidget(legacy);body=QVBoxLayout(legacy);body.setContentsMargins(0,0,0,0);body.setSpacing(16)
    state=QHBoxLayout();state.setSpacing(10)
    w.state_dot=label('');w.state_dot.setFixedSize(8,8);state.addWidget(w.state_dot)
    w.state_title=label('待识别','secondary');state.addWidget(w.state_title)
    state.addWidget(icon_label('misfortune-color',32))
    w.result_title=label('尚未识别','resultTitle');w.result_title.setMinimumWidth(0);state.addWidget(w.result_title,1)
    w.next_action=label('先识别地图','muted');state.addWidget(w.next_action);body.addLayout(state)
    actions=QHBoxLayout();actions.setSpacing(12)
    w.recognize_button=ActionButton('识别地图','recognize');w.recognize_button.clicked.connect(lambda:w._run(w.commands.recognize));actions.addWidget(w.recognize_button,1)
    w.locate_button=ActionButton('定位玩家','locate');w.locate_button.clicked.connect(lambda:w._run(w.commands.locate));actions.addWidget(w.locate_button,1)
    w.confirm_button=ActionButton('确认结构','confirm');w.confirm_button.clicked.connect(lambda:w._run(w.commands.confirm_structure));actions.addWidget(w.confirm_button,1)
    w.switch_layout_button=control('切换布局',lambda:w._run(w.commands.switch_layout));actions.addWidget(w.switch_layout_button)
    body.addLayout(actions)
    w.preview_frame=QWidget();previews=QHBoxLayout(w.preview_frame);previews.setContentsMargins(0,0,0,0);previews.setSpacing(20)
    w.recognition_preview=Preview('识别画面','recognize','打开游戏地图后开始识别')
    w.alignment_preview=Preview('定位画面','locate','确认地图后定位玩家')
    for preview in (w.recognition_preview,w.alignment_preview):
        card,col=panel(padding=0,gap=0);col.addWidget(preview);previews.addWidget(card,1)
    w.preview_frame.setMinimumHeight(240);body.addWidget(w.preview_frame,1)
    w.inspector,inspect=panel(horizontal=True,padding=16,gap=24)
    w.alpha_row=DisplayRow('小抄透明度',35,100,lambda v:f'{v}%',lambda v:w._run(lambda:w.commands.set_cheatsheet_alpha(v/100)))
    w.size_row=DisplayRow('小抄大小',50,160,lambda v:f'{v/100:.2f}×',lambda v:w._run(lambda:w.commands.set_cheatsheet_size(v/100)))
    w.route_row=DisplayRow('路线透明度',15,100,lambda v:f'{v}%',lambda v:w._run(lambda:w.commands.set_route_overlay_alpha(v/100)))
    for item in (w.alpha_row,w.size_row,w.route_row):inspect.addWidget(item,1)
    body.addWidget(w.inspector)
    bottom=QHBoxLayout();bottom.addWidget(text('定位后更新右侧画面；识别画面保持固定。','muted'),1)
    w.save_button=control('保存显示设置',lambda:w._run(w.commands.save_display_settings),'save');bottom.addWidget(w.save_button);body.addLayout(bottom)
    reserved=QWidget();w.mode_pages.addWidget(reserved);new=QVBoxLayout(reserved);new.setContentsMargins(0,0,0,0);new.setSpacing(16)
    state_row=QHBoxLayout();state_row.addWidget(icon_label('phosphorosis-color',32))
    w.joint_status=text('等待地图观察','sectionTitle',True);state_row.addWidget(w.joint_status,1);new.addLayout(state_row)
    buttons=QHBoxLayout()
    w.joint_button=control('识别并定位',lambda:w.commands.observe_and_localize('phosphorosis',w.reserved_difficulty),'locate',True)
    w.joint_confirm_button=control('确定地图',lambda:w.commands.confirm_joint_map((w._last_state.joint_state or {}).get('confirm_token')),'confirm')
    w.joint_round_button=control('新的一局',w.commands.new_joint_round,'reset')
    for button in (w.joint_button,w.joint_confirm_button,w.joint_round_button):buttons.addWidget(button,1);button.setEnabled(False)
    w.joint_round_button.hide();new.addLayout(buttons)
    card,col=panel(padding=0,gap=0)
    w.joint_preview=Preview('本次截图 ROI','locate','按下识别定位键后显示原始地图截图')
    col.addWidget(w.joint_preview);new.addWidget(card,1)
    w.joint_candidates=text('所有可用地图参与搜索；困难06暂缺。','secondary',True);new.addWidget(w.joint_candidates)
    w.joint_note=text('入口相似时请继续探索再观察。虚像仅预览最高置信候选，点击“确定地图”后才锁定本局。','workspaceNote',True);new.addWidget(w.joint_note)
    w.status_message=label('正在连接识别服务…','secondary');w.status_message.setWordWrap(True);work.addWidget(w.status_message)
    w.service_dot=label('');w.service_dot.hide()
    w.resize_grip=QSizeGrip(w);w.resize_grip.setFixedSize(16,16)
    w.resize_grip.move(w.width()-16,w.height()-16);w.resize_grip.raise_()
    # Explicitly initialize before the first backend state arrives.
    for button in (w.recognize_button,w.locate_button,w.confirm_button,w.switch_layout_button,w.pause_button):button.setEnabled(False)
    select(w.nav_buttons['workbench'],True)
