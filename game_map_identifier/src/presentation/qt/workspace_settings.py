"""Settings inside the approved application shell, reusing existing commands."""
from PySide6.QtCore import Qt, QEvent, QTimer
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QScrollArea, QFrame, QPushButton, QApplication, QDialog

from .settings_window import SettingsWindow, binding_name, key_binding, MOUSE
from .main_window import DisplayRow, rule
from .workspace_widgets import (ModeSelector, MODES, DIFFICULTIES, text, panel, control,
                                page_header, icon_label, select)
from . import theme as t


class WorkspaceSettings(SettingsWindow):
    def __init__(self, parent, commands):
        self.host=parent
        self.selected_game_mode=parent.selected_game_mode
        self.route_difficulty=(parent._last_state.recognition_profile if parent._last_state else 'difficulty')
        self.app_state=parent._last_state
        super().__init__(parent,commands)
        self.setWindowFlags(Qt.WindowType.Widget)
        self.setMinimumSize(0,0)

    def _build_shell(self):
        self.content=QWidget();self.content.setObjectName('canvas');self.setCentralWidget(self.content)
        self.content_layout=QVBoxLayout(self.content);self.content_layout.setContentsMargins(28,26,28,20);self.content_layout.setSpacing(16)
        self.nav_buttons={}
        self.select_page('hotkeys',request=False)

    def select_page(self,page,request=True):
        if page not in ('hotkeys','map_key','display','route','cache'):page='hotkeys'
        self._clear();self.page=page;self._validation_pending=False
        titles={'hotkeys':('操作与热键','keyboard'),'map_key':('游戏地图键','mouse'),
                'display':('显示与叠加','display'),'route':('路线图','route'),'cache':('存储与缓存','storage')}
        header,_,_=page_header(*titles[page],callback=lambda:self.host.navigate('workbench'))
        self.content_layout.addWidget(header)
        if page in ('hotkeys','route'):
            self.mode_selector=ModeSelector(self.set_settings_mode,self.set_route_difficulty if page=='route' else None)
            self.mode_selector.update_selection(self.selected_game_mode,self.route_difficulty)
            self.content_layout.addWidget(self.mode_selector)
        self.scroll=QScrollArea();self.scroll.setWidgetResizable(True);self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body=QWidget();self.body.setObjectName('scrollContent');self.body_layout=QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0,0,0,0);self.body_layout.setSpacing(16)
        self.scroll.setWidget(self.body);self.content_layout.addWidget(self.scroll,1)
        self.footer=QWidget();self.footer_layout=QVBoxLayout(self.footer);self.footer_layout.setContentsMargins(0,0,0,0);self.footer_layout.setSpacing(8)
        self.notice=text('','secondary',True);self.notice.hide();self.footer_layout.addWidget(self.notice)
        self.footer_row=QHBoxLayout();self.footer_row.setSpacing(12);self.footer_layout.addLayout(self.footer_row);self.content_layout.addWidget(self.footer)
        getattr(self,'_build_approved_'+page)()
        self.body_layout.addStretch()
        self.body.setEnabled(self.data is not None or page in ('display','cache') or self.selected_game_mode=='phosphorosis')
        if self.data:self._populate()
        self.update_app_state(self.app_state)

    def open(self):
        self.show()
        self.commands.settings_focus(True)
        if self.data is None:self.request('snapshot')

    def request(self,action,payload=None):
        data=dict(payload or {})
        if action=='route' and self.selected_game_mode=='phosphorosis':
            changes=data.get('changes',{})
            if not changes or set(changes)-{'source','layout'}:return None
        if action in ('hotkeys','route'):
            data['game_mode']=self.selected_game_mode
            data['profile']=self.route_difficulty
        if action=='validate' and self.page=='hotkeys':
            data['game_mode']=self.selected_game_mode
        return super().request(action,data)

    def set_settings_mode(self,mode):
        if mode not in MODES or mode==self.selected_game_mode:return
        self.selected_game_mode=mode;self.capture=None
        self.hotkey_draft=dict(self.settings_hotkeys(self.data)) if self.data else {}
        # Discard capture validation, but retain acknowledgments for writes already sent.
        self.pending={key:value for key,value in self.pending.items() if value[0]!='validate'}
        self.select_page(self.page,request=False)

    def set_route_difficulty(self,difficulty):
        self.route_difficulty=difficulty;self.select_page('route',request=False)

    def _map_key_link(self):
        box,row=panel(horizontal=True,padding=16,gap=12)
        row.addWidget(icon_label('mouse',22,t.ACCENT));row.addWidget(text('游戏地图键'))
        row.addStretch();self.map_link=control('设置地图键',lambda:self.select_page('map_key',request=False))
        row.addWidget(self.map_link);self.body_layout.addWidget(box)
        if self.data:self.map_link.setText(self.data.get('map_name','设置地图键')+'  ›')

    def _build_approved_hotkeys(self):
        box,col=panel(padding=20,gap=0);self.binding_buttons={};self.action_rows=[]
        rows=[('识别地图','recognize','判断入口地图','recognize'),('确认结构','confirm_structure','锁定当前侧门结构','confirm'),
                ('切换布局','switch_layout','查看同入口的其它布局','route'),('定位玩家','locate_current_floor','更新当前地图位置','locate')]
        if self.selected_game_mode=='phosphorosis':
            rows=[('识别并定位','observe','未确定时搜索候选，确定后定位本图','locate'),
                  ('确定地图','confirm_map','由你锁定当前最高置信候选','confirm'),
                  ('新的一局','new_round','清空地图锁定，恢复全部地图搜索','reset')]
        rows.append(('切换小抄楼层','cycle_sheet_floor','仅单图模式 · 循环浏览楼层','layers'))
        for title,action,description,symbol in rows:
            item=QWidget();row=QHBoxLayout(item);row.setContentsMargins(0,10,0,10);row.setSpacing(16)
            row.addWidget(icon_label(symbol,22,t.ACCENT));labels=QVBoxLayout();labels.setSpacing(4);labels.addWidget(text(title));labels.addWidget(text(description,'muted'));row.addLayout(labels,1)
            button=control('…',lambda a=action:self.begin_capture(a));button.setProperty('role','binding');button.setFixedWidth(130);row.addWidget(button)
            self.binding_buttons[action]=button;self.action_rows.append(item);col.addWidget(item)
        self.body_layout.addWidget(box);self._map_key_link()
        self.capture_hint=text('点击按键即可录入；冲突时保留原绑定并说明原因。','workspaceNote',True);self.body_layout.addWidget(self.capture_hint)
        self.mouse_picker=QWidget();mouse_row=QHBoxLayout(self.mouse_picker);mouse_row.setContentsMargins(0,0,0,0)
        row,self.mouse_buttons=self._mouse_row(lambda k:self.assign_binding('mouse:'+k));mouse_row.addLayout(row);self.mouse_picker.hide();self.body_layout.addWidget(self.mouse_picker)
        self.footer_row.addWidget(text('更改将在保存后生效','muted'),1)
        self.footer_row.addWidget(control('恢复默认',self.reset_hotkeys,'reset'))
        self.save_button=control('保存更改',lambda:self.request('hotkeys',{'hotkeys':self.hotkey_draft}),'save',True);self.footer_row.addWidget(self.save_button)

    def refresh_bindings(self):
        if self.page!='hotkeys':return
        super().refresh_bindings()
        self.mouse_picker.setVisible(bool(self.capture))

    def settings_hotkeys(self,data):
        if self.selected_game_mode=='phosphorosis':
            from ...phosphorosis_runtime import HOTKEY_DEFAULTS
            return data.get('phosphorosis_hotkeys',HOTKEY_DEFAULTS)
        return super().settings_hotkeys(data)

    def reset_hotkeys(self):
        if self.selected_game_mode=='phosphorosis':
            from ...phosphorosis_runtime import HOTKEY_DEFAULTS
            self.hotkey_draft=dict(HOTKEY_DEFAULTS);self.capture=None;self.refresh_bindings()
            self.notice.setText('已恢复默认值，保存后生效');self.notice.show()
        else:super().reset_hotkeys()

    def _build_approved_map_key(self):
        self.body_layout.addWidget(text('所有模式通用 · 与游戏内打开地图的按键保持一致','muted',True))
        super()._build_map_key('13_36')
        self.footer_row.insertWidget(0,control('返回操作与热键',lambda:self.select_page('hotkeys',request=False)))

    def _build_approved_display(self):
        self.body_layout.addWidget(text('所有模式通用','previewBadge'))
        box,col=panel(padding=24,gap=32);col.addWidget(text('小抄与路线','sectionTitle'))
        self.display_rows=[]
        for caption,low,high,formatter,callback in [
            ('小抄透明度',35,100,lambda v:f'{v}%',lambda v:self.commands.set_cheatsheet_alpha(v/100)),
            ('小抄大小',50,160,lambda v:f'{v/100:.2f}×',lambda v:self.commands.set_cheatsheet_size(v/100)),
            ('路线图透明度',15,100,lambda v:f'{v}%',lambda v:self.commands.set_route_overlay_alpha(v/100))]:
            item=DisplayRow(caption,low,high,formatter,callback);col.addWidget(item);self.display_rows.append(item)
        self.body_layout.addWidget(box)
        self.body_layout.addWidget(text('调整时即时预览','value'))
        self.body_layout.addWidget(text('小抄与游戏中的路线叠层可保持打开，边调整边查看效果。','secondary',True))
        self.footer_row.addWidget(text('保存后，下次启动沿用当前显示设置','muted'),1)
        self.footer_row.addWidget(control('保存显示设置',self.commands.save_display_settings,'save',True))
        self.display_status=text('','value',True);self.footer_layout.insertWidget(0,self.display_status)

    def update_app_state(self,state):
        self.app_state=state
        if state and self.page=='display':
            for row,value in zip(self.display_rows,(state.cheatsheet_alpha,state.cheatsheet_size,state.route_overlay_alpha)):row.set_value(round(value*100))
            self.display_status.setText('显示设置已保存' if state.status_message.startswith('显示设置已保存') else '')
            self.display_status.setVisible(bool(self.display_status.text()))

    def _build_approved_route(self):
        entry,row=panel(horizontal=True,padding=16,gap=12)
        row.addWidget(icon_label('route',24,t.ACCENT));row.addWidget(text('我的路线 · 自动配对与重建','sectionTitle'),1)
        self.route_studio_button=control('打开路线工坊',self.open_route_studio,'route',True)
        row.addWidget(self.route_studio_button);self.body_layout.addWidget(entry)
        name=MODES[self.selected_game_mode]+' · '+DIFFICULTIES[self.route_difficulty]
        self.body_layout.addWidget(text(name,'sectionTitle'))
        if self.selected_game_mode=='phosphorosis':
            from ...phosphorosis_routes import SOURCES,LAYOUTS
            box,col=panel(padding=18,gap=10)
            title=QHBoxLayout();title.addWidget(icon_label('phosphorosis-color',27))
            self.template_title=text('路线版本','sectionTitle');title.addWidget(self.template_title);title.addStretch();col.addLayout(title)
            self.phos_source_buttons={}
            for key,label in SOURCES.items():
                row=QHBoxLayout();row.addWidget(icon_label('layers' if key=='clean_template' else 'route',18,t.ACCENT))
                row.addWidget(text(label));row.addStretch()
                button=control('选择',lambda k=key:self.request('route',{'changes':{'source':k}}))
                row.addWidget(button);col.addLayout(row);self.phos_source_buttons[key]=button
            self.body_layout.addWidget(box)
            view,row=panel(horizontal=True,padding=16,gap=10);row.addWidget(icon_label('layers',22,t.ACCENT))
            row.addWidget(text('小抄视图'));row.addStretch();self.phos_layout_buttons={}
            for key,label in LAYOUTS.items():
                button=control(label,lambda k=key:self.request('route',{'changes':{'layout':k}}))
                row.addWidget(button);self.phos_layout_buttons[key]=button
            self.body_layout.addWidget(view)
            box,col=panel(padding=16,gap=5)
            self.template_summary=text('正在读取模板资源…','secondary',True);col.addWidget(self.template_summary)
            self.template_floors=text('游戏楼层：-1楼 → -2楼 → -3楼 → -4楼','value',True);col.addWidget(self.template_floors)
            self.template_missing=text('','muted',True);col.addWidget(self.template_missing)
            self.body_layout.addWidget(box)
            self.footer_row.addWidget(text('选择后立即保存并刷新小抄与虚像；虚像只贴合当前楼层。','value',True),1)
            return
        key='route_map_version' if self.route_difficulty=='difficulty' else 'nightmare_route_map_version'
        self.route_key=key;self.route_choices={};self.variant_choices={}
        box,col=panel(padding=20,gap=0)
        options=[('zhanshi','展十老师路线图','速刷版 / 全棺版'),('lianghapi','凉哈皮老师路线图','按楼层显示 / 合并显示')]
        if self.route_difficulty=='nightmare':options.append(('clean_template','干净模板底图','单层显示 / 三层合并'))
        for value,title,desc in options:
            row=QHBoxLayout();row.setContentsMargins(0,16,0,16);row.setSpacing(16);row.addWidget(icon_label('layers' if value=='clean_template' else 'route',22,t.ACCENT));labels=QVBoxLayout();labels.addWidget(text(title));labels.addWidget(text(desc,'muted'));row.addLayout(labels,1)
            button=control('选择',lambda v=value:self.request('route',{'changes':{key:v}}));button.setFixedWidth(100);row.addWidget(button);self.route_choices[value]=button;col.addLayout(row)
        self.body_layout.addWidget(box);self.variant_panel,self.variant_row=panel(horizontal=True,padding=20);self.body_layout.addWidget(self.variant_panel)
        self.footer_row.addWidget(text('选择后立即保存，并刷新当前小抄与路线图。','value',True),1)

    def populate_route(self):
        if not self.data:return
        if self.selected_game_mode=='phosphorosis':
            settings=self.data.get('phosphorosis_routes',{}).get(self.route_difficulty,{})
            source=settings.get('source','clean_template');available=settings.get('available',['clean_template'])
            for key,button in self.phos_source_buttons.items():
                button.setEnabled(key in available);select(button,key==source and key in available)
                button.setText('待导入' if key not in available else '已选用' if key==source else '选择')
            combined=source=='zhanshi' and source in available
            for key,button in self.phos_layout_buttons.items():
                button.setEnabled(not combined);select(button,key==('four' if combined else settings.get('layout','single')))
            info=self.data.get('phosphorosis_templates',{}).get(self.route_difficulty,{})
            status=info.get('status','absent')
            if status=='imported':
                self.template_summary.setText(f"已纳入 {info['map_count']} 套地图 · {info['floor_count']} 张分层底图")
                missing=info.get('missing_map_ids',())
                missing_routes=settings.get('missing_maps',{}).get(source,[])
                notes=[]
                if missing:notes.append('底图待补：'+'、'.join(missing))
                if missing_routes:notes.append('当前版本路线待补：'+'、'.join(missing_routes)+'，暂显示干净底图')
                if source!='clean_template':notes.append('-4楼暂无来源路线，保留干净底图')
                self.template_missing.setText('；'.join(notes) if notes else '当前资源包内四层底图齐全')
            else:
                self.template_summary.setText('模板资源校验失败，请检查资源目录' if status=='invalid' else '当前难度尚未导入底图')
                self.template_missing.setText('')
            self.template_floors.setVisible(status=='imported')
            self.template_missing.setVisible(bool(self.template_missing.text()))
            return
        route=self.data['route'];chosen=route[self.route_key]
        for value,button in self.route_choices.items():select(button,value==chosen);button.setText('已选用' if value==chosen else '选择')
        while self.variant_row.count():
            item=self.variant_row.takeAt(0)
            if item.widget():item.widget().hide();item.widget().deleteLater()
        self.variant_row.addWidget(text('路线版本'))
        nightmare=self.route_difficulty=='nightmare'
        if chosen=='zhanshi':key='nightmare_zhanshi_route_variant' if nightmare else 'difficulty_zhanshi_route_variant';options=[('fast','速刷版'),('full_coffin','全棺版')]
        else:
            key=('nightmare_cheatsheet_mode' if chosen=='clean_template' else 'nightmare_lianghapi_cheatsheet_mode') if nightmare else 'lianghapi_cheatsheet_mode'
            options=[('single','单层显示'),('triple','三层合并')] if nightmare else [('single','当前楼层'),('dual','一二楼合并')]
        for value,title in options:
            button=control(title,lambda k=key,v=value:self.request('route',{'changes':{k:v}}),'route');select(button,route[key]==value);self.variant_row.addWidget(button)
        self.variant_row.addStretch()

    def _build_approved_cache(self):
        self.body_layout.addWidget(text('本机数据','previewBadge'))
        box,col=panel(padding=24);col.addWidget(text('识别与定位缓存','sectionTitle'));col.addWidget(text('按需清理，保留重要数据。','workspaceTitle'))
        col.addWidget(text('按需统计缓存数量与占用空间。','secondary'))
        row=QHBoxLayout();row.addWidget(text('文件数量','muted'));self.cache_count=text('—');row.addWidget(self.cache_count);row.addSpacing(24);row.addWidget(text('占用空间','muted'));self.cache_bytes=text('—');row.addWidget(self.cache_bytes);row.addStretch();col.addLayout(row);self.body_layout.addWidget(box)
        self.body_layout.addWidget(text('仅清理识别与定位生成的调试文件'))
        self.body_layout.addWidget(text('保留地图模板、路线图、采样图片、内部对齐参数和全部设置。','secondary',True))
        self.body_layout.addWidget(text('清理前会再次确认范围，完成后刷新统计。','muted'))
        self.footer_row.addWidget(control('统计缓存',self.refresh_cache,'storage'))
        self.clear_button=control('清理缓存…',self.clear_cache,'trash');self.clear_button.setProperty('role','danger');self.clear_button.setEnabled(False);self.footer_row.addWidget(self.clear_button);self.footer_row.addStretch()

    def _populate(self):
        if self.page=='route':self.populate_route()
        elif self.page=='hotkeys':
            self.refresh_bindings()
            if self.data:self.map_link.setText(self.data.get('map_name','设置地图键')+'  ›')
        elif self.page!='display':super()._populate()

    def refresh_cache(self):
        if any(value[0]=='cache_stats' for value in self.pending.values()):return
        super().refresh_cache()
        self.populate_cache()

    def populate_cache(self):
        super().populate_cache()
        if self.cache.get('count') is None:
            waiting=any(value[0]=='cache_stats' for value in self.pending.values())
            self.cache_count.setText('统计中…' if waiting else '未统计')
            self.cache_bytes.setText('统计中…' if waiting else '未统计')

    def _route_responsive(self):pass

    def open_route_studio(self):
        from .route_studio import RouteStudio
        from ...distribution import runtime_root
        root=self.data.get('route_import_root') if self.data else None
        if not getattr(self.host,'route_studio',None):
            self.host.route_studio=RouteStudio(root or runtime_root(),self.host,lambda:self.host.navigate('route'))
            self.host.workspace_stack.addWidget(self.host.route_studio)
        self.host.workspace_stack.setCurrentWidget(self.host.route_studio)
        self.commands.settings_focus(True)
    def eventFilter(self,watched,event):
        if not self.isVisible():return False
        if event.type() in (QEvent.Type.ApplicationActivate,QEvent.Type.ApplicationDeactivate,QEvent.Type.WindowActivate,QEvent.Type.WindowDeactivate):
            QTimer.singleShot(0,lambda:self.commands.settings_focus(bool(QApplication.activeModalWidget()) or self.isVisible() and (self.host.isActiveWindow() or any(isinstance(w,QDialog) and w.parent()==self and w.isVisible() and w.isActiveWindow() for w in QApplication.topLevelWidgets()))))
        if event.type()==QEvent.Type.KeyPress and self.capture and isinstance(watched,QWidget) and watched.window()==self.host:
            if event.isAutoRepeat():return True
            if event.key()==Qt.Key.Key_Escape:self.capture=None;self._populate();return True
            try:self.assign_binding(key_binding(event,self.capture=='map_key'))
            except ValueError as exc:self.notice.setText(str(exc));self.notice.show()
            return True
        return False
