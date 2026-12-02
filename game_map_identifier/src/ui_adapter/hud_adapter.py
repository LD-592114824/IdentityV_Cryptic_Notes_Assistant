"""Window-free CheatSheet protocol, observed by the Qt HUD.

Callbacks stay in the backend. Revision-tagged action IDs cross the process
boundary; no functions or Tk objects are serialized.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import logging

import numpy as np


@dataclass(frozen=True)
class HUDState:
    revision: int = 0
    visible: bool = False
    collapsed: bool = False
    title: str = ''
    message: str = ''
    image: object = None
    choices_image: object = None
    choices: tuple = ()
    actions: tuple = ()
    image_regions: tuple = ()
    alpha: float = .82
    width: int = 760
    height: int = 480
    x: int = 0
    y: int = 0
    floor_caption: str = ''
    floor_status: str = ''
    floor_enabled: bool = False


class _Visibility:
    """Small compatibility sink for the existing state projection."""
    def __init__(self, owner): self.owner = owner
    def winfo_viewable(self): return self.owner.state.visible and not self.owner.state.collapsed


class QtHUDAdapter:
    @property
    def _last_content(self):return getattr(self,'_content',None)

    @_last_content.setter
    def _last_content(self,value):
        from ..hotkey_text import bindings, content_text
        self._content=content_text(value,bindings(self.master)) if value else value

    def __init__(self, master, project_config):
        self.master = master
        self.project_config = project_config
        app = project_config.app
        self.x = int(app.get('cheatsheet_x',0))
        self.y = int(app.get('cheatsheet_y',max(0,master.winfo_screenheight()//2-int(app.get('cheatsheet_height',480))//2)))
        self.alpha = float(app.get('cheatsheet_alpha',.82))
        self.is_collapsed = False
        self._temporary_size = self._adaptive_base_size = self._adaptive_reference_scale = None
        self._bottom_action_height = 0
        self._last_content = None
        self._callbacks = {}
        self._click_handler = None
        self._interaction_generation = 0
        self.state = HUDState(alpha=self.alpha,x=self.x,y=self.y,
            width=int(app.get('cheatsheet_width',760)),height=int(app.get('cheatsheet_height',480)))
        self.window = _Visibility(self)

    def _update(self, **values):
        self.state = replace(self.state, revision=self.state.revision+1, **values)

    def _geometry(self):
        width,height = self._temporary_size or (int(self.project_config.app.get('cheatsheet_width',760)),int(self.project_config.app.get('cheatsheet_height',480)))
        return max(320,min(width,self.master.winfo_screenwidth())),max(240,min(height,self.master.winfo_screenheight()))

    def _present(self, title, message='', image=None, choices_image=None, choices=(), actions=(), interactive=False):
        from ..hotkey_text import bindings,capture,render
        values=bindings(self.master)
        self._message_template=capture(message,values)
        self._action_templates=tuple(capture(text,values) for text,_ in actions)
        message=render(self._message_template,values)
        if image is None and hasattr(self,'_floor_nav'):self._floor_nav.clear()
        self._interaction_generation += 1
        self._callbacks = {str(i): callback for i, (_text, callback) in enumerate(actions)}
        width,height = self._geometry()
        self._update(visible=True,collapsed=self.is_collapsed,title=title,message=message,
            image=image.copy() if image is not None else None,
            choices_image=choices_image.copy() if choices_image is not None else None,
            choices=tuple(choices),actions=tuple((str(i),render(text,values)) for i,text in enumerate(self._action_templates)),
            floor_caption='',floor_status='',floor_enabled=False,
            image_regions=self._regions() if interactive else (),width=width,height=height)

    def _regions(self):
        return tuple(getattr(self.master,'_ambiguous_cheatsheet_click_regions',())) if self._click_handler else ()

    def invoke(self, revision, action):
        if revision != self.state.revision or not self.state.visible:
            return
        if action=='floor_next':
            self.cycle_floor();return
        callback = self._callbacks.pop(str(action), None)
        if callback:
            self.clear_click_handler()
            self.master.after_idle(callback)

    def refresh_bindings(self):
        """Refresh text only: retain pixels, callbacks, choices and collapsed state."""
        from ..hotkey_text import bindings,render
        values=bindings(self.master)
        self._update(message=render(getattr(self,'_message_template',self.state.message),values),
            actions=tuple((key,render(self._action_templates[int(key)],values)) for key,_ in self.state.actions))
        if self.state.floor_caption:self._publish_floor()

    def enable_floor_browsing(self,mode,difficulty,map_id,floor,round_token,result_token):
        from ..sheet_floor_navigation import SheetFloorNavigator,SheetContext,single_sheet_enabled,load_other_floor
        if self.state.image is None:return
        if not hasattr(self,'_floor_nav'):self._floor_nav=SheetFloorNavigator()
        app=self.project_config.app
        single=single_sheet_enabled(app,mode,difficulty,map_id)
        revision=(repr(app.get('phosphorosis_routes')),repr({k:v for k,v in app.items() if 'route' in k or 'cheatsheet_mode' in k}),getattr(self.master,'_custom_routes_revision',0))
        self._floor_nav.sync(SheetContext(mode,difficulty,map_id,floor,round_token,result_token,single=single,route_revision=revision),
            self.state.image,lambda target:load_other_floor(self.master,mode,difficulty,map_id,target))
        self._publish_floor()

    def _publish_floor(self):
        from ..sheet_floor_navigation import FLOORS,floor_label
        from ..hotkey_text import bindings
        nav=self._floor_nav;v=nav.view();c=nav.context
        if not v.visible:
            self._update(floor_caption='',floor_status='',floor_enabled=False);return
        floors=FLOORS[(c.mode,c.difficulty)];target=floors[(floors.index(v.floor)+1)%len(floors)]
        caption='下一层 · '+floor_label(target)+'    '+bindings(self.master)['cycle_sheet_floor']
        self._update(image=v.image,floor_caption=caption,floor_status='查看 '+floor_label(v.floor)+'  ·  '+('当前定位层' if v.floor==v.actual_floor else '定位在 '+floor_label(v.actual_floor)),floor_enabled=True)

    def cycle_floor(self):
        nav=getattr(self,'_floor_nav',None)
        b=self.master;joint=getattr(b,'_phosphorosis',None)
        busy=(joint.busy if getattr(b,'_qt_preview_game_mode','')=='phosphorosis' and joint else
              bool(getattr(b,'_recognition_running',False) or getattr(b,'_active_route_overlay_request_id',None)))
        if not nav or not self.state.visible or not self.state.floor_caption or busy or getattr(b,'_program_paused',False):return
        try:
            if nav.next():self._publish_floor()
        except (ValueError,OSError,KeyError) as exc:
            self._update(floor_status=str(exc))

    def click_image(self, revision, x, y):
        if revision == self.state.revision and self._click_handler and self.state.visible:
            self._click_handler((float(x),float(y)))

    def show_image(self,image,title,footer='',compact_footer=False):
        self.clear_click_handler()
        self._configure_image_adaptive_size(image, reserved_height=34+(30 if footer and compact_footer else 84 if footer else 0))
        self._last_content = ('image_with_message',(image.copy(),title,footer,compact_footer)) if footer else ('image',(image.copy(),title))
        self._present(title,footer,image)

    def show_image_with_message(self,image,title,message):
        self.show_image(image,title,message)

    def show_interactive_image(self,image,title):
        self._last_content=('interactive_image',(image.copy(),title))
        self._present(title,image=image,interactive=True)

    def show_message(self,message,title='识别提示'):
        self.clear_click_handler()
        self.clear_adaptive_size()
        self._last_content=('message',(message,title))
        self._present(title,message)

    def show_map(self,map_id,confidence):
        from ..utils import imread_unicode
        cfg=self.project_config.maps.get(map_id)
        if cfg is None: return
        image=imread_unicode(cfg.full_image)
        if image is None:
            self.show_message(f'无法读取完整地图：{map_id}')
        else:
            self.show_image(image,f'{map_id} / {cfg.name}    CNN {confidence:.3f}')

    def _confirmation(self,image,message,title,yes_text,no_text,on_yes,on_no,choices_image=None,choice_regions=(),on_choice=None):
        self.clear_click_handler()
        if choices_image is None and getattr(self.master,'_qt_preview_game_mode',None)=='phosphorosis':
            self._configure_image_adaptive_size(image,reserved_height=132)
        if choices_image is not None:
            normal_width=int(self.project_config.app.get('cheatsheet_width',760))
            normal_height=int(self.project_config.app.get('cheatsheet_height',480))
            height_key='cheatsheet_ambiguous_two_choice_height' if len(choice_regions)<=2 else 'cheatsheet_ambiguous_multi_choice_height'
            default_height=round((720+choices_image.shape[0]*min(1.,810/max(1,choices_image.shape[1]))+30)*normal_width/900)+34
            self._temporary_size=(normal_width,min(round(self.master.winfo_screenheight()*.90),max(normal_height,int(self.project_config.app.get(height_key,default_height)))))
        actions=[(yes_text,on_yes),(no_text,on_no)]
        choices=[]
        for map_id,rect in choice_regions:
            action=str(len(actions))
            actions.append((map_id,lambda value=map_id:on_choice(value)))
            choices.append((map_id,tuple(rect),action))
        self._present(title,message,image,choices_image,choices,actions)
        # Internal restore payload can contain callbacks; it never crosses IPC.
        self._last_content=('qt_confirmation',(image,message,title,yes_text,no_text,on_yes,on_no,choices_image,choice_regions,on_choice))

    def show_confirmation(self,message,*,title,yes_text,no_text,on_yes,on_no):
        self._confirmation(None,message,title,yes_text,no_text,on_yes,on_no)

    def show_image_confirmation(self,image,message,*,title,yes_text,no_text,on_yes,on_no):
        self._confirmation(image,message,title,yes_text,no_text,on_yes,on_no)

    def show_image_confirmation_with_choices(self,image,message,choices_image,choice_regions,*,title,yes_text,no_text,on_yes,on_no,on_choice):
        self._confirmation(image,message,title,yes_text,no_text,on_yes,on_no,choices_image,choice_regions,on_choice)

    def show_action_button(self,message,*,title,button_text,on_click):
        self.clear_click_handler()
        self._present(title,message,actions=[(button_text,on_click)])
        self._last_content=('qt_action',(message,title,button_text,on_click))

    def show_manual_maps(self, sheet, regions, on_choice, on_back):
        self.clear_click_handler()
        self._configure_image_adaptive_size(sheet,reserved_height=136)
        choices = [(mid,rect,str(i+1)) for i,(mid,rect) in enumerate(regions)]
        actions = [('返回',on_back)] + [(mid,lambda value=mid:on_choice(value)) for mid,_ in regions]
        self._present('磷光症 · 手动选图','点击地图编号，锁定本局地图。',choices_image=sheet,
                      choices=choices,actions=actions)
        self._last_content=('manual_maps',(sheet,regions,on_choice,on_back))

    def show_image_with_bottom_action(self,image,title,*,button_text,on_click,footer='',compact_footer=False):
        self.clear_click_handler()
        self._configure_image_adaptive_size(image,reserved_height=34+44)
        self._bottom_action_height=44
        self._last_content=('image_with_bottom_action',(image.copy(),title,footer,compact_footer,button_text,on_click))
        self._present(title,footer,image,actions=[(button_text,on_click)])

    def clear_bottom_action(self):
        if self._last_content and self._last_content[0]=='image_with_bottom_action':
            image,title,footer,compact,_text,_cb=self._last_content[1]
            self.show_image(image,title,footer,compact)
        self._bottom_action_height=0

    def restore_content(self,content):
        if content is None:return
        kind,p=content
        if kind=='image':self.show_image(*p)
        elif kind=='image_with_message':self.show_image(*p)
        elif kind=='message':self.show_message(*p)
        elif kind=='interactive_image':self.show_interactive_image(*p)
        elif kind=='image_with_bottom_action':
            image,title,footer,compact,text,callback=p
            self.show_image_with_bottom_action(image,title,button_text=text,on_click=callback,footer=footer,compact_footer=compact)
        elif kind=='qt_confirmation':self._confirmation(*p)
        elif kind=='qt_action':
            message,title,text,callback=p
            self.show_action_button(message,title=title,button_text=text,on_click=callback)
        elif kind=='manual_maps':self.show_manual_maps(*p)

    def set_click_handler(self,handler):
        self._click_handler=handler
        self._update(image_regions=self._regions())

    def clear_click_handler(self):
        self._click_handler=None
        self._callbacks.clear()
        self._update(actions=(),choices=(),image_regions=())

    def hide(self): self._update(visible=False)
    def expand_on_next_show(self):
        self.is_collapsed=False
        self._update(collapsed=False)
    def set_collapsed(self,value):
        self.is_collapsed=bool(value)
        self._update(collapsed=self.is_collapsed)
    def toggle_collapsed(self):self.set_collapsed(not self.is_collapsed)
    def set_position(self,x,y):
        self.x,self.y=int(x),int(y)
        self.project_config.app.update(cheatsheet_x=self.x,cheatsheet_y=self.y)
        self._update(x=self.x,y=self.y)
    def set_alpha(self,value):
        self.alpha=max(.25,min(1.,float(value)))
        self.project_config.app['cheatsheet_alpha']=self.alpha
        self._update(alpha=self.alpha)
    def set_size(self,width,height):
        self.project_config.app.update(cheatsheet_width=max(320,min(int(width),self.master.winfo_screenwidth())),cheatsheet_height=max(240,min(int(height),self.master.winfo_screenheight())))
        if self._adaptive_base_size is not None:
            self._temporary_size=(self.project_config.app['cheatsheet_width'],self.project_config.app['cheatsheet_height'])
        self._update(width=self._geometry()[0],height=self._geometry()[1])
    def clear_temporary_size(self):self.clear_adaptive_size()
    def clear_adaptive_size(self):
        self._temporary_size=self._adaptive_base_size=self._adaptive_reference_scale=None
    def set_adaptive_size(self,width,height,reference_scale):
        self._adaptive_base_size=(max(320,int(width)),max(240,int(height)))
        self._adaptive_reference_scale=max(.01,float(reference_scale))
        self._temporary_size=self._adaptive_base_size
    def adaptive_size_for_scale(self,scale):
        from ..gui import CheatSheetWindow
        return CheatSheetWindow.adaptive_size_for_scale(self,scale)
    def _configure_image_adaptive_size(self,image,*,reserved_height=34):
        if getattr(self.master,'_qt_preview_game_mode',None)=='phosphorosis' and image is not None:
            configured=max(320,int(self.project_config.app.get('cheatsheet_width',760)))
            width=min(configured,int(self.master.winfo_screenwidth()*.72))
            height=min(round(width*image.shape[0]/image.shape[1])+reserved_height,int(self.master.winfo_screenheight()*.88))
            width=min(width,max(320,round(max(1,height-reserved_height)*image.shape[1]/image.shape[0])))
            self.set_adaptive_size(width,max(240,height),configured/760)
            return
        from ..gui import CheatSheetWindow
        CheatSheetWindow._configure_image_adaptive_size(self,image,reserved_height=reserved_height)
    def _trim_dark_border(self,image):
        from ..gui import CheatSheetWindow
        return CheatSheetWindow._trim_dark_border(self,image)
