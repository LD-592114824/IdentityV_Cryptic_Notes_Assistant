"""Retain action identities in displayed shortcut text, including restored HUDs."""
import re


def bindings(owner):
    from .gui import HOTKEY_DEFAULTS, hotkey_binding_display_name
    if getattr(owner, '_qt_preview_game_mode', '') == 'phosphorosis':
        from .phosphorosis_runtime import configured_hotkeys
        values = configured_hotkeys(owner.project_config.app)
    else:
        values = {**HOTKEY_DEFAULTS, **getattr(owner, '_hotkeys', {})}
    return {k: hotkey_binding_display_name(v) for k,v in values.items()}


class BoundText(str):
    """String-compatible snapshot with explicit action slots for future renders."""
    def __new__(cls, text, parts):
        obj = super().__new__(cls, text); obj.parts = parts; return obj

    def render(self, values):
        return ''.join(values.get(value, fallback) if action else value
                       for action,value,fallback in self.parts)


def capture(text, values):
    if isinstance(text, BoundText) or not isinstance(text, str):return text
    # Only instructional shortcut slots: never replace arbitrary letters in
    # SCALE, filenames, map numbers, floor labels, scores or user route names.
    names = {v:k for k,v in values.items() if v}
    if not names:return text
    keys = '|'.join(re.escape(k) for k in sorted(names,key=len,reverse=True))
    prefix = r'(?:按\s*|(?:等待|收到)\s+|(?:结构正确|确认结构|确认当前侧门结构|定位|切换布局)[（(]|(?:锁定地图|确定地图|新的一局|切换小抄楼层)\s+|^)'
    pattern = re.compile(r'('+prefix+r')('+keys+r')(?![A-Za-z0-9])')
    parts=[];end=0
    for match in pattern.finditer(text):
        a,b=match.span(2)
        # A leading key must be an action hint, not an arbitrary heading.
        if a == 0 and not re.match(r'\s*(?:地图识别|识别|定位|已停用|切换)',text[b:]):continue
        parts.append((False,text[end:a],''));parts.append((True,names[match[2]],match[2]));end=b
    if not parts:return text
    parts.append((False,text[end:],''));return BoundText(text,tuple(parts))


def render(text, values):
    return text.render(values) if isinstance(text,BoundText) else text


def content_text(content, values):
    if not content:return content
    kind,p=content;p=list(p)
    fields={'message':(0,), 'image_with_message':(2,), 'image_with_bottom_action':(2,4),
            'qt_confirmation':(1,3,4), 'qt_action':(0,2)}.get(kind,())
    for i in fields:p[i]=capture(p[i],values)
    return kind,tuple(p)
