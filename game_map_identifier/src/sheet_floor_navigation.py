"""Single-sheet browsing shared by the HUD button and configurable hotkey.

The selected display floor never overwrites the recognizer's actual floor.
Call sync once per published result and use the same next() for HUD/key input.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np

ACTION = 'cycle_sheet_floor'
DEFAULT_BINDING = 'F6'
LABEL = '切换小抄楼层'
FLOORS = {
    ('misfortune', 'difficulty'): ('1st', '2nd'),
    ('misfortune', 'nightmare'): ('2nd', '1st', 'b1'),
    ('phosphorosis', 'difficulty'): ('-1', '-2', '-3', '-4'),
    ('phosphorosis', 'nightmare'): ('-1', '-2', '-3', '-4'),
}


def floor_label(floor):
    return {'1st': '1楼', '2nd': '2楼', 'b1': '-1楼'}.get(str(floor), str(floor)+'楼')


def suggested_binding(bindings, map_binding='right'):
    """Migrate without stealing a previously customized key; persist on approval."""
    from .gui import hotkey_binding_identity, game_map_toggle_binding_identity
    used = {hotkey_binding_identity(v) for k,v in bindings.items() if k != ACTION}
    used.update({game_map_toggle_binding_identity(map_binding), ('key', 0x1B),
                 hotkey_binding_identity('F2'), hotkey_binding_identity('F3')})
    for candidate in (bindings.get(ACTION, DEFAULT_BINDING), DEFAULT_BINDING,
                      *(f'F{i}' for i in range(1, 13))):
        identity = hotkey_binding_identity(candidate)
        if identity is not None and identity not in used:return candidate
    raise ValueError('没有可用默认键，请为切换小抄楼层选择一个按键')


def single_sheet_enabled(app, mode, difficulty, map_id=''):
    """Match actual current display policies, including forced author overviews."""
    if mode == 'phosphorosis':
        from .phosphorosis_routes import preferences
        source, layout = preferences(app, difficulty)
        return layout == 'single' and source != 'zhanshi'
    if mode != 'misfortune' or difficulty not in ('difficulty', 'nightmare'):return False
    if difficulty == 'difficulty':
        return (app.get('route_map_version', 'lianghapi') == 'lianghapi'
                and app.get('lianghapi_cheatsheet_mode', 'single') == 'single')
    from .gui import nightmare_route_map_version, nightmare_clean_template_only, nightmare_lianghapi_single_cheatsheet_enabled
    source = nightmare_route_map_version(app)
    if source == 'clean_template' or nightmare_clean_template_only(app, map_id):
        return app.get('nightmare_cheatsheet_mode', 'single') == 'single'
    return nightmare_lianghapi_single_cheatsheet_enabled(app)


@dataclass(frozen=True)
class SheetContext:
    mode: str
    difficulty: str
    map_id: str
    actual_floor: str
    round_token: object
    result_token: object
    single: bool = True
    busy: bool = False
    # Route settings/custom revision changes invalidate the display cache.
    route_revision: object = None


@dataclass(frozen=True)
class SheetView:
    revision: int
    image: object
    floor: str | None
    actual_floor: str | None
    visible: bool
    enabled: bool
    caption: str
    status: str


class SheetFloorNavigator:
    def __init__(self):
        self.context = None
        self.selected = None
        self._pages = {}
        self._loader = None
        self.revision = 0

    def clear(self):
        self.context = self.selected = self._loader = None
        self._pages.clear()
        self.revision += 1

    @staticmethod
    def _image(image):
        if not isinstance(image, np.ndarray) or image.ndim != 3 or not image.size:
            raise ValueError('楼层路线图尚不可用')
        result = image.copy(); result.flags.writeable = False
        return result

    def sync(self, context: SheetContext, current_image, loader: Callable[[str], np.ndarray]):
        floors = FLOORS.get((context.mode, context.difficulty), ())
        if context.actual_floor not in floors:raise ValueError('当前楼层不属于此模式')
        same = self.context is not None and all(getattr(self.context, k) == getattr(context, k)
            for k in ('mode','difficulty','map_id','actual_floor','round_token','result_token','route_revision','single'))
        image = self._image(current_image)
        if not same:
            # Validate before replacing a valid old view. The supplied current
            # image already includes correctly aligned actual-floor players.
            self._pages = {context.actual_floor: image}
            self.selected = context.actual_floor
        else:
            # A later player-marker receipt may refresh this same observation.
            self._pages[context.actual_floor] = image
        self.context = context; self._loader = loader
        self.revision += 1

    def view(self, binding=DEFAULT_BINDING):
        from .gui import hotkey_binding_display_name
        c = self.context
        visible = bool(c and c.single and self.selected in self._pages)
        actual = c.actual_floor if c else None
        status = '' if not visible else ('当前定位：'+floor_label(actual) if self.selected == actual
            else '查看 '+floor_label(self.selected)+' · 当前定位 '+floor_label(actual))
        return SheetView(self.revision, self._pages.get(self.selected), self.selected, actual,
                         visible, visible and not c.busy,
                         LABEL+'  '+hotkey_binding_display_name(binding), status)

    def next(self, *, expected_revision=None):
        view = self.view()
        if not view.enabled or (expected_revision is not None and expected_revision != self.revision):
            return False
        floors = FLOORS[(self.context.mode, self.context.difficulty)]
        target = floors[(floors.index(self.selected)+1) % len(floors)]
        if target not in self._pages:
            # Only alternate-floor pixels, without current-floor player marks.
            image = self._image(self._loader(target))
            self._pages[target] = image
        self.selected = target; self.revision += 1
        return True


def load_other_floor(backend, mode, difficulty, map_id, floor, *, catalog=None):
    """Read display assets only. No capture, matching, overlay or state mutation."""
    from .utils import imread_unicode
    from .custom_routes import resolve, legacy
    root = backend.project_config.root_dir; app = backend.project_config.app
    floor = str(floor)
    if floor not in FLOORS[(mode, difficulty)]:raise ValueError('无效楼层')
    image = None
    if mode == 'phosphorosis':
        from .phosphorosis_templates import load_catalog, catalog_directory
        from .phosphorosis_routes import preferences, _packs, _floor_assets, _registered_image
        catalog = catalog or load_catalog(root, difficulty)
        template = catalog.floor(map_id, int(floor))
        custom = resolve(root, 'phosphorosis-'+difficulty, map_id, floor, 'sheet')
        if custom:image = imread_unicode(custom['path'])
        else:
            source, _ = preferences(app, difficulty)
            if source != 'clean_template':
                pair = _floor_assets(catalog_directory(root,difficulty), _packs(root,difficulty), source, template)
                if pair:image = _registered_image(pair, 'sheet')
            if image is None:image = imread_unicode(template.path)
    else:
        mid = backend._floor_map_id(map_id, floor)
        custom = legacy(root, mid, 'sheet')
        if custom:image = imread_unicode(custom['path'])
        elif difficulty == 'nightmare':
            from .gui import nightmare_route_map_version, nightmare_clean_template_only
            if nightmare_route_map_version(app) == 'clean_template' or nightmare_clean_template_only(app, mid):
                path = backend._resolve_nightmare_clean_template_path(mid, floor)
                if path is not None:image = imread_unicode(path)
            else:
                path = backend._resolve_route_template_path(mid)
                route = imread_unicode(path) if path is not None else None
                if route is not None:image = backend._nightmare_lianghapi_single_floor_image(route, mid)
        else:
            path = backend._resolve_route_template_path(mid)
            if path is not None:image = imread_unicode(path)
    if image is None:raise ValueError('无法读取 '+floor_label(floor)+' 路线图，已保留当前显示')
    return image
