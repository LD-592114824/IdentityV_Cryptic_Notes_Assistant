"""Settings commands reuse the existing config and Scale storage contracts.

Only called on the backend GUI thread. Drafts live in the settings view; saved
configuration and runtime objects remain the authoritative application state.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from ..config import save_app_config
from ..scale_store import (
    saved_scale_records, scale_client_resolution,
    add_confirmed_scale, update_saved_scale, delete_saved_scale,
)

ROUTE_OPTIONS = {
    'route_map_version': ('lianghapi', 'zhanshi'),
    'lianghapi_cheatsheet_mode': ('single', 'dual'),
    'difficulty_zhanshi_route_variant': ('full_coffin', 'fast'),
    'nightmare_route_map_version': ('clean_template', 'zhanshi', 'lianghapi'),
    'nightmare_cheatsheet_mode': ('single', 'triple'),
    'nightmare_lianghapi_cheatsheet_mode': ('single', 'triple'),
    'nightmare_zhanshi_route_variant': ('fast', 'full_coffin'),
}


def cache_stats(root: Path) -> dict:
    """Count the same deletable files as clear_recognition_cache, excluding logs."""
    count = total = 0
    debug = root / 'assets' / 'debug'
    if debug.is_dir():
        for path in debug.rglob('*'):
            if path.name == '.gitkeep' or 'runtime_diagnostics' in path.parts:
                continue
            try:
                if path.is_file():
                    total += path.stat().st_size
                    count += 1
            except OSError:
                continue
    return {'count': count, 'bytes': total}


class SettingsAdapter:
    def __init__(self, backend):
        self.backend = backend

    def snapshot(self, profile=None):
        from ..gui import (HOTKEY_DEFAULTS, HOTKEY_LABELS, hotkey_binding_display_name,
            game_map_toggle_display_name, nightmare_route_map_version,
            nightmare_lianghapi_cheatsheet_mode, nightmare_zhanshi_route_variant,
            difficulty_zhanshi_route_variant)
        b = self.backend
        app = b.project_config.app
        profile = profile or b.recognition_profile.key
        if profile not in ('difficulty', 'nightmare'):
            raise ValueError('未知 Scale 模式')
        scale_app = b._scale_storage_app_config(profile)
        records = []
        for record in saved_scale_records(b.project_config.root_dir, scale_app):
            item = asdict(record)
            item['client'] = scale_client_resolution(scale_app, record)
            records.append(item)
        route = {key: app.get(key, values[0]) for key, values in ROUTE_OPTIONS.items()}
        route.update(
            nightmare_route_map_version=nightmare_route_map_version(app),
            nightmare_lianghapi_cheatsheet_mode=nightmare_lianghapi_cheatsheet_mode(app),
            nightmare_zhanshi_route_variant=nightmare_zhanshi_route_variant(app),
            difficulty_zhanshi_route_variant=difficulty_zhanshi_route_variant(app),
        )
        binding = str(app.get('game_map_toggle_button', 'right'))
        return dict(route_import_root=str(b.project_config.root_dir), profile=profile, hotkeys=dict(b._hotkeys),
            hotkey_labels=dict(HOTKEY_LABELS), defaults=dict(HOTKEY_DEFAULTS),
            hotkey_names={k: hotkey_binding_display_name(v) for k,v in b._hotkeys.items()},
            map_binding=binding, map_name=game_map_toggle_display_name(binding),
            route=route, records=records, phosphorosis_templates=self.phosphorosis_resources(),
            phosphorosis_routes={d:self.phosphorosis_route(d) for d in ('difficulty','nightmare')},
            phosphorosis_hotkeys=self.phosphorosis_hotkeys())

    def phosphorosis_hotkeys(self):
        from ..phosphorosis_runtime import configured_hotkeys
        return configured_hotkeys(self.backend.project_config.app)

    def validate_phosphorosis_hotkey(self, action, binding, hotkeys, map_binding):
        from ..phosphorosis_runtime import HOTKEY_DEFAULTS
        from ..gui import hotkey_binding_identity
        if action not in HOTKEY_DEFAULTS or hotkey_binding_identity(binding) is None:
            raise ValueError('无效的磷光症热键')
        conflict=self.binding_conflict(action,binding,hotkeys,map_binding)
        if conflict:raise ValueError(f'按键已用于 {conflict}，原值已保留')

    def save_phosphorosis_hotkeys(self, values):
        from ..phosphorosis_runtime import HOTKEY_DEFAULTS
        if set(values)!=set(HOTKEY_DEFAULTS):raise ValueError('磷光症热键列表不完整')
        for action,binding in values.items():
            self.validate_phosphorosis_hotkey(action,binding,values,self.backend.project_config.app.get('game_map_toggle_button','right'))
        from ..hotkey_text import bindings,capture,render
        old=bindings(self.backend)
        self._persist({'phosphorosis_hotkeys':dict(values)})
        joint=getattr(self.backend,'_phosphorosis',None)
        if joint and joint.active:
            joint.message=render(capture(joint.message,old),bindings(self.backend))
        refresh=getattr(getattr(self.backend,'cheatsheet',None),'refresh_bindings',None)
        if callable(refresh):refresh()

    def phosphorosis_resources(self):
        from ..phosphorosis_templates import resource_summary
        return resource_summary(self.backend.project_config.root_dir)

    def binding_conflict(self, action, binding, hotkeys, map_binding):
        from ..gui import (HOTKEY_LABELS, hotkey_binding_identity,
                          game_map_toggle_binding_identity)
        identity = hotkey_binding_identity(binding) if action != 'map_key' else game_map_toggle_binding_identity(binding)
        if identity is None:
            return '无法识别该按键'
        reserved = {('key', 0x71): '停止 SCALE 搜索（F2）',
                        ('key', 0x72): '返回上一步（F3）',
                        ('key', 0x1B): '关闭路线图虚像（Esc）'}
        if identity in reserved:
            return reserved[identity]
        if action != 'map_key':
            if identity == game_map_toggle_binding_identity(map_binding):
                return '游戏地图键'
        for key, value in hotkeys.items():
            if key != action and identity == hotkey_binding_identity(value):
                from ..phosphorosis_runtime import HOTKEY_LABELS as JOINT_LABELS
                return HOTKEY_LABELS.get(key, JOINT_LABELS.get(key,key))
        return None

    def validate_draft(self, action, binding, hotkeys, map_binding):
        from ..gui import HOTKEY_DEFAULTS
        if action not in (*HOTKEY_DEFAULTS, 'map_key'):
            raise ValueError('未知热键动作')
        conflict = self.binding_conflict(action, binding, hotkeys, map_binding)
        if conflict:
            raise ValueError(f'按键已用于 {conflict}，原值已保留')

    def _persist(self, changes):
        b = self.backend
        updated = dict(b.project_config.app)
        updated.update(changes)
        save_app_config(b.project_config.app_config_path, updated)
        b.project_config.app.update(changes)

    def save_hotkeys(self, values):
        from ..gui import HOTKEY_DEFAULTS
        if set(values) != set(HOTKEY_DEFAULTS):
            raise ValueError('热键列表不完整')
        for action, binding in values.items():
            self.validate_draft(action, binding, values, self.backend.project_config.app.get('game_map_toggle_button','right'))
        from ..hotkey_text import bindings,capture,render
        old=bindings(self.backend)
        self._persist({'hotkeys': dict(values)})
        self.backend._hotkeys = dict(values)
        for name in ('status_var','result_var'):
            var=getattr(self.backend,name,None)
            if var is not None and hasattr(var,'get'):var.set(render(capture(var.get(),old),bindings(self.backend)))
        self.backend._refresh_hotkey_dependent_ui()
        self.backend.status_var.set('自定义热键已保存并立即生效')

    def save_map_key(self, binding):
        from ..gui import game_map_toggle_display_name
        self.validate_draft('map_key', binding, self.backend._hotkeys, binding)
        conflict=self.binding_conflict('map_key',binding,self.phosphorosis_hotkeys(),binding)
        if conflict:raise ValueError(f'按键已用于磷光症 {conflict}')
        self._persist({'game_map_toggle_button': binding})
        display = game_map_toggle_display_name(binding)
        self.backend.game_map_toggle_var.set(f'游戏地图键：{display}')
        self.backend.status_var.set(f'游戏内打开地图按键已设置为：{display}')

    def save_route(self, changes):
        if set(changes) - set(ROUTE_OPTIONS):
            raise ValueError('未知路线图设置')
        for key, value in changes.items():
            if value not in ROUTE_OPTIONS[key]:
                raise ValueError(f'无效路线选项：{key}')
        self._persist(changes)
        b = self.backend
        b._semantic_cv_image_cache.clear()
        b._semantic_cv_route_crop_cache.clear()
        b._semantic_cv_affine_cache.clear()
        b._semantic_cv_piecewise_route_cache.clear()
        b._reset_route_overlay_for_route_version_change()
        b._render_main_window_controls()
        if b._side_door_structure_confirmed and b._active_route_layout_id() is not None:
            b._show_active_route_layout()
        b.status_var.set('困难/噩梦小抄显示设置已保存。')

    def refresh_custom_routes(self):
        b=self.backend
        b._custom_routes_revision=getattr(b,'_custom_routes_revision',0)+1
        for name in ('_semantic_cv_image_cache','_semantic_cv_route_crop_cache','_semantic_cv_affine_cache','_semantic_cv_piecewise_route_cache'):
            cache=getattr(b,name,None)
            if cache is not None:cache.clear()
        joint=getattr(b,'_phosphorosis',None)
        if joint and joint.active:joint.refresh_display()
        if getattr(b,'_side_door_structure_confirmed',False):b._show_active_route_layout()
        b.status_var.set('自定义路线已保存，小抄已刷新；下次定位使用所选虚像。')

    def phosphorosis_route(self, difficulty):
        from ..phosphorosis_routes import preferences,available_sources,missing_route_maps
        from ..phosphorosis_templates import catalog_directory,load_catalog
        root=self.backend.project_config.root_dir
        source,layout=preferences(self.backend.project_config.app,difficulty)
        available=['clean_template']
        missing={}
        if (catalog_directory(root,difficulty)/'routes.json').is_file():
            catalog=load_catalog(root,difficulty)
            available=available_sources(root,catalog)
            missing=missing_route_maps(root,catalog)
        return dict(source=source,layout=layout,available=available,missing_maps=missing)

    def save_phosphorosis_route(self, difficulty, changes):
        from ..phosphorosis_routes import LAYOUTS
        if difficulty not in ('difficulty','nightmare') or not changes or set(changes)-{'source','layout'}:
            raise ValueError('未知磷光症路线设置')
        options=self.phosphorosis_route(difficulty)
        if 'source' in changes and changes['source'] not in options['available']:
            raise ValueError('所选路线尚无可用素材')
        if 'layout' in changes and changes['layout'] not in LAYOUTS:
            raise ValueError('未知小抄视图')
        settings=dict(self.backend.project_config.app.get('phosphorosis_routes',{}))
        settings[difficulty]={'source':options['source'],'layout':options['layout'],**changes}
        self._persist({'phosphorosis_routes':settings})
        joint=getattr(self.backend,'_phosphorosis',None)
        if joint and joint.active and joint.difficulty==difficulty:
            joint.refresh_display()

    def save_scale(self, profile, identity, map_id, resolution, value):
        b = self.backend
        app = b._scale_storage_app_config(profile)
        if profile not in ('difficulty','nightmare'):
            raise ValueError('未知 Scale 模式')
        if identity is None:
            prefix = 'nightmare_' if profile == 'nightmare' else 'map_'
            if not map_id.strip().lower().startswith(prefix):
                raise ValueError(f'当前表格只允许 {prefix} 开头的布局 ID')
            record = add_confirmed_scale(b.project_config.root_dir, app, map_id, resolution.replace('×','x'), float(value))
        else:
            record = self._existing_record(profile, identity)
            update_saved_scale(b.project_config.root_dir, app, record, float(value))
        self._clear_scale_caches()
        b.status_var.set(f'已保存 {record.map_id} / {record.resolution} 的 Scale：{float(value):.12g}')
        return (record.kind, record.map_id, record.resolution)

    def _existing_record(self, profile, identity):
        records = saved_scale_records(self.backend.project_config.root_dir, self.backend._scale_storage_app_config(profile))
        record = next((r for r in records if (r.kind,r.map_id,r.resolution)==tuple(identity)),None)
        if record is None:
            raise ValueError('该记录已变更，请刷新后重试')
        return record

    def delete_scale(self, profile, identity):
        record = self._existing_record(profile, identity)
        delete_saved_scale(self.backend.project_config.root_dir, self.backend._scale_storage_app_config(profile), record)
        self._clear_scale_caches()
        self.backend.status_var.set('Scale 记录已删除')

    def _clear_scale_caches(self):
        self.backend._semantic_cv_scale_cache.clear()
        self.backend._semantic_cv_device_multiplier_cache.clear()

    def scale_selection_catalog(self, profile):
        from .scale_selection import ScaleSelection
        return ScaleSelection(self.backend).catalog(profile)

    def scale_template_preview(self, profile, map_id, floor=None):
        from .scale_selection import ScaleSelection
        return ScaleSelection(self.backend).preview(profile, map_id, floor)

    def save_client_scale(self, profile, map_id, client_resolution, value, identity=None):
        from .scale_selection import ScaleSelection
        return ScaleSelection(self.backend).save(profile, map_id, client_resolution, value, identity)
