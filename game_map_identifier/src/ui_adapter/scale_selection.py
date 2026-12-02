"""Selection-based Scale commands, ready for the pending Settings design.

Client pixels are converted through the same localization ROI transform;
the durable Scale schema stays ROI-based. This module does not create UI.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

from ..location_capture import scale_location_local_roi, scale_location_reference_roi
from ..scale_store import SavedScale, saved_scale_records, update_saved_scale


def resolution_size(value):
    match = re.fullmatch(r'(\d+)[x×](\d+)', str(value).strip().lower())
    if not match or min(map(int, match.groups())) <= 0:
        raise ValueError('请选择有效的客户端分辨率')
    return tuple(map(int, match.groups()))


def resolution_name(size):
    return f'{size[0]}x{size[1]}'


class ScaleSelection:
    def __init__(self, backend):
        self.backend = backend
        self.config = backend.project_config

    def _path(self, value):
        path = Path(value)
        return path if path.is_absolute() else self.config.root_dir / path

    def reference_size(self):
        value = self.config.app.get('alignment_reference_capture_size', (2560, 1440))
        return resolution_size(resolution_name(value))

    def client_options(self):
        """Audited game profiles plus reference; ignore helper/test window titles."""
        app = self.config.app
        reference = self.reference_size()
        choices = {reference: {'reference'}}
        path = self._path(app.get('game_window_profile_path', 'config/window_capture_profiles.json'))
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError):
            data = {}
        titles = {'第五人格', 'identity v', 'identityv'}
        explicit = str(app.get('game_window_title', '')).strip().casefold()
        if explicit:
            titles.add(explicit)
        for item in data.get('profiles', {}).values():
            if not isinstance(item, dict) or str(item.get('window_title', '')).strip().casefold() not in titles:
                continue
            try:
                size = resolution_size(resolution_name(item['client_size']))
                self.roi_size(size)
            except (ValueError, KeyError, IndexError, TypeError):
                continue
            choices.setdefault(size, set()).add('game_window_profile')
        # Fixed capture has no client-size transform, so only its reference is safe.
        if not app.get('alignment_fullscreen_transform_enabled', False):
            choices = {reference: {'reference'}}
        return [dict(value=resolution_name(size), label=f'{size[0]} × {size[1]}',
                     sources=sorted(sources), reference=size == reference,
                     roi_size=list(self.roi_size(size)))
                for size, sources in sorted(choices.items())]

    def roi_size(self, client_size):
        """Mirror capture_location_roi, including the two-pixel edge correction."""
        app = self.config.app
        reference = self.reference_size()
        map_roi = tuple(app[str(app.get('alignment_map_roi_key', 'alignment_map_roi'))])
        capture_roi = tuple(app[str(app.get('alignment_screen_capture_roi_key', 'alignment_screen_capture_roi'))])
        if not app.get('alignment_fullscreen_transform_enabled', False):
            if client_size != reference:
                raise ValueError('固定截图模式只能使用基准客户端分辨率')
            return map_roi[2:4]
        capture = scale_location_reference_roi(capture_roi, reference_size=reference, target_size=client_size)
        x, y, width, height = scale_location_local_roi(map_roi, reference_size=reference, target_size=client_size)
        overflow_x, overflow_y = x + width - capture[2], y + height - capture[3]
        if 0 < overflow_x <= 2:
            width -= overflow_x
        if 0 < overflow_y <= 2:
            height -= overflow_y
        if min(width, height) <= 0 or x < 0 or y < 0 or x + width > capture[2] or y + height > capture[3]:
            raise ValueError('当前截图配置不能转换该客户端分辨率')
        return width, height

    def layout_options(self, profile):
        from ..gui import resolve_floor_template_path
        if profile not in ('difficulty', 'nightmare'):
            raise ValueError('未知 Scale 难度')
        app = self.config.app
        prefix = 'map' if profile == 'difficulty' else 'nightmare'
        floors = ('1st', '2nd') if profile == 'difficulty' else ('b1', '1st', '2nd')
        candidates = set(self.config.maps)
        scale_app = self.backend._scale_storage_app_config(profile)
        candidates.update(record.map_id for record in saved_scale_records(self.config.root_dir, scale_app))
        directory_keys = ('floor_template_maps_dir', 'second_floor_template_maps_dir') if profile == 'difficulty' else ('nightmare_clean_template_dir',)
        for key in directory_keys:
            directory = self._path(app[key]) if app.get(key) else None
            if directory and directory.is_dir():
                for path in directory.iterdir():
                    match = re.match(rf'^{prefix}_(\d+)(?:_|$)', path.stem)
                    if match:
                        candidates.add(f'{prefix}_{int(match.group(1)):02d}')
                    elif profile == 'nightmare' and path.is_dir():
                        match = re.fullmatch(r'(\d+)(?:_TBD)?', path.name)
                        if match:
                            candidates.add(f'{prefix}_{int(match.group(1)):02d}')
        numbers = sorted({int(match.group(1)) for value in candidates
                          if (match := re.fullmatch(rf'{prefix}_(\d+)(?:_(?:b1|1st|2nd))?', value))})
        result = []
        for number in numbers:
            for floor in floors:
                map_id = f'{prefix}_{number:02d}_{floor}'
                path = resolve_floor_template_path(app, map_id, floor)
                if path is None or not path.is_file():
                    continue
                result.append(dict(value=map_id, label=map_id,
                                   floor=floor, template_path=str(path)))
        return result

    def catalog(self, profile):
        return dict(profile=profile, layouts=self.layout_options(profile), clients=self.client_options())

    def _layout(self, profile, map_id):
        return next((item for item in self.layout_options(profile) if item['value'] == map_id), None)

    def preview(self, profile, map_id, floor=None):
        from ..utils import imread_unicode
        # Browsing another floor changes only the preview, never the form's ID.
        layouts = self.layout_options(profile)
        selected = next((item for item in layouts if item['value'] == map_id), None)
        if selected is None:
            raise ValueError('该布局不属于当前难度或缺少干净模板')
        base = map_id.rsplit('_', 1)[0]
        available = [item for item in layouts if item['value'].rsplit('_', 1)[0] == base]
        requested = selected['floor'] if floor is None else floor
        item = next((item for item in available if item['floor'] == requested), None)
        if item is None:
            raise ValueError('该布局没有所选楼层的干净模板')
        image = imread_unicode(Path(item['template_path']))
        if image is None:
            raise ValueError('干净模板无法读取')
        index = available.index(item)
        labels = {'b1': '负一楼', '1st': '一楼', '2nd': '二楼'}
        return dict(profile=profile, map_id=item['value'], selected_map_id=map_id,
                    floor=item['floor'], floor_label=labels[item['floor']], image=image,
                    floor_index=index, floor_count=len(available),
                    available_floors=[dict(floor=value['floor'], label=labels[value['floor']])
                                      for value in available],
                    previous_floor=available[(index - 1) % len(available)]['floor'],
                    next_floor=available[(index + 1) % len(available)]['floor'])

    def save(self, profile, map_id, client_resolution, value, identity=None):
        if self._layout(profile, map_id) is None:
            raise ValueError('请选择当前难度的有效布局 ID')
        client = resolution_name(resolution_size(client_resolution))
        option = next((item for item in self.client_options() if item['value'] == client), None)
        if option is None:
            raise ValueError('请选择已确认兼容的游戏客户端分辨率')
        app = self.backend._scale_storage_app_config(profile)
        records = saved_scale_records(self.config.root_dir, app)
        roi_resolution = resolution_name(option['roi_size'])
        if identity is not None:
            record = next((r for r in records if (r.kind, r.map_id, r.resolution) == tuple(identity)), None)
            if record is None:
                raise ValueError('记录已变更，请刷新后重试')
            expected = client if record.kind == 'baseline' else roi_resolution
            if record.map_id != map_id or record.resolution != expected:
                raise ValueError('已有记录的布局与客户端不可修改，请新增记录')
        else:
            # A reference confirmed entry would be hidden by an existing baseline.
            # Update/create that baseline so the saved value actually owns runtime.
            if option['reference']:
                record = SavedScale('baseline', map_id, client, float(value))
            else:
                record = SavedScale('confirmed', map_id, roi_resolution, float(value))
        update_saved_scale(self.config.root_dir, app, record, float(value))
        self.backend._semantic_cv_scale_cache.clear()
        self.backend._semantic_cv_device_multiplier_cache.clear()
        self.backend.status_var.set(f'已保存 {map_id} / 客户端 {client} 的 Scale')
        return record.kind, record.map_id, record.resolution
