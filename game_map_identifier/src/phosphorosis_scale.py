"""User-approved shared scale; independent of legacy mode calibration stores."""
import json
import math
from pathlib import Path


def load_scale_policy(root):
    path=Path(root)/'assets/modes/phosphorosis/scale_policy.json'
    data=json.loads(path.read_text(encoding='utf-8-sig'))
    value=data.get('scale_roi_to_template')
    if (data.get('schema_version')!=1 or data.get('game_mode')!='phosphorosis'
            or data.get('reference_client_size')!=[2560,1440]
            or isinstance(value,bool) or not isinstance(value,(int,float))
            or not math.isfinite(value) or value<=0):
        raise ValueError('磷光症统一 Scale 配置无效')
    overrides=data.get('map_overrides', {})
    if not isinstance(overrides,dict):
        raise ValueError('磷光症分图 Scale 配置无效')
    for difficulty, entries in overrides.items():
        if difficulty not in ('difficulty', 'nightmare') or not isinstance(entries, dict):
            raise ValueError('磷光症分图 Scale 配置无效')
        for value in entries.values():
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError('磷光症分图 Scale 必须为正数')
    return data


def template_scale(policy, floor):
    return policy.get('map_overrides', {}).get(floor.difficulty, {}).get(
        floor.map_id, policy['scale_roi_to_template'])


def rendering_scale(policy, canvas_scale=1.0, *, floor=None):
    if not math.isfinite(canvas_scale) or canvas_scale<=0:
        raise ValueError('游戏画布缩放比例无效')
    scale = policy['scale_roi_to_template'] if floor is None else template_scale(policy, floor)
    return canvas_scale / scale
