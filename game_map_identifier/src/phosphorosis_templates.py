"""Independent clean-template catalog, addressed by actual negative game floors.

Legacy exports count from the bottom. Native transparent exports count from B1.
Composite exports are archived references, never individual localization targets.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .game_modes import get_mode_option

SOURCE_TO_GAME_FLOOR = {4: -1, 3: -2, 2: -3, 1: -4}
GAME_FLOORS = (-1, -2, -3, -4)
VARIANT = 'default-with-background'
NATIVE_VARIANT = 'default'
FLOOR_MAPPINGS = {VARIANT: SOURCE_TO_GAME_FLOOR, NATIVE_VARIANT: {-floor: floor for floor in GAME_FLOORS}}


def catalog_directory(root: Path, difficulty: str) -> Path:
    option = get_mode_option('phosphorosis', difficulty)
    return Path(root) / 'assets' / option.resource_namespace


@dataclass(frozen=True)
class FloorTemplate:
    difficulty: str
    map_id: str
    game_floor: int
    source_floor: int
    path: Path
    width: int
    height: int
    sha256: str

    @property
    def key(self) -> str:
        return f'phosphorosis/{self.difficulty}/{self.map_id}/b{-self.game_floor}'

    @property
    def floor_label(self) -> str:
        return f'{self.game_floor}楼'


class TemplateCatalog:
    def __init__(self, difficulty: str, floors: tuple[FloorTemplate, ...], missing_map_ids=()):
        self.difficulty = difficulty
        self.floors = floors
        self.map_ids = tuple(dict.fromkeys(item.map_id for item in floors))
        self.missing_map_ids = tuple(missing_map_ids)
        self._index = {(item.map_id, item.game_floor): item for item in floors}

    def floor(self, map_id: str, game_floor: int) -> FloorTemplate:
        if type(game_floor) is not int or game_floor not in GAME_FLOORS:
            raise ValueError('磷光症楼层必须是游戏中的 -1、-2、-3 或 -4')
        # Unknown layouts must never fall back to another map or difficulty.
        return self._index[(map_id, game_floor)]


def load_catalog(root: Path, difficulty: str, *, verify_hashes=False) -> TemplateCatalog:
    directory = catalog_directory(root, difficulty)
    manifest_path = directory / 'templates.json'
    data = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (data.get('schema_version'), data.get('game_mode'), data.get('difficulty'), data.get('variant')) != (1, 'phosphorosis', difficulty, VARIANT):
        raise ValueError(f'磷光症模板目录身份不匹配：{manifest_path}')
    if data.get('source_to_game_floor') != {str(k): v for k, v in SOURCE_TO_GAME_FLOOR.items()}:
        raise ValueError('磷光症模板楼层映射不匹配')
    floors = []
    seen = set()
    for layout in data['maps']:
        map_id = layout['map_id']
        if not isinstance(map_id, str) or not map_id.isascii() or not map_id.isdigit() or int(map_id) <= 0 or map_id in seen:
            raise ValueError('无效或重复的磷光症地图编号')
        seen.add(map_id)
        variant = layout.get('variant', VARIANT)
        if variant not in FLOOR_MAPPINGS:
            raise ValueError(f'地图 {map_id} 的模板版本无效')
        records = layout['floors']
        if len(records) != 4 or {r['game_floor'] for r in records} != set(GAME_FLOORS):
            raise ValueError(f'地图 {map_id} 必须恰好包含四个游戏楼层')
        for record in sorted(records, key=lambda r: -r['game_floor']):
            source = record['source_floor']
            game = record['game_floor']
            if type(source) is not int or type(game) is not int or FLOOR_MAPPINGS[variant].get(source) != game:
                raise ValueError(f'地图 {map_id} 的楼层对应错误')
            relative = f'templates/{map_id}/{variant}/floor-{source}.png'
            if record['file'] != relative:
                raise ValueError(f'地图 {map_id} 的模板路径错误')
            path = directory / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            if verify_hashes and hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
                raise ValueError(f'模板校验失败：{path}')
            floors.append(FloorTemplate(difficulty, map_id, game, source, path,
                                        record['width'], record['height'], record['sha256']))
    missing = data.get('missing_map_ids', [])
    if seen.intersection(missing):
        raise ValueError('缺失地图清单与已导入地图重复')
    return TemplateCatalog(difficulty, tuple(floors), missing)


def resource_summary(root: Path) -> dict:
    """Small settings payload; no PNG decode or recognizer startup on UI requests."""
    result = {}
    for difficulty in ('difficulty', 'nightmare'):
        manifest = catalog_directory(root, difficulty) / 'templates.json'
        if not manifest.exists():
            result[difficulty] = {'status': 'absent', 'map_count': 0, 'floor_count': 0}
            continue
        try:
            catalog = load_catalog(root, difficulty)
            result[difficulty] = dict(status='imported', map_count=len(catalog.map_ids),
                floor_count=len(catalog.floors), map_ids=catalog.map_ids,
                missing_map_ids=catalog.missing_map_ids, game_floors=GAME_FLOORS)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            result[difficulty] = {'status': 'invalid', 'map_count': 0, 'floor_count': 0, 'error': str(exc)}
    return result
