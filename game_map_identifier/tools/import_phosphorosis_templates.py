"""Import a clean template batch losslessly, preserving other export variants."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image
from src.distribution import atomic_json
from src.phosphorosis_templates import FLOOR_MAPPINGS, NATIVE_VARIANT, SOURCE_TO_GAME_FLOOR, VARIANT, catalog_directory, load_catalog

FILES = tuple(f'floor-{i}.png' for i in range(1, 5)) + ('floors-horizontal.png', 'floors-vertical.png')


def import_package(source: Path, root: Path, difficulty: str, expected_count=None, *, variant=VARIANT) -> dict:
    source, root = Path(source).resolve(), Path(root).resolve()
    destination = catalog_directory(root, difficulty)
    maps, copies, seen = [], [], set()
    if variant not in FLOOR_MAPPINGS:
        raise ValueError(f'未知底图类型：{variant}')
    directories = sorted(source.rglob(variant), key=lambda p: p.parent.name)
    for directory in directories:
        if not directory.is_dir():
            continue
        map_id = directory.parent.name
        if not map_id.isascii() or not map_id.isdigit() or int(map_id) <= 0 or map_id in seen:
            raise ValueError(f'无效或重复地图编号：{directory}')
        seen.add(map_id)
        layout = {'map_id': map_id, 'source_directory': directory.relative_to(source).as_posix(), 'floors': [], 'overviews': []}
        if variant != VARIANT:
            layout['variant'] = variant
        for name in FILES:
            path = directory / name
            raw = path.read_bytes()
            with Image.open(path) as image:
                image.load()
                if image.format != 'PNG':
                    raise ValueError(f'模板并非 PNG：{path}')
                if variant == NATIVE_VARIANT and name.startswith('floor-') and 'A' not in image.getbands():
                    raise ValueError(f'原生楼层底图缺少透明通道：{path}')
                width, height = image.size
            relative = f'templates/{map_id}/{variant}/{name}'
            record = dict(file=relative, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), width=width, height=height)
            if name.startswith('floor-'):
                number = int(name[6:-4])
                record.update(source_floor=number, game_floor=FLOOR_MAPPINGS[variant][number])
                layout['floors'].append(record)
            else:
                record['role'] = 'source_overview_only'
                layout['overviews'].append(record)
            target = destination / relative
            if target.exists() and target.read_bytes() != raw:
                raise FileExistsError(f'目标已有不同内容，未覆盖：{target}')
            copies.append((path, target))
        layout['floors'].sort(key=lambda r: -r['game_floor'])
        maps.append(layout)
    if not maps:
        raise ValueError(f'未发现 {variant} 模板：{source}')
    manifest_path = destination / 'templates.json'
    previous = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
    for layout in previous.get('maps', []):
        if layout['map_id'] in seen:
            if layout.get('variant', VARIANT) != variant:
                raise ValueError(f"不同版本的地图编号重复：{layout['map_id']}")
        elif variant == NATIVE_VARIANT or layout.get('variant', VARIANT) != variant:
            maps.append(layout)
            seen.add(layout['map_id'])
    maps.sort(key=lambda layout: int(layout['map_id']))
    expected = {f'{i:02d}' for i in range(1, expected_count + 1)} if expected_count else seen
    manifest = dict(schema_version=1, game_mode='phosphorosis', difficulty=difficulty, variant=VARIANT,
        source_package=previous.get('source_package', source.name) if variant != VARIANT else source.name,
        source_to_game_floor={str(k): v for k, v in SOURCE_TO_GAME_FLOOR.items()},
        missing_map_ids=sorted((expected | set(previous.get('missing_map_ids', []))) - seen), maps=maps)
    # Preflight every file before copying. No image rewriting, renaming or fallback.
    for path, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(path, target)
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
        digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()[:12]
        backup = manifest_path.with_name(f'templates.before-{digest}.json')
        if not backup.exists():
            shutil.copy2(manifest_path, backup)
    atomic_json(manifest_path, manifest)
    catalog = load_catalog(root, difficulty, verify_hashes=True)
    return dict(difficulty=difficulty, maps=len(catalog.map_ids), floors=len(catalog.floors),
                images=len(copies), missing_map_ids=catalog.missing_map_ids, manifest=str(manifest_path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--difficulty', required=True, choices=('difficulty', 'nightmare'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--expected-count', type=int)
    parser.add_argument('--variant', choices=(VARIANT, NATIVE_VARIANT), default=VARIANT)
    args = parser.parse_args()
    print(json.dumps(import_package(args.source, args.root, args.difficulty, args.expected_count, variant=args.variant), ensure_ascii=True))
