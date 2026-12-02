"""Protect negative-floor semantics, source fidelity and cross-mode isolation."""
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from src.game_modes import get_mode_option, ModeNotReadyError
from src.phosphorosis_templates import load_catalog, catalog_directory, resource_summary
from tools.import_phosphorosis_templates import import_package, FILES

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('difficulty,count,missing', [('difficulty',24,('06',)),('nightmare',20,())])
def test_imported_catalog_preserves_actual_game_floors_and_assets(difficulty,count,missing):
    catalog=load_catalog(ROOT,difficulty,verify_hashes=True)
    assert len(catalog.map_ids)==count and len(catalog.floors)==count*4
    assert catalog.missing_map_ids==missing
    for map_id in catalog.map_ids:
        for game,source in [(-1,4),(-2,3),(-3,2),(-4,1)]:
            if int(map_id)>=16: source=-game
            floor=catalog.floor(map_id,game)
            assert floor.source_floor==source and floor.path.name==f'floor-{source}.png'
            assert floor.floor_label==f'{game}楼'
            assert floor.key==f'phosphorosis/{difficulty}/{map_id}/b{-game}'
    with pytest.raises(ValueError):catalog.floor('01',4)
    with pytest.raises(KeyError):catalog.floor('999',-1)
    with pytest.raises(ModeNotReadyError):get_mode_option('phosphorosis',difficulty).require_runtime_profile()


def test_missing_difficulty_map_never_uses_nightmare_and_overviews_are_not_targets():
    hard=load_catalog(ROOT,'difficulty');nightmare=load_catalog(ROOT,'nightmare')
    with pytest.raises(KeyError):hard.floor('06',-1)
    assert nightmare.floor('06',-1).path.is_file()
    assert hard.floor('01',-1).path!=nightmare.floor('01',-1).path
    assert all('floors-' not in f.path.name for f in hard.floors+nightmare.floors)


def package(tmp_path):
    source=tmp_path/'source';directory=source/'date/01/default-with-background'
    directory.mkdir(parents=True)
    for index,name in enumerate(FILES):
        Image.new('RGBA',(8+index,10),(index*30,80,100,255)).save(directory/name)
    ignored=source/'date/01/special';ignored.mkdir()
    (ignored/'floor-4.png').write_bytes(b'not a template')
    return source,directory


def test_import_is_lossless_and_only_uses_named_variant(tmp_path):
    source,directory=package(tmp_path);target=tmp_path/'project'
    result=import_package(source,target,'difficulty',expected_count=2)
    assert result['missing_map_ids']==('02',)
    assert result['images']==6 and result['floors']==4
    for name in FILES:
        copied=catalog_directory(target,'difficulty')/'templates/01/default-with-background'/name
        assert copied.read_bytes()==(directory/name).read_bytes()
    assert not list(target.rglob('special'))
    assert import_package(source,target,'difficulty',expected_count=2)==result


def test_incomplete_import_and_conflicting_existing_asset_fail_before_writes(tmp_path):
    source,directory=package(tmp_path);target=tmp_path/'project'
    missing=directory/'floor-4.png';original=missing.read_bytes();missing.unlink()
    with pytest.raises(FileNotFoundError):import_package(source,target,'nightmare')
    assert not target.exists()
    missing.write_bytes(original);import_package(source,target,'nightmare')
    manifest=catalog_directory(target,'nightmare')/'templates.json';before=manifest.read_bytes()
    Image.new('RGB',(9,9),'red').save(missing)
    with pytest.raises(FileExistsError):import_package(source,target,'nightmare')
    assert manifest.read_bytes()==before


def test_native_batch_keeps_legacy_floors_and_survives_legacy_refresh(tmp_path):
    import shutil
    source,directory=package(tmp_path)
    target=tmp_path/'project'
    import_package(source,target,'difficulty',expected_count=2)
    native=tmp_path/'native'
    shutil.copytree(directory,native/'16/default')
    import_package(native,target,'difficulty',variant='default')
    import_package(source,target,'difficulty',expected_count=2)
    catalog=load_catalog(target,'difficulty',verify_hashes=True)
    assert catalog.map_ids==('01','16') and catalog.missing_map_ids==('02',)
    assert catalog.floor('01',-1).source_floor==4
    assert catalog.floor('16',-1).source_floor==1


def test_loader_rejects_inverted_manifest_and_summary_reports_error(tmp_path):
    source,directory=package(tmp_path);target=tmp_path/'project'
    import_package(source,target,'difficulty')
    path=catalog_directory(target,'difficulty')/'templates.json'
    data=json.loads(path.read_text(encoding='utf-8'));data['maps'][0]['floors'][0]['source_floor']=1
    path.write_text(json.dumps(data),encoding='utf-8')
    with pytest.raises(ValueError):load_catalog(target,'difficulty')
    summary=resource_summary(target)
    assert summary['difficulty']['status']=='invalid'
    assert summary['nightmare']['status']=='absent'


def test_imported_overviews_and_floor_pngs_match_recorded_hashes():
    for difficulty in ('difficulty','nightmare'):
        directory=catalog_directory(ROOT,difficulty)
        data=json.loads((directory/'templates.json').read_text(encoding='utf-8'))
        for layout in data['maps']:
            for record in layout['floors']+layout['overviews']:
                assert hashlib.sha256((directory/record['file']).read_bytes()).hexdigest()==record['sha256']
