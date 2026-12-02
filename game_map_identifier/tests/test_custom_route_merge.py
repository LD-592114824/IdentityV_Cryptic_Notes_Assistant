"""Incremental floor imports keep one route identity and atomic publication."""
import json
from copy import deepcopy

import numpy as np
import pytest

from src import custom_routes as routes
from src.route_reconstruction import MODES, write_image
from test_custom_route_library import project


@pytest.mark.parametrize('mode', list(MODES))
def test_sequential_floors_survive_reload_and_preserve_channel_selection(project, mode):
    root, source, build = project
    floors = ['2nd', '1st', 'b1'] if mode.startswith('misfortune') else ['-1', '-2', '-3', '-4']
    record = routes.save_route(root, '我的路线', mode, '09', source, build(mode, floors[0]),
                               {floors[0]}, sheet=True, overlay=False)
    original = deepcopy(record['floors'][floors[0]])
    for floor in floors[1:]:
        plan = routes.plan_route_merge(root, record['id'], mode, 9, [floor])
        assert plan['added'] == [floor] and not plan['conflicts']
        record = routes.merge_route_floors(root, record['id'], mode, '09', source,
            build(mode, floor), {floor}, expected_revision=plan['revision'])
    data = routes.library(root)
    assert len(data['routes']) == 1
    assert list(data['routes'][0]['floors']) == floors
    assert record['floors'][floors[0]] == original
    assert data['active'][mode]['09'] == {'sheet': record['id']}
    for floor in floors:
        found = routes.resolve(root, mode, '09', floor, 'sheet')
        assert found and found['matrix'] == routes.IDENTITY
        assert routes.asset(root, record['floors'][floor]['original']).is_file()
        assert routes.resolve(root, mode, '09', floor, 'overlay') is None


def test_conflicts_are_explicit_and_replacement_does_not_touch_other_floors(project):
    root, source, build = project; mode = 'phosphorosis-nightmare'
    original_jobs = build()
    first = routes.save_route(root, '路线', mode, 9, source, original_jobs+build(mode, '-1'), {'-1', '-2'})
    old_floor = deepcopy(first['floors']['-2']); old_path = routes.asset(root, old_floor['image'])
    jobs = original_jobs+build(mode, '-3')
    plan = routes.plan_route_merge(root, first['id'], mode, 9, ['-2', '-3'])
    assert plan['conflicts'] == ['-2'] and plan['added'] == ['-3'] and plan['preserved'] == ['-1']
    with pytest.raises(ValueError, match='逐层'):
        routes.merge_route_floors(root, first['id'], mode, 9, source, jobs, {'-2', '-3'}, expected_revision=plan['revision'])
    merged = routes.merge_route_floors(root, first['id'], mode, 9, source, jobs, {'-2', '-3'},
        expected_revision=plan['revision'], decisions={'-2': 'keep'})
    assert merged['floors']['-2'] == old_floor
    retained = deepcopy(merged['floors']['-3'])
    plan = routes.plan_route_merge(root, first['id'], mode, 9, ['-2'])
    replaced = routes.merge_route_floors(root, first['id'], mode, 9, source, original_jobs, {'-2'},
        expected_revision=plan['revision'], decisions={'-2': 'replace'})
    assert replaced['id'] == first['id'] and replaced['name'] == first['name']
    assert replaced['floors']['-2']['image'] != old_floor['image'] and old_path.is_file()
    assert replaced['floors']['-1'] == first['floors']['-1']
    assert replaced['floors']['-3'] == retained


def test_legacy_record_and_inactive_route_preserved(project):
    root, source, build = project; mode = 'phosphorosis-nightmare'
    original_jobs = build()
    first = routes.save_route(root, '旧记录', mode, 9, source, original_jobs, {'-2'})
    other = routes.save_route(root, '另一版本', mode, 9, source, original_jobs, {'-2'})
    data = routes.library(root)
    del data['routes'][0]['floors']['-2']['original']
    routes.atomic_json(routes.directory(root)/'library.json', data)
    plan = routes.plan_route_merge(root, first['id'], mode, 9, ['-3'])
    added = routes.merge_route_floors(root, first['id'], mode, 9, source, build(mode, '-3'), {'-3'}, expected_revision=plan['revision'])
    assert added['floors']['-2']['original'] == first['original']
    assert routes.library(root)['active'][mode]['09'] == {'sheet': other['id'], 'overlay': other['id']}
    assert routes.resolve(root, mode, 9, '-3', 'sheet') is None
    routes.manage(root, first['id'], 'apply', sheet=True, overlay=True)
    assert routes.resolve(root, mode, 9, '-2', 'sheet') and routes.resolve(root, mode, 9, '-3', 'overlay')


def test_mismatched_maps_duplicate_jobs_and_stale_plans_rejected(project):
    root, source, build = project; mode = 'phosphorosis-nightmare'
    first = routes.save_route(root, '路线', mode, 9, source, build(), {'-2'})
    for other_mode, number in [('phosphorosis-difficulty', 9), (mode, 10)]:
        with pytest.raises(ValueError, match='相同模式'):
            routes.plan_route_merge(root, first['id'], other_mode, number, ['-3'])
    plan = routes.plan_route_merge(root, first['id'], mode, 9, ['-3']); jobs = build(mode, '-3')
    with pytest.raises(ValueError, match='重复'):
        routes.merge_route_floors(root, first['id'], mode, 9, source, jobs+jobs, {'-3'}, expected_revision=plan['revision'])
    routes.manage(root, first['id'], 'rename', name='已改名')
    with pytest.raises(ValueError, match='发生变化'):
        routes.merge_route_floors(root, first['id'], mode, 9, source, jobs, {'-3'}, expected_revision=plan['revision'])
    routes.manage(root, first['id'], 'delete')
    with pytest.raises(ValueError, match='已不存在'):
        routes.merge_route_floors(root, first['id'], mode, 9, source, jobs, {'-3'}, expected_revision=plan['revision'])


@pytest.mark.parametrize('fault', ['commit', 'manifest', 'source', 'matrix', 'size'])
def test_failed_merge_leaves_existing_library_and_assets_untouched(project, monkeypatch, fault):
    root, source, build = project; mode = 'phosphorosis-nightmare'
    first = routes.save_route(root, '路线', mode, 9, source, build(), {'-2'})
    jobs = build(mode, '-3'); folder = routes.Path(jobs[0]['output'])
    plan = routes.plan_route_merge(root, first['id'], mode, 9, ['-3'])
    base = routes.directory(root); before = {str(p.relative_to(base)): p.read_bytes() for p in base.rglob('*') if p.is_file()}
    if fault == 'commit':
        def fail(*args):raise OSError('disk full')
        monkeypatch.setattr(routes, 'atomic_json', fail)
    elif fault == 'source':
        write_image(source, np.zeros((420, 520, 3), np.uint8))
    else:
        manifest = json.loads((folder/'manifest.json').read_text())
        if fault == 'manifest':manifest['map_id'] = '10'
        elif fault == 'matrix':manifest['template_to_rebuilt'][0][2] = 4
        else:manifest['template_size'] = [3, 3]
        (folder/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises((OSError, ValueError)):
        routes.merge_route_floors(root, first['id'], mode, 9, source, jobs, {'-3'}, expected_revision=plan['revision'])
    after = {str(p.relative_to(base)): p.read_bytes() for p in base.rglob('*') if p.is_file()}
    assert before == after
    assert not list(base.glob('.staging_*'))


def test_failed_or_unreviewed_floor_and_keep_only_are_safe(project):
    root, source, build = project; mode = 'phosphorosis-nightmare'
    original_jobs = build()
    first = routes.save_route(root, '路线', mode, 9, source, original_jobs, {'-2'})
    plan = routes.plan_route_merge(root, first['id'], mode, 9, ['-3'])
    jobs = build(mode, '-3')
    with pytest.raises(ValueError, match='核对'):
        routes.merge_route_floors(root, first['id'], mode, 9, source, jobs, set(), expected_revision=plan['revision'])
    with pytest.raises(ValueError, match='跳过'):
        routes.merge_route_floors(root, first['id'], mode, 9, source, jobs+[{'floor':'-4','status':'failed'}], {'-3'}, expected_revision=plan['revision'])
    plan = routes.plan_route_merge(root, first['id'], mode, 9, ['-2'])
    before = (routes.directory(root)/'library.json').read_bytes()
    assert routes.merge_route_floors(root, first['id'], mode, 9, source, original_jobs, {'-2'}, expected_revision=plan['revision'], decisions={'-2':'keep'}) == first
    assert (routes.directory(root)/'library.json').read_bytes() == before


def test_added_floor_uses_its_own_source_and_preserves_player_transform(project):
    from types import SimpleNamespace
    from src.route_reconstruction import reconstruct, export_result, read_image
    from test_user_route_reconstruction import identity_points
    import cv2

    root, source, build = project; mode = 'phosphorosis-nightmare'
    first = routes.save_route(root, '路线', mode, 9, source, build(), {'-2'})
    clean_path = root/'templates'/mode/'-3.png'; clean = read_image(clean_path)
    imported = clean.copy(); cv2.line(imported, (110, 110), (110, 300), (220, 110, 40), 4)
    second_source = root/'second-source.png'; write_image(second_source, imported)
    output = root/'second-rebuilt'
    result = reconstruct(clean, imported, point_pairs=identity_points())
    export_result(result, clean, clean_path, second_source, output, dict(mode=mode, map_id='09', floor='-3'))
    plan = routes.plan_route_merge(root, first['id'], mode, 9, ['-3'])
    merged = routes.merge_route_floors(root, first['id'], mode, 9, second_source,
        [dict(floor='-3', status='needs_visual_review', output=str(output))], {'-3'}, expected_revision=plan['revision'])
    for floor, original in [('-2', source), ('-3', second_source)]:
        assert routes.asset(root, merged['floors'][floor]['original']).read_bytes() == original.read_bytes()
    image = read_image(routes.asset(root, merged['floors']['-3']['image']))
    matrix = np.array([[1., 0., 17.], [0., 1., 25.]])
    candidate = SimpleNamespace(template=SimpleNamespace(map_id='09', game_floor=-3), matrix=matrix)
    sheet, ghost, paths, used = routes.apply_phosphorosis(root, SimpleNamespace(difficulty='nightmare'),
        candidate, np.zeros_like(image), np.zeros((600, 700, 3), np.uint8), {-2: source, -3: source})
    assert used and np.array_equal(sheet, image)
    assert np.array_equal(ghost, cv2.warpAffine(image, matrix, (700, 600)))
    assert paths[-2] == routes.asset(root, first['floors']['-2']['image'])
    assert paths[-3] == routes.asset(root, merged['floors']['-3']['image'])
