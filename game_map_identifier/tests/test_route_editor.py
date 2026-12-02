import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src import custom_routes as library
from src.route_editor import (RouteEditor, load_document, load_draft, from_custom_route,
                              from_registered_image, from_builtin, screen_to_template)
from src.route_reconstruction import MODES, read_image, write_image
from test_custom_route_library import project


def test_text_chinese_multiline_edit_and_round_trip(project):
    root, _, _ = project
    e = RouteEditor(root, 'phosphorosis-nightmare', 9, '-2')
    clean = e.render()
    ident = e.add('text', [[80, 90]], text='先开机关\nExit A', font_size=28,
                  color='#00FF00', opacity=.5)
    original = e.render_layer()
    assert 0 < original[..., 3].max() <= 128
    assert np.count_nonzero(original[..., 3]) > 200
    assert e.hit_test((82, 92), tolerance=0) == ident
    assert np.array_equal(e.render()[:89], clean[:89])
    e.update(ident, text='再去出口', font_size=36, color='#FF0000', opacity=1)
    e.move(ident, 40, 30)
    assert e.hit_test((82, 92), tolerance=0) is None
    assert e.hit_test((121, 121), tolerance=0) == ident
    assert e.undo() and e.redo()
    expected = e.render()
    e.save_draft(root/'text-draft')
    restored = load_draft(root, root/'text-draft')
    assert restored.operations == e.operations
    assert np.array_equal(restored.render(), expected)
    bundle = restored.export(root/'text-export')
    saved = library.save_route(root, '中文文本', e.mode, 9, bundle['source'], [bundle['job']], {'-2'})
    reopened = from_custom_route(root, saved['id'], '-2')
    assert reopened.operations == e.operations
    assert np.array_equal(reopened.render(), expected)
    reopened.update(ident, text='新的文字')
    assert not np.array_equal(reopened.render(), expected)
    reopened.delete(ident)
    assert np.array_equal(reopened.render(), clean)
    reopened.undo()
    assert reopened.operations[0]['text'] == '新的文字'


def test_text_erase_targets_and_unicode_glyphs(project):
    root, _, _ = project
    e = RouteEditor(root, 'phosphorosis-nightmare', 9, '-2')
    ident = e.add('text', [[80, 90]], text='入口', font_size=32)
    first = e.render_layer()
    e.update(ident, text='出口')
    assert not np.array_equal(first, e.render_layer())
    current = e.render()
    e.add('erase', [[60, 110], [180, 110]], width=80, target='base')
    assert np.array_equal(current, e.render())
    e.add('erase', [[60, 110], [180, 110]], width=80, target='drawn')
    assert not np.any(e.render_layer()[..., 3])
    e.undo()
    assert np.array_equal(current, e.render())


@pytest.mark.parametrize('changes', [dict(text=''), dict(text=' \n '), dict(text='a'*201),
    dict(text='\n'.join(['a']*9)), dict(text='a\tb'), dict(font_size=0),
    dict(font_size=float('nan')), dict(points=[[519, 419]]), dict(points=[[10, 10], [20, 20]])])
def test_invalid_text_is_atomic(project, changes):
    root, _, _ = project
    e = RouteEditor(root, 'phosphorosis-nightmare', 9, '-2')
    ident = e.add('text', [[80, 90]], text='入口', font_size=32)
    before = e.operations
    with pytest.raises(ValueError):e.update(ident, **changes)
    assert e.operations == before
    assert e.undo() and not e.operations


@pytest.mark.parametrize('mode', list(MODES))
def test_clean_draw_erase_and_undo_preserve_native_geometry(project, mode):
    root, _, _ = project; floor = '1st' if mode.startswith('misfortune') else '-2'
    e = RouteEditor(root, mode, 9, floor); clean = e.render()
    ident = e.add('path', [[80, 100], [300, 100]], color='#FF0000', width=8)
    assert e.render()[100, 150].tolist() == [0, 0, 255]
    assert e.hit_test((150, 100)) == ident
    assert np.array_equal(e.render()[:80], clean[:80])
    e.add('erase', [[150, 90], [150, 110]], width=20, target='all')
    assert np.array_equal(e.render()[100, 150], clean[100, 150])
    assert e.render()[100, 200].tolist() == [0, 0, 255]
    assert e.undo() and e.render()[100, 150].tolist() == [0, 0, 255]
    assert e.redo() and np.array_equal(e.render()[100, 150], clean[100, 150])
    e.undo(); e.update(ident, color='#00FF00', points=[[80, 120], [300, 120]], width=6)
    assert not e.can_redo
    assert e.render()[120, 150].tolist() == [0, 255, 0]
    assert np.array_equal(e.render()[100, 150], clean[100, 150])
    e.move(ident, 0, 10); assert e.render()[130, 150].tolist() == [0, 255, 0]
    e.delete(ident); assert np.array_equal(e.render(), clean)


def test_registered_raster_and_eraser_scope(project):
    root, _, _ = project; mode = 'phosphorosis-nightmare'
    clean = RouteEditor(root, mode, 9, '-2').render(); route = clean.copy()
    cv2.line(route, (80, 100), (300, 100), (220, 50, 30), 7)
    combined = np.zeros((500, 620, 3), np.uint8); combined[25:445, 17:537] = route
    path = root/'registered.png'; write_image(path, combined)
    e = from_registered_image(root, mode, 9, '-2', path, [[1, 0, 17], [0, 1, 25]])
    assert np.array_equal(e.render(), route)
    e.add('path', [[80, 120], [300, 120]], color='#FF0000', width=6)
    e.add('erase', [[150, 80], [150, 140]], width=20, target='base')
    assert np.array_equal(e.render()[100, 150], clean[100, 150])
    assert e.render()[120, 150].tolist() == [0, 0, 255]
    e.undo(); e.add('erase', [[150, 80], [150, 140]], width=20, target='drawn')
    assert e.render()[100, 150].tolist() == [220, 50, 30]
    assert np.array_equal(e.render()[120, 150], clean[120, 150])
    assert np.array_equal(read_image(path), combined)
    assert np.array_equal(e.render(show_base=False, show_drawn=False), clean)


def test_arrows_markers_opacity_and_view_coordinates(project):
    root, _, _ = project; e = RouteEditor(root, 'phosphorosis-nightmare', 9, '-2')
    clean = e.render()
    e.add('arrow', [[50, 100], [250, 100]], color='#FFFFFF', opacity=.5, width=4)
    assert np.allclose(e.render()[100, 100], clean[100, 100]*.498+255*.502, atol=1)
    assert np.count_nonzero(e.render_layer()[90:110, 230:255, 3]) > 60
    label = e.add('marker', [[350, 200]], label=12, width=15)
    assert e.hit_test((350, 200)) == label
    assert screen_to_template((450, 320), zoom=2, pan=(10, 20), origin=(40, 100)) == (200., 100.)
    with pytest.raises(ValueError):screen_to_template((1, 2), zoom=0)


def test_draft_restart_preserves_vectors_undo_and_original_source(project):
    root, _, build = project; source = root/'input.png'; jobs = build()
    record = library.save_route(root, '原路线', 'phosphorosis-nightmare', 9, source, jobs, {'-2'})
    e = from_custom_route(root, record['id'], '-2'); initial = e.render()
    stroke = e.add('arrow', [[70, 70], [300, 70]], width=4)
    e.add('marker', [[200, 200]], label=3); e.undo()
    folder = root/'draft'; e.save_draft(folder); loaded = load_draft(root, folder)
    assert loaded.operations == e.operations and loaded.can_redo
    assert np.array_equal(loaded.render(), e.render())
    assert loaded.redo() and len(loaded.operations) == 2
    loaded.undo(); loaded.undo(); assert np.array_equal(loaded.render(), initial)
    loaded.redo(); loaded.move(stroke, 0, 20)
    loaded.save_draft(folder); again = load_draft(root, folder)
    assert np.array_equal(again.render(), loaded.render())
    assert again.origin['route_id'] == record['id']


def test_save_and_reopen_vectors_then_merge_only_selected_floor(project):
    root, _, _ = project; mode = 'phosphorosis-nightmare'
    e = RouteEditor(root, mode, 9, '-2'); ident = e.add('path', [[80, 100], [350, 100]])
    bundle = e.export(root/'first')
    record = library.save_route(root, '手绘路线', mode, 9, bundle['source'], [bundle['job']], {'-2'}, overlay=False)
    reopened = from_custom_route(root, record['id'], '-2')
    assert reopened.operations == e.operations
    reopened.update(ident, color='#00FFFF')
    bundle2 = reopened.export(root/'edited')
    plan = library.plan_route_merge(root, record['id'], mode, 9, ['-2'])
    updated = library.merge_route_floors(root, record['id'], mode, 9, bundle2['source'], [bundle2['job']], {'-2'},
        expected_revision=plan['revision'], decisions={'-2':'replace'})
    assert updated['id'] == record['id']
    assert library.library(root)['active'][mode]['09'] == {'sheet':record['id']}
    assert np.array_equal(from_custom_route(root, record['id'], '-2').render(), reopened.render())
    found = library.resolve(root, mode, 9, '-2', 'sheet')
    assert found['matrix'] == library.IDENTITY and np.array_equal(read_image(found['path']), reopened.render())
    assert library.resolve(root, mode, 9, '-3', 'sheet') is None


@pytest.mark.parametrize('bad', [dict(points=[[float('nan'), 20]]), dict(points=[[-1, 20]]),
    dict(points=[[9999, 20]]), dict(width=0), dict(width=float('inf')), dict(color='#xyzxyz'), dict(opacity=2)])
def test_invalid_edit_does_not_change_history(project, bad):
    root, _, _ = project; e = RouteEditor(root, 'phosphorosis-nightmare', 9, '-2')
    ident = e.add('path', [[80, 100], [300, 100]]); before = e.operations
    with pytest.raises((ValueError, TypeError)):e.update(ident, **bad)
    assert e.operations == before


def test_wrong_floor_geometry_source_and_tampered_editor_rejected(project):
    root, _, _ = project; e = RouteEditor(root, 'phosphorosis-nightmare', 9, '-2')
    with pytest.raises(ValueError):RouteEditor(root, 'phosphorosis-nightmare', 9, '1st')
    p = root/'small.png'; write_image(p, np.zeros((10, 10, 3), np.uint8))
    with pytest.raises(ValueError, match='覆盖'):from_registered_image(root, e.mode, 9, '-2', p, library.IDENTITY)
    with pytest.raises(ValueError, match='仿射'):from_registered_image(root, e.mode, 9, '-2', p, [[0, 0, 0], [0, 0, 0]])
    e.add('path', [[80, 100], [300, 100]]); bundle = e.export(root/'export')
    path = root/'export/editor_document.json'; data = json.loads(path.read_text(encoding='utf-8'))
    data['floor'] = '-3'; path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError, match='已变化'):
        library.save_route(root, '错误', e.mode, 9, bundle['source'], [bundle['job']], {'-2'})
    assert not library.library(root)['routes']
    assert not list(library.directory(root).glob('.staging_*'))


def test_template_update_and_failed_draft_write_keep_prior_snapshot(project, monkeypatch):
    from src import route_editor
    root, _, _ = project; e = RouteEditor(root, 'phosphorosis-nightmare', 9, '-2')
    folder = root/'draft'; e.save_draft(folder); before = (folder/'current.json').read_bytes()
    e.add('path', [[80, 100], [300, 100]])
    def fail(*args):raise OSError('disk full')
    monkeypatch.setattr(route_editor.os, 'replace', fail)
    with pytest.raises(OSError):e.save_draft(folder)
    assert (folder/'current.json').read_bytes() == before and len(list(folder.glob('snapshot_*'))) == 1
    assert not load_draft(root, folder).operations
    write_image(e.template_path, np.zeros((420, 520, 3), np.uint8))
    with pytest.raises(ValueError, match='底图'):e.export(root/'changed')
    with pytest.raises(ValueError, match='底图'):load_draft(root, folder)
