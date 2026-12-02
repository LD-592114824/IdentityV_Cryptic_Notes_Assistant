from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.sheet_floor_navigation import (ACTION, FLOORS, SheetContext, SheetFloorNavigator,
    suggested_binding, single_sheet_enabled, load_other_floor)
from src.gui import HOTKEY_DEFAULTS, hotkey_binding_identity
from src.phosphorosis_runtime import HOTKEY_DEFAULTS as JOINT_DEFAULTS
from src.utils import imwrite_unicode


@pytest.mark.parametrize('mode,difficulty', list(FLOORS))
def test_cycle_only_sheet_wraps_and_preserves_player_markers(mode, difficulty):
    floors = FLOORS[(mode, difficulty)]; calls = []
    c = SheetContext(mode, difficulty, '09', floors[0], 'round1', 'result1')
    actual = np.full((12, 14, 3), 19, np.uint8); actual[5, 5] = (0, 255, 255)
    def load(floor):
        calls.append(floor)
        return np.full((10, 14, 3), 40+floors.index(floor), np.uint8)
    n = SheetFloorNavigator(); n.sync(c, actual, load)
    for floor in floors[1:]:
        old = n.view(); assert n.next(expected_revision=old.revision)
        assert n.view().floor == floor and n.view().actual_floor == floors[0]
        assert not np.any(n.view().image[..., 1] == 255)
        assert '当前定位' in n.view().status
    assert n.next() and n.view().floor == floors[0]
    assert np.array_equal(n.view().image, actual)
    assert n.context == c
    for _ in floors:n.next()
    assert calls == list(floors[1:])  # cache; never reload or match the current floor
    assert not n.view().image.flags.writeable


def test_reset_after_result_round_mode_or_route_change():
    c = SheetContext('phosphorosis', 'nightmare', '09', '-1', 1, 1)
    img = np.zeros((10, 10, 3), np.uint8); n = SheetFloorNavigator()
    n.sync(c, img, lambda _:img); n.next(); old = n.view().revision
    # Same-result refresh keeps browsing, and preserves newly detected players.
    marked = img.copy(); marked[3,3] = 255
    n.sync(c, marked, lambda _:img); assert n.view().floor == '-2'
    assert not n.next(expected_revision=old)
    for _ in range(3):n.next()
    assert np.array_equal(n.view().image, marked)
    for changed in (replace(c,result_token=2), replace(c,round_token=2),
                    replace(c,map_id='10'), replace(c,difficulty='difficulty'),
                    replace(c,route_revision='new-author'), replace(c,actual_floor='-3')):
        n.sync(c, img, lambda _:img); n.next()
        n.sync(changed, img, lambda _:img)
        assert n.view().floor == changed.actual_floor
    n.clear(); assert not n.view().visible and not n.next()


def test_multi_image_and_busy_states_do_not_switch():
    n = SheetFloorNavigator(); img=np.zeros((10,10,3),np.uint8)
    c=SheetContext('misfortune','difficulty','map_01','1st',1,1,single=False)
    n.sync(c,img,lambda _:pytest.fail('must not load'))
    assert not n.view().visible and not n.next()
    n.sync(replace(c,single=True,busy=True),img,lambda _:pytest.fail('must not load'))
    assert n.view().visible and not n.view().enabled and not n.next()


def test_failed_read_keeps_current_view_and_retry():
    n=SheetFloorNavigator(); img=np.zeros((10,10,3),np.uint8)
    c=SheetContext('misfortune','difficulty','map_01','1st',1,1)
    n.sync(c,img,lambda _:None); old=n.view()
    with pytest.raises(ValueError):n.next()
    assert n.view().revision == old.revision and n.view().floor == '1st'
    n.sync(c,img,lambda _:img); assert n.next() and n.view().floor == '2nd'


@pytest.mark.parametrize('defaults',[HOTKEY_DEFAULTS,JOINT_DEFAULTS])
def test_shortcut_default_conflicts_and_live_label(defaults):
    assert suggested_binding(defaults) == 'F6'
    values={**defaults,'existing':'F6'}
    key=suggested_binding(values)
    assert hotkey_binding_identity(key) not in {hotkey_binding_identity(v) for v in values.values()}
    assert suggested_binding({**defaults,ACTION:'key:76:L'}) == 'key:76:L'
    assert suggested_binding(defaults,'key:117:F6') != 'F6'
    n=SheetFloorNavigator()
    assert n.view('F6').caption.endswith('F6')
    assert n.view('key:76:L').caption.endswith('L')
    assert n.view('mouse:x1').caption.endswith('鼠标侧键1')
    # Approved integration: both modes expose the configurable default.
    assert HOTKEY_DEFAULTS[ACTION] == JOINT_DEFAULTS[ACTION] == 'F6'


def test_single_mode_follows_existing_author_policy():
    assert single_sheet_enabled({},'misfortune','difficulty')
    assert not single_sheet_enabled({'lianghapi_cheatsheet_mode':'dual'},'misfortune','difficulty')
    assert not single_sheet_enabled({'route_map_version':'zhanshi'},'misfortune','difficulty')
    assert single_sheet_enabled({},'misfortune','nightmare')
    assert not single_sheet_enabled({'nightmare_cheatsheet_mode':'triple'},'misfortune','nightmare')
    assert single_sheet_enabled({'nightmare_route_map_version':'lianghapi',
        'nightmare_lianghapi_cheatsheet_mode':'single'},'misfortune','nightmare')
    assert not single_sheet_enabled({'nightmare_route_map_version':'zhanshi'},'misfortune','nightmare')
    for difficulty in ('difficulty','nightmare'):
        assert single_sheet_enabled({},'phosphorosis',difficulty)
        for source, layout in [('clean_template','four'),('lianghapi','four'),('zhanshi','single')]:
            app={'phosphorosis_routes':{difficulty:dict(source=source,layout=layout)}}
            assert not single_sheet_enabled(app,'phosphorosis',difficulty)


def test_other_floor_loader_keeps_runtime_state(tmp_path):
    image=np.full((12,15,3),41,np.uint8); path=tmp_path/'floor.png';imwrite_unicode(path,image)
    b=SimpleNamespace(project_config=SimpleNamespace(root_dir=tmp_path,app={}),
        _active_floor_suffix='1st', _floor_map_id=lambda mid,f:mid+'_'+f,
        _resolve_route_template_path=lambda _:path)
    result=load_other_floor(b,'misfortune','difficulty','map_01','2nd')
    assert np.array_equal(result,image) and b._active_floor_suffix=='1st'
    assert b.project_config.app == {}
