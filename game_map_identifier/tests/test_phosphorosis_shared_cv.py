"""Compare against the untouched misfortune entry saved before integration."""
import json
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
import pytest

from src.phosphorosis_joint import JointMatcher
from src.phosphorosis_floor import read_floor_tabs
from src.utils import imread_unicode, imwrite_unicode

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/'reports/phosphorosis_shared_cv_20261106'
NAMES = ('nightmare12_b1','nightmare12_b2','wide_entry_b1')


@pytest.fixture(scope='module')
def baseline():
    target = REPORT/'baseline'
    target.mkdir(parents=True,exist_ok=True)
    for name in NAMES:
        image = imread_unicode(ROOT/f'tests/fixtures/phosphorosis_observations/{name}.png')
        x,y,w,h = read_floor_tabs(image).excluded_rect
        image[y:y+h,x:x+w] = 0
        imwrite_unicode(target/(name+'_input.png'),image)
    subprocess.run([sys.executable,str(ROOT/'tools/verify_shared_cv_baseline.py')],
                   cwd=ROOT,check=True,capture_output=True,text=True,timeout=90)
    return target


@pytest.mark.parametrize('name,floor', [(NAMES[0],-1),(NAMES[1],-2),(NAMES[2],-1)])
def test_masks_edges_crop_pose_and_scores_equal_untouched_old_entry(baseline,name,floor):
    matcher = JointMatcher(ROOT,'nightmare')
    image = imread_unicode(baseline/(name+'_input.png'))
    result = matcher.match(image,locked_map='12',floor_hint=floor,game_view=True)
    old = json.loads((baseline/name/'result.json').read_text(encoding='utf-8'))
    current = json.loads(json.dumps(matcher.last_details['selected_localization']))
    assert current['observation_bbox'] == old['observation_bbox']
    assert current['best_position'] == old['best_position']
    assert current['best_scale'] == old['best_scale']
    assert current['confidence'] == pytest.approx(old['confidence'],abs=1e-7)
    assert current['top_k_candidates'] == old['top_k_candidates']
    dest=REPORT/'shared'/name
    dest.mkdir(parents=True,exist_ok=True)
    for field,channel in [('room','room_mask'),('corridor','corridor_mask'),('edges','edge_mask')]:
        expected=cv2.imdecode(np.fromfile(baseline/name/(channel+'.png'),np.uint8),0)
        actual=getattr(matcher.last_preprocess,field)
        assert np.array_equal(actual,expected), channel
        imwrite_unicode(dest/(channel+'.png'),actual)
    x,y,w,h=matcher.last_preprocess.bounds
    imwrite_unicode(dest/'cropped_roi.png',image[y:y+h,x:x+w])
    (dest/'parity.json').write_text(json.dumps(dict(
        case=name, masks_pixel_exact=True, crop_exact=True, pose_exact=True,
        candidates_and_scores_exact=True, reason=result.reason,
        old_bounds=old['observation_bbox'],old_position=old['best_position'],
        shared_elapsed_ms=result.elapsed_ms),ensure_ascii=False,indent=2),encoding='utf-8')


@pytest.mark.parametrize('difficulty',['difficulty','nightmare'])
def test_templates_use_clean_reference_config_and_physical_floor_mapping(difficulty,tmp_path):
    matcher=JointMatcher(ROOT,difficulty)
    floor=matcher.catalog.floor('12',-1)
    in_memory=matcher.shared.template(floor)
    on_disk=matcher.shared.templates.preprocess_template(floor.path,matcher.shared.template_config,tmp_path)
    assert floor.source_floor == 4
    assert in_memory.crop_offset == on_disk.crop_offset
    for name in ('image','room_mask','corridor_mask','edge_mask','distance_transform'):
        assert np.array_equal(getattr(in_memory,name),getattr(on_disk,name))


def test_namespaced_localizer_does_not_replace_application_src():
    import src
    before=src
    matcher=JointMatcher(ROOT,'difficulty')
    import src as after
    assert before is after and Path(after.__file__).parent == ROOT/'src'
    assert matcher.shared.localizer.__name__.startswith('_shared_game_cv_')


def test_clean_hall_survives_without_changing_roi_config_or_reusing_old_cache():
    import copy
    from src.phosphorosis_joint import _render_foreground
    from src.phosphorosis_template_cache import template_cache_key
    matcher = JointMatcher(ROOT, 'difficulty')
    engine = matcher.shared
    floor = matcher.catalog.floor('02', -1)
    # The only intentional difference is the clean-template fog suppression.
    expected = copy.deepcopy(engine.config)
    expected['preprocess']['suppress_fog_like_corridor_enabled'] = False
    for profile in expected['template_edge_profiles'].values():
        profile['preprocess']['suppress_fog_like_corridor_enabled'] = False
    assert engine.template_config == expected
    assert engine.config['preprocess']['suppress_fog_like_corridor_enabled'] is True
    assert template_cache_key(floor, engine.template_config, engine.template_implementation) != \
        template_cache_key(floor, engine.config, engine.template_implementation)
    prepared = engine.template(floor)
    old = engine.templates.preprocess_template(floor.path, engine.config, None)
    source = imread_unicode(floor.path)
    # Real regression: four interior samples of the broad entrance hall were
    # entirely transparent although their HSV passed the corridor color gate.
    visible = _render_foreground(source, prepared)
    previous = _render_foreground(source, old)
    for x, y in ((758, 966), (758, 1026), (658, 1026), (838, 1006)):
        assert not previous[y, x].any()
        assert np.array_equal(visible[y, x], source[y, x])


def test_reopening_engine_keeps_template_identity_and_never_aliases_other_maps():
    first=JointMatcher(ROOT,'nightmare')
    reference=first.shared.template(first.catalog.floor('12',-1))
    reopened=JointMatcher(ROOT,'nightmare')
    assert reopened.shared.template(reopened.catalog.floor('12',-1)) is reference
    other=reopened.shared.template(reopened.catalog.floor('15',-1))
    assert other is not reference
    assert not np.array_equal(other.image,reference.image)
