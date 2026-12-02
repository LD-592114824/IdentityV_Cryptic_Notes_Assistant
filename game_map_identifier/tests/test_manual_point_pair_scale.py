import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.point_pair_scale import fit_uniform_scale_translation
from src.scale_store import scale_profile_app_config
from src.gui import semantic_cv_scale_manager_record_for_map
from tools.evaluate_roi_to_template_alignment import save_point_pair_scale_to_program


def test_uniform_fit_recovers_one_scalar_and_not_rotation_or_shear():
    source=np.array([[0,0],[10,0],[0,20],[30,40]],dtype=float)
    target=source*2.6+[123,-345]
    matrix=fit_uniform_scale_translation(source,target)
    np.testing.assert_allclose(matrix,[[2.6,0,123],[0,2.6,-345]],atol=1e-10)


def test_anisotropic_marks_are_fit_as_one_scalar():
    source=np.array([[0,0],[10,0],[0,20]],dtype=float)
    target=source*[2,3]+[1,2]
    matrix=fit_uniform_scale_translation(source,target)
    assert matrix[0,0]==matrix[1,1]
    assert matrix[0,1]==matrix[1,0]==0
    scale=matrix[0,0]
    def error(value):
        delta=target.mean(0)-value*source.mean(0)
        return np.sum((value*source+delta-target)**2)
    assert error(scale)<error(scale-.01)
    assert error(scale)<error(scale+.01)


@pytest.mark.parametrize('source,target',[
    ([[1,1],[1,1]],[[2,2],[3,3]]),
    ([[0,0],[1,1]],[[0,0],[float('nan'),2]]),
    ([[0,0]],[[2,2]]),
])
def test_degenerate_or_invalid_pairs_are_rejected(source,target):
    with pytest.raises(ValueError):fit_uniform_scale_translation(source,target)


@pytest.mark.parametrize('roi_size',[(1474,1332),(1106,999)])
def test_save_scalar_is_the_value_selected_by_runtime_not_an_affine(tmp_path,roi_size):
    app={'alignment_map_roi':[0,0,1474,1332],'alignment_reference_capture_size':[2560,1440]}
    project=SimpleNamespace(root_dir=tmp_path,app=app)
    config=tmp_path/'config';config.mkdir()
    base=config/'nightmare_per_layout_semantic_cv_scales.json'
    base.write_text(json.dumps({'version':1,'layouts':{'nightmare_22_b1':{'scale':.67}}}))
    affine=config/'roi_to_template_transform.json'
    affine.write_text('{"sentinel":"keep existing unrelated affine data"}')
    before=affine.read_bytes()
    points={'unknown_points':[[0,0],[10,0],[0,20]],'template_points':[[30,40],[56,40],[30,92]],
            'matrix':[[3,.1,100],[.2,4,200]]}
    result=save_point_pair_scale_to_program(project,'nightmare_22_b1',roi_size,points)
    assert result['scale']==pytest.approx(2.6)
    assert not result['affine_saved_to_runtime'] and not result['translation_saved_to_runtime']
    assert affine.read_bytes()==before
    profile_app=scale_profile_app_config(app,'nightmare')
    record=semantic_cv_scale_manager_record_for_map(tmp_path,profile_app,'nightmare_22_b1',roi_size,
                                                  (2560,1440) if roi_size==(1474,1332) else (1920,1080))
    assert record is not None and record.scale==pytest.approx(2.6)
    stored=json.loads(base.read_text())['layouts']['nightmare_22_b1']['scale']
    assert stored==pytest.approx(2.6 if roi_size==(1474,1332) else .67)
    persisted=(config/'nightmare_confirmed_semantic_cv_scales.json').read_text()
    assert 'matrix' not in persisted and 'unknown_points' not in persisted
