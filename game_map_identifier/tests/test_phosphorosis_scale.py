import json
from pathlib import Path

import numpy as np
import pytest

from src.phosphorosis_joint import JointMatcher, Candidate
from src.phosphorosis_scale import load_scale_policy, rendering_scale
from src.phosphorosis_templates import load_catalog

ROOT=Path(__file__).resolve().parents[1]


def test_all_floor_resources_use_their_batch_scale_and_only_measured_two_claim_validation():
    policy=load_scale_policy(ROOT)
    assert policy['scale_roi_to_template']==1.49
    assert policy['scope']['map_ids']=='all_current_and_future'
    assert policy['scope']['difficulties']==['difficulty','nightmare']
    count=0
    for difficulty in policy['scope']['difficulties']:
        catalog=load_catalog(ROOT,difficulty)
        for floor in catalog.floors:
            assert floor.game_floor in policy['scope']['game_floors']
            assert rendering_scale(policy,floor=floor)==1/(1.2665 if int(floor.map_id)>=16 else 1.49)
            count+=1
        if difficulty=='difficulty':assert '06' not in catalog.map_ids
    assert count==176
    confirmed=policy['confirmed_measurements']
    assert {(c['difficulty'],c['map_id'],c['game_floor']) for c in confirmed}=={('nightmare','12',-1),('nightmare','12',-2)}
    assert all(c['scale_roi_to_template']==1.49 for c in confirmed)


@pytest.mark.parametrize('difficulty', ['difficulty','nightmare'])
@pytest.mark.parametrize('canvas_scale', [1.,.75])
def test_every_search_stage_keeps_fixed_scale_for_every_floor(monkeypatch,difficulty,canvas_scale):
    # Inspect the configuration reaching the actual shared localization entry.
    from types import SimpleNamespace
    engine=JointMatcher(ROOT,difficulty)
    calls=[]
    monkeypatch.setattr(engine.shared,'template',lambda floor:SimpleNamespace(crop_offset=(0,0)))
    def localize(config_path,image_path,map_id,**kwargs):
        cfg=kwargs['config_data'];calls.append((map_id,cfg['fixed_scale']))
        mask=np.full((40,50),255,np.uint8)
        kwargs['observation_callback'](SimpleNamespace(room_mask=mask,corridor_mask=mask,
            map_mask=mask,edge_mask=mask),(10,20,50,40))
        return dict(best_position=[20,30],best_scale=cfg['fixed_scale'],confidence=.9,
            top_k_candidates=[dict(score=.95)],observation_bbox=[10,20,50,40])
    monkeypatch.setattr(engine.shared.localizer,'localize_image',localize)
    roi=np.zeros((300,400,3),np.uint8);roi[80:200,90:230]=(75,85,100)
    result=engine.match(roi,canvas_scale=canvas_scale)
    assert len(result.candidates)==len(engine.catalog.map_ids)
    assert set(key for key,_ in calls)==set(t.key for t in engine.catalog.floors)
    assert all(value==(1.2665 if int(key.split("/")[2])>=16 else 1.49) for key,value in calls)
    for c in result.candidates:
        assert c.matrix[0,0]==pytest.approx(canvas_scale/(1.2665 if int(c.template.map_id)>=16 else 1.49))
        assert c.matrix[1,1]==pytest.approx(canvas_scale/(1.2665 if int(c.template.map_id)>=16 else 1.49))


def test_missing_or_invalid_policy_does_not_silently_restore_scale_search(tmp_path):
    with pytest.raises(FileNotFoundError):load_scale_policy(tmp_path)
    path=tmp_path/'assets/modes/phosphorosis/scale_policy.json';path.parent.mkdir(parents=True)
    policy=load_scale_policy(ROOT)
    for value in [0,-1,True,float('nan')]:
        path.write_text(json.dumps({**policy,'scale_roi_to_template':value}),encoding='utf-8')
        with pytest.raises(ValueError):load_scale_policy(tmp_path)
