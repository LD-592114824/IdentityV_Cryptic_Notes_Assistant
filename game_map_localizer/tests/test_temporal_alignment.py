import cv2
import numpy as np
import pytest

from localize_frame import _TEMPORAL_ALIGNMENT_STATE, _temporal_state_for_key
from src.color_segmenter import SegmentationResult
from src.masked_matcher import LocalizationResult, MatchCandidate, match_single_frame
from src.template_preprocessor import ProcessedTemplate
from src.temporal_alignment import reference_translation, temporal_candidate, score_rejection_reason, simple_rejection_reason


def state():
    return dict(map_id='nightmare_27_b1', best_scale=1.5,
                reference_translation=[100., 200.], edge_canvas=np.ones((240,320),np.uint8),
                source_roi_size=[320,240], timestamp=100.)


def predict(**kwargs):
    values=dict(state=state(),current_edge=np.ones((240,320),np.uint8),map_id='nightmare_27_b1',fixed_scale=1.5,
                cfg={'temporal_alignment_frame_time':101.},observation_origin=(30,20),template_offset=(10,15),
                estimate=lambda *a,**k:(0.,0.,1.))
    values.update(kwargs)
    return temporal_candidate(**values)


def test_reference_transform_is_invariant_to_changing_observation_crop():
    for crop in ((0,0),(30,20),(200,100)):
        position=[100-10+1.5*crop[0],200-15+1.5*crop[1]]
        assert reference_translation(position,1.5,crop,(10,15))==[100,200]
    window,diag=predict()
    assert window['predicted_top_left']==[135,215]
    assert window['radius_px']==30 and diag['temporal_alignment_prediction_mode']=='phase'


def test_phase_shift_uses_reference_roi_then_rebases_current_crop():
    window,_=predict(estimate=lambda *a,**k:(12.,-8.,.8))
    assert window['predicted_top_left']==[117,227]


@pytest.mark.parametrize('shift',[None,(10.,20.,.01)])
def test_weak_phase_uses_60_pixel_window_without_untrusted_motion(shift):
    window,diag=predict(estimate=lambda *a,**k:shift)
    assert window['radius_px']==60 and window['predicted_top_left']==[135,215]
    assert diag['temporal_alignment_prediction_mode']=='previous_transform'


@pytest.mark.parametrize('changes',[
    {'cfg':{'temporal_alignment_frame_time':161.}},
    {'cfg':{'temporal_alignment_frame_time':99.}},
    {'map_id':'nightmare_27_1st'}, {'fixed_scale':1.6},
    {'current_edge':np.ones((120,160),np.uint8)},
])
def test_stale_or_incompatible_geometry_does_not_predict(changes):
    assert predict(**changes) is None


def test_floor_round_trip_and_session_change_cannot_revive_an_old_anchor():
    try:
        _TEMPORAL_ALIGNMENT_STATE['nightmare_27_b1']={'continuity_key':('b1','session1')}
        assert _temporal_state_for_key('nightmare_27_b1',('b1','session1')) is not None
        assert _temporal_state_for_key('nightmare_27_1st',('1st','session1')) is None
        assert _temporal_state_for_key('nightmare_27_b1',('b1','session1')) is None
        _TEMPORAL_ALIGNMENT_STATE['nightmare_27_b1']={'continuity_key':('b1','session1')}
        assert _temporal_state_for_key('nightmare_27_b1',('b1','session2')) is None
    finally:
        _TEMPORAL_ALIGNMENT_STATE.clear()


def masks():
    corridor=np.zeros((50,60),np.uint8);room=np.zeros_like(corridor)
    cv2.rectangle(corridor,(3,25),(52,36),255,-1)
    cv2.rectangle(room,(9,4),(31,23),255,-1)
    union=corridor|room;edge=cv2.Canny(union,40,120);zero=np.zeros_like(union)
    observation=SegmentationResult(corridor,room,union,edge,zero,union,ignore_mask=zero)
    def placed(mask):
        canvas=np.zeros((150,180),np.uint8);canvas[60:110,42:102]=mask;return canvas
    tc,tr,te=map(placed,(corridor,room,edge))
    template=ProcessedTemplate('nightmare_27_b1',np.zeros((150,180,3),np.uint8),tc,tr,tc|tr,te,np.zeros_like(te),
                               cv2.distanceTransform(255-te,cv2.DIST_L2,3),(0,0),'test.png')
    return template,observation


@pytest.mark.parametrize('window_key', ['temporal_alignment_window', 'translation_search_window'])
def test_padded_local_window_finds_same_position_and_single_peak_margin_is_unknown(window_key):
    template,observation=masks()
    cfg=dict(fixed_scale=1.,top_k=1,candidate_pool_size=1,candidate_border_padding=8,
             corridor_weight=.3,room_weight=.3,edge_weight=.4,stair_weight=0.,
             pre_match_search_windows_enabled=False,low_resolution_coarse_enabled=False,
             **{window_key: {'predicted_top_left':[42,60],'radius_px':2}})
    result=match_single_frame(template=template,observation=observation,cfg=cfg,player_roi=None)
    assert result.best_position==(42,60)
    assert result.confidence==0. and result.low_confidence
    assert result.match_diagnostics['candidate_margin_known'] is False
    assert result.match_diagnostics['confidence_domain']=='local'
    assert result.match_diagnostics[window_key+'_applied'] is True
    assert score_rejection_reason(result,{}) is None



def result(score=.9,gap=0.,count=1,position=(42,60)):
    candidates=[MatchCandidate(position,1.,score,.9,.9,.9,0.) for _ in range(count)]
    return LocalizationResult('nightmare_27_b1',position,1.,gap,True,candidates,None,None)


def test_empty_translation_window_does_no_observation_pixel_work(monkeypatch):
    from src import masked_matcher as matcher
    template,observation=masks()
    def forbidden(*args,**kwargs):
        raise AssertionError('An empty translation window should have no pixel work')
    for fn in ('_scale_masks','_candidate_seed_response','_has_matchable_component'):
        monkeypatch.setattr(matcher,fn,forbidden)
    cfg=dict(fixed_scale=1.,candidate_border_padding=8,pre_match_search_windows_enabled=False,
             translation_search_window={'predicted_top_left':[-500,-500],'radius_px':48})
    out=match_single_frame(template=template,observation=observation,cfg=cfg,player_roi=None)
    assert out.best_position is None and out.match_diagnostics['translation_empty_scales_skipped']==1


def test_translation_mask_cache_detects_changed_observation():
    template,observation=masks()
    cfg=dict(fixed_scale=1.,candidate_border_padding=8,pre_match_search_windows_enabled=False,
             _translation_mask_cache={},translation_search_window={'predicted_top_left':[42,60],'radius_px':48})
    def match():
        return match_single_frame(template=template,observation=observation,cfg=cfg,player_roi=None)
    first=match()
    assert not first.match_diagnostics['translation_observation_masks_reused']
    second=match()
    assert second.best_position==first.best_position
    assert second.match_diagnostics['translation_observation_masks_reused']
    observation.edge_mask[0,0]^=255
    assert not match().match_diagnostics['translation_observation_masks_reused']


@pytest.mark.parametrize('r,window,reason',[
    (result(score=.4),None,'low_score'),
    (result(score=.65),None,'single_candidate_low_score'),
    (result(gap=.01,count=2),None,'ambiguous_candidates'),
    (result(score=float('nan')),None,'invalid_candidate'),
    (result(),{'predicted_top_left':[15,60],'radius_px':30},'window_border'),
    (result(score=.8),None,None),
    (result(score=.6,gap=.1,count=2),None,None),
])
def test_cv_score_and_boundary_gates_require_no_extra_image_evidence(r,window,reason):
    assert score_rejection_reason(r,{},window)==reason


def test_unique_local_peak_uses_existing_score_without_fabricating_a_gap():
    r=result()
    assert score_rejection_reason(r,{}) is None
    assert r.confidence==0.


def test_failed_global_score_cannot_become_a_trusted_anchor():
    assert score_rejection_reason(result(),{},minimum_score=2.)=='low_score'


def test_simple_window_only_rebases_previous_transform_without_image_motion_estimation():
    def forbidden(*args,**kwargs):
        raise AssertionError('Simple mode must not estimate image motion')
    window,diag=predict(current_edge=None,source_roi_size=(320,240),
                        cfg={'temporal_alignment_frame_time':101.,'temporal_alignment_strategy':'simple'},estimate=forbidden)
    assert window=={'predicted_top_left':[135,215],'radius_px':120}
    assert diag['temporal_alignment_prediction_mode']=='fixed_previous'


@pytest.mark.parametrize('r,window,reason',[
    (result(score=.69),None,'low_score'),
    (result(score=.74),None,'low_score'),
    (result(score=.78),None,None),
    (result(score=.8,gap=.01,count=2),None,'ambiguous_candidates'),
    (result(),{'predicted_top_left':[-75,60],'radius_px':120},'window_border'),
    (result(score=.8),None,None),
    (result(score=.8,gap=.15,count=2),None,None),
])
def test_simple_gate_reuses_scores_without_fabricating_a_missing_runner_up(r,window,reason):
    assert simple_rejection_reason(r,{},window)==reason
