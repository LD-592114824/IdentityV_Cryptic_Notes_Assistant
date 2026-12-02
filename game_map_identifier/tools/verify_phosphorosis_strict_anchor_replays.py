"""Reproduce the historical ±48 strict search and check its archived placements."""
from pathlib import Path
import json
import sys
import copy
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.phosphorosis_joint import JointMatcher
from src.entrance_yolo import EntranceDetector
from src.phosphorosis_floor import read_floor_tabs
from src.utils import imread_unicode

out=ROOT/'reports/phosphorosis_strict_anchor_20261106'
old=json.loads((out/'historical_audit.json').read_text(encoding='utf-8'))
engines={};rows=[]
for source in old:
    if 'details' not in source:continue
    diff=source['difficulty']
    if diff not in engines:
        engines[diff]=JointMatcher(ROOT,diff)
        anchors=engines[diff].shared.entrance_anchors
        anchors.detector=EntranceDetector(anchors.directory/'model.onnx')
    engine=engines[diff];calls=[];original=engine.shared.localizer.localize_image
    def only_local(*args,**kwargs):
        assert kwargs.get('translation_anchor') is not None, 'Forbidden global match'
        calls.append(args[2]);return original(*args,**kwargs)
    engine.shared.localizer.localize_image=only_local
    try:
        image=imread_unicode(Path(source['path']));reading=read_floor_tabs(image)
        x,y,w,h=reading.excluded_rect;image[y:y+h,x:x+w]=0
        with patch('src.phosphorosis_shared_cv.ENTRANCE_SEARCH_RADIUS_PX',48):
            result=engine.match(image,floor_hint=-1,game_view=True)
    finally:engine.shared.localizer.localize_image=original
    details=engine.last_details
    details['entrance_anchor'].update(detector='historical_yolo',threshold=.5)
    assert not details['entrance_anchor']['fallback']
    assert len(calls)==len(set(calls)) and len(calls)==(14 if diff=='difficulty' else 15)
    historical=source['details'].get('entrance_local_results',source['details']['shared_results'])
    for key,current in details['shared_results'].items():
        previous=historical[key]
        assert current['best_position'] is None and previous['best_position'] is None or list(current['best_position'])==previous['best_position']
        if current['top_k_candidates']:
            assert abs(current['top_k_candidates'][0]['score']-previous['top_k_candidates'][0]['score'])<1e-5
    row=dict(name=source['name'],difficulty=diff,elapsed_ms=result.elapsed_ms,reason=result.reason,
        warning=result.warning,search_calls=len(calls),candidate_count=len(result.candidates),
        best=result.candidates[0].template.map_id if result.candidates else None,
        details=copy.deepcopy(details))
    rows.append(row)
    print(json.dumps({k:v for k,v in row.items() if k!='details'},ensure_ascii=False),flush=True)
    (out/'strict_replay.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
print('all anchored, no retries:',len(rows))
