"""Reproduce the historical YOLO call counts by explicitly injecting the offline detector."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.entrance_yolo import EntranceDetector
from src.phosphorosis_entrance_anchor import EntranceAnchors
from src.phosphorosis_joint import JointMatcher
from src.phosphorosis_floor import read_floor_tabs
from src.phosphorosis_templates import load_catalog
from src.utils import imread_unicode

out=ROOT/'reports/phosphorosis_strict_anchor_20261106'
out.mkdir(exist_ok=True)
image=imread_unicode(ROOT/'tests/fixtures/phosphorosis_observations/nightmare12_b1.png')
x,y,w,h=read_floor_tabs(image).excluded_rect;image[y:y+h,x:x+w]=0
rows=[]
for diff,expected in [('difficulty',14),('nightmare',15)]:
    engine=JointMatcher(ROOT,diff);anchors=engine.shared.entrance_anchors
    detector=EntranceDetector(anchors.directory/'model.onnx');anchors.detector=detector
    counts={};events=[];source_net=detector.net
    class CountingNet:
        def __getattr__(self,name):return getattr(source_net,name)
        def forward(self,*args,**kwargs):
            counts['tile_forward']+=1
            return source_net.forward(*args,**kwargs)
    detector.net=CountingNet();detect=detector.detect
    def detect_once(*args,**kwargs):
        counts['roi_yolo']+=1;events.append('ROI_YOLO')
        return detect(*args,**kwargs)
    detector.detect=detect_once
    localize=engine.shared.localizer.localize_image
    def locate(*args,**kwargs):
        assert kwargs.get('translation_anchor') is not None
        counts['cv']+=1;events.append('CV:'+args[2])
        return localize(*args,**kwargs)
    engine.shared.localizer.localize_image=locate
    try:
        for observation in (1,2):
            counts.update(roi_yolo=0,tile_forward=0,cv=0);events.clear()
            before=len(anchors.validated)
            frame=image.copy();frame[0,0]=observation  # Fresh frame, same visible entrance.
            result=engine.match(frame,floor_hint=-1,game_view=True)
            assert counts==dict(roi_yolo=1,tile_forward=9,cv=expected),counts
            assert events[0]=='ROI_YOLO' and all(v.startswith('CV:') for v in events[1:])
            assert len(anchors.validated)==expected
            if observation==2:assert before==expected
            rows.append(dict(difficulty=diff,observation=observation,counts=dict(counts),
                template_coordinate_cache_before=before,template_coordinate_cache_after=len(anchors.validated),
                event_order=list(events),elapsed_ms=result.elapsed_ms))
    finally:engine.shared.localizer.localize_image=localize

# Fresh objects reload the durable coordinates without loading any model or
# running a detector. This is what happens after restarting the application.
new_a=EntranceAnchors(ROOT);new_b=EntranceAnchors(ROOT)
floors=[f for diff in ('difficulty','nightmare') for f in load_catalog(ROOT,diff).floors if f.game_floor==-1]
assert len(floors)==29
for f in floors:assert new_a.template_point(f)==new_b.template_point(f) is not None
assert new_a.detector is None and new_b.detector is None
report=dict(persistent_coordinates='assets/modes/phosphorosis/entrance_detector/template_anchors.json',
    verified_template_count=29,template_yolo_calls=0,restart_reload_without_model=True,
    roi_detection_scope='one request per G, nine overlapping native-resolution tiles',observations=rows)
(out/'yolo_call_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
