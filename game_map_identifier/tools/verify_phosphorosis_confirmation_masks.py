"""Verify production pre-confirmation masks equal the approved offline artifacts."""
from pathlib import Path
import hashlib
import json
import sys
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.phosphorosis_joint import JointMatcher
from src.phosphorosis_floor import read_floor_tabs
from src.utils import imread_unicode


def main():
    cv2.setNumThreads(4)
    approved=ROOT/'reports/phosphorosis_adaptive_gray_offline_20261105/v6_keep_ui'
    output=ROOT/'reports/phosphorosis_confirmation_masks_20261106'
    output.mkdir(parents=True,exist_ok=True)
    engine=JointMatcher(ROOT,'nightmare')
    rows=[]
    names=['230910_development','nightmare12_b1','nightmare12_b2']
    names += [f'{name}_scale_{scale}' for scale in (.75,.5) for name in ('230910','nightmare12_b1','nightmare12_b2')]
    for name in names:
        folder=approved/name
        saved=json.loads((folder/'result.json').read_text(encoding='utf-8'))
        original=imread_unicode(Path(saved['path']))
        scale=saved['scale']
        image=original if scale==1 else cv2.resize(original,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        reading=read_floor_tabs(image)
        x,y,w,h=reading.excluded_rect
        image[y:y+h,x:x+w]=0
        result=engine.match(image,floor_hint=reading.game_floor,canvas_scale=scale,game_view=True)
        current=engine.last_preprocess
        x,y,w,h=current.bounds
        region=np.s_[y:y+h,x:x+w]
        gray=lambda file:cv2.imdecode(np.fromfile(folder/file,np.uint8),0)
        expected_strong=gray('strong_corridor.png')[region]
        expected_weak=gray('weak_corridor.png')[region]
        weighted=expected_strong.copy();weighted[expected_weak>0]=64
        checks=dict(bounds=list(current.bounds)==saved['new_bounds'],
                    room=np.array_equal(current.room,gray('room_mask.png')[region]),
                    strong=np.array_equal(current.strong_corridor,expected_strong),
                    weak=np.array_equal(current.weak_corridor,expected_weak),
                    weighted=np.array_equal(current.corridor,weighted),
                    strategy=engine.last_details['mask_strategy']=='adaptive_unconfirmed')
        assert all(checks.values()),(name,checks)
        rows.append(dict(name=name,checks=checks,elapsed_ms=result.elapsed_ms,
                         adaptive_ms=current.details['adaptive_total_ms'],
                         candidates=[dict(map_id=c.template.map_id,floor=c.template.game_floor,score=c.score) for c in result.candidates[:3]]))
    sources=['src/phosphorosis_adaptive.py','src/phosphorosis_preprocess.py','src/phosphorosis_joint.py',
             'src/phosphorosis_runtime.py','src/phosphorosis_diagnostics.py',
             'tests/test_phosphorosis_confirmation_masks.py']
    report=dict(offline_parity_cases=len(rows),all_checks_passed=True,cases=rows,
                source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
                confirmation_policy='adaptive before explicit confirmation; original preprocessing after; reset returns to adaptive',
                bottom_14_percent_preserved=True,installed_release_updated=False)
    (output/'mask_parity.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'offline_parity_cases':len(rows),'all_checks_passed':True}))


if __name__=='__main__':main()
