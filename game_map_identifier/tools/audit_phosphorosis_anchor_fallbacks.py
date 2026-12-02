"""Replay historical policy in isolation; never reinstall it into the app."""
from pathlib import Path
import importlib.util
import json
import sys
import hashlib
import copy

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.phosphorosis_joint import JointMatcher
from src.entrance_yolo import EntranceDetector
from src.phosphorosis_floor import read_floor_tabs
from src.utils import imread_unicode

snapshot=ROOT/'backups/phosphorosis_strict_anchor_20261106/phosphorosis_shared_cv.py'
spec=importlib.util.spec_from_file_location('src._historical_anchor_audit',snapshot)
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
out=ROOT/'reports/phosphorosis_strict_anchor_20261106'
out.mkdir(exist_ok=True)
frames=json.loads(Path('D:/IVH/training_runs/entrance_yolo_20261105/real_holdout_annotations.json').read_text(encoding='utf-8'))['frames']
frames.append(dict(index=27,name='wide_entry_b1',path=str(ROOT/'tests/fixtures/phosphorosis_observations/wide_entry_b1.png'),boxes=[True]))
engines={};rows=[];seen={}
for frame in frames:
    path=Path(frame['path']);digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest in seen:
        rows.append(dict(name=frame['name'],duplicate_of=seen[digest]));continue
    seen[digest]=frame['name']
    if not frame['boxes']:
        rows.append(dict(name=frame['name'],path=str(path),skipped='annotated non-map or floor without entrance'));continue
    diff='difficulty' if '_difficulty_' in frame['name'] else 'nightmare'
    if diff not in engines:
        engine=JointMatcher(ROOT,diff);engine.shared=module.SharedCVMatcher(ROOT)
        anchors=engine.shared.entrance_anchors
        anchors.detector=EntranceDetector(anchors.directory/'model.onnx')
        engines[diff]=engine
    engine=engines[diff]
    image=imread_unicode(path);reading=read_floor_tabs(image)
    x,y,w,h=reading.excluded_rect;image[y:y+h,x:x+w]=0
    if reading.game_floor != -1:
        rows.append(dict(name=frame['name'],path=str(path),skipped='floor not confidently -1',floor=reading.game_floor));continue
    result=engine.match(image,floor_hint=-1,game_view=True)
    details=copy.deepcopy(engine.last_details);anchor=details['entrance_anchor']
    anchor.update(detector='historical_yolo',threshold=.5)
    row=dict(name=frame['name'],path=str(path),difficulty=diff,elapsed_ms=result.elapsed_ms,
        reason=result.reason,details=details)
    rows.append(row)
    print(json.dumps(dict(name=frame['name'],fallback=anchor.get('fallback',False),
        why=anchor.get('fallback_reason'),detected=len(anchor.get('detections',[]))),ensure_ascii=False),flush=True)
    (out/'historical_audit.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
(out/'historical_audit.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
print('done',len(rows),flush=True)
