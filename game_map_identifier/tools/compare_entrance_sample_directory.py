"""Run both offline entrance detectors on every raw input ROI, without floor gating."""
import hashlib
import json
from pathlib import Path
import statistics
import time

import cv2
from evaluate_phosphorosis_entrance_ncc import ROOT, detect_glyph, EntranceDetector, imread_unicode

BASE = ROOT/'assets/debug/semantic_cv_location/phosphorosis'
OUT = ROOT/'reports/phosphorosis_entrance_full_directory'


def main():
    OUT.mkdir(exist_ok=True)
    paths = sorted(BASE.rglob('input_roi.png'))
    training = Path('D:/IVH/training_runs/entrance_yolo_20261105')
    labels = json.loads((training/'real_holdout_annotations.json').read_text(encoding='utf-8'))['frames']
    known = {row['sha256']:row['boxes'] for row in labels}
    seed = imread_unicode(training/'dataset/annotation_seed.png')
    glyph = cv2.resize(cv2.cvtColor(seed,cv2.COLOR_BGR2GRAY),None,fx=1/1.490,fy=1/1.490,interpolation=cv2.INTER_AREA)
    cv2.setNumThreads(4)
    detector = EntranceDetector(ROOT/'assets/modes/phosphorosis/entrance_detector/model.onnx')
    methods = dict(ncc=lambda roi:detect_glyph(roi,glyph),yolo=detector.detect)
    for method in methods.values():
        method(imread_unicode(paths[0]))
    rows = []
    for index,path in enumerate(paths,1):
        image = imread_unicode(path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        metadata = json.loads((path.parent/'capture.json').read_text(encoding='utf-8-sig'))
        row = dict(index=index,name=path.parent.name,path=str(path),sha=sha,floor=metadata['floor'],
            scale=metadata['canvas_scale'],size=[image.shape[1],image.shape[0]],existing_truth=known.get(sha))
        assert row['scale']==1.0
        for name in (list(methods) if index%2==0 else list(reversed(methods))):
            start = time.perf_counter()
            detections = methods[name](image)
            row[name+'_ms'] = 1000*(time.perf_counter()-start)
            row[name] = [dict(box=list(d.bbox),confidence=d.confidence) for d in detections]
        rows.append(row)
        if index%20==0:
            print(index,flush=True)
    (OUT/'predictions.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    print(len(rows),{k:statistics.median(r[k+'_ms'] for r in rows) for k in methods},flush=True)


if __name__=='__main__':
    main()
