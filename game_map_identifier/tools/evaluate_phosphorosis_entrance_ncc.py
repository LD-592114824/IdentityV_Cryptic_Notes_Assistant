"""Offline comparison of a fixed-size entrance glyph and the shipped CPU ONNX detector."""
import json
import math
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.entrance_yolo import EntranceDetector
from src.entrance_ncc import detect_glyph
from src.utils import imread_unicode


def iou(a, b):
    area = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    return area / ((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area)


def main():
    cv2.setNumThreads(4)
    training = Path('D:/IVH/training_runs/entrance_yolo_20261105')
    frames = json.loads((training/'real_holdout_annotations.json').read_text(encoding='utf-8'))['frames']
    seed = imread_unicode(training/'dataset/annotation_seed.png')
    glyph = cv2.resize(cv2.cvtColor(seed,cv2.COLOR_BGR2GRAY),None,fx=1/1.490,fy=1/1.490,interpolation=cv2.INTER_AREA)
    model = EntranceDetector(ROOT/'assets/modes/phosphorosis/entrance_detector/model.onnx')
    methods = dict(ncc=lambda image:detect_glyph(image,glyph), yolo=model.detect)
    images = [imread_unicode(Path(frame['path'])) for frame in frames]
    for detect in methods.values():
        detect(images[0])
    rows = []
    for index,(frame,image) in enumerate(zip(frames,images)):
        for method in (list(methods) if index%2==0 else list(reversed(methods))):
            started = time.perf_counter()
            found = methods[method](image)
            ms = 1000*(time.perf_counter()-started)
            unmatched = list(frame['boxes'])
            errors = []
            for detection in found:
                truth = max(unmatched,key=lambda b:iou(b,detection.bbox),default=None)
                if truth is not None and iou(truth,detection.bbox)>=.5:
                    errors.append(math.dist(detection.center,((truth[0]+truth[2])/2,(truth[1]+truth[3])/2)))
                    unmatched.remove(truth)
            rows.append(dict(frame=frame['name'],method=method,ms=ms,tp=len(errors),fp=len(found)-len(errors),
                fn=len(unmatched),center_errors=errors,boxes=[(d.bbox,d.confidence) for d in found]))
    summary = {}
    for method in methods:
        selected = [row for row in rows if row['method']==method]
        errors = [err for row in selected for err in row['center_errors']]
        summary[method] = {key:sum(row[key] for row in selected) for key in ('tp','fp','fn')}
        summary[method].update(median_ms=statistics.median(row['ms'] for row in selected),
            p95_ms=float(np.percentile([row['ms'] for row in selected],95)),
            mean_center_error=statistics.mean(errors) if errors else None,max_center_error=max(errors,default=None))
    out = ROOT/'reports/phosphorosis_entrance_ncc_20261106'
    out.mkdir(exist_ok=True)
    (out/'comparison.json').write_text(json.dumps(dict(threads=4,threshold=.80,summary=summary,rows=rows),
        ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
