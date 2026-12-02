"""Evaluate real held-out observations, export ONNX, verify OpenCV parity."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.entrance_yolo import EntranceDetection, EntranceDetector, image_tiles, suppress_duplicates, clipped_at_tile_seam
from src.utils import imread_unicode,imwrite_unicode


def iou(a,b):
    x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3])
    intersection=max(0,x2-x1)*max(0,y2-y1)
    return intersection/max(1.,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('D:/IVH/training_runs/entrance_yolo_20261105'))
    parser.add_argument('--run',default='yolo11n')
    args=parser.parse_args();root=args.root.resolve()
    os.environ['YOLO_CONFIG_DIR']=str(root/'ultralytics_settings');os.environ['YOLO_AUTOINSTALL']='False'
    from ultralytics import YOLO
    import torch
    torch.set_num_threads(4);cv2.setNumThreads(4)
    path=root/args.run/'weights/best.pt';model=YOLO(str(path))
    test=model.val(data=str(root/'dataset/data.yaml'),split='test',imgsz=640,batch=8,device=0,
                   workers=0,project=str(root),name='template_test_'+args.run,plots=True,verbose=False)
    report={'template_test':{k:float(v) for k,v in test.results_dict.items()},
            'real_holdout_note':'22 positive frames and 5 negative frames; most are correlated frames from one session, not 27 independent sessions.',
            'evaluation_status':'independent reference for v1; latest-session negatives are development data for hardneg run',
            'confidence_threshold':.5,'iou_threshold':.5,'modes':{}}
    frames=json.loads((root/'real_holdout_annotations.json').read_text(encoding='utf-8'))['frames']
    for tiled in (False,True):
        name='tiled' if tiled else 'whole_roi';rows=[];tp=fp=fn=0;times=[]
        for f in frames:
            image=imread_unicode(Path(f['path']));tiles=image_tiles(image,tiled)
            started=time.perf_counter()
            pred=model.predict([a for a,x,y in tiles],imgsz=640,conf=.5,iou=.45,device=0,verbose=False)
            detections=[]
            for output,(tile,ox,oy) in zip(pred,tiles):
                for box,conf in zip(output.boxes.xyxy.cpu().numpy(),output.boxes.conf.cpu().numpy()):
                    if tiled and clipped_at_tile_seam(box,ox,oy,tile.shape,image.shape):continue
                    detections.append(EntranceDetection(tuple(float(v) for v in box+np.array([ox,oy,ox,oy])),float(conf)))
            detections=suppress_duplicates(detections,.5)
            elapsed=(time.perf_counter()-started)*1000;times.append(elapsed)
            gt=list(f['boxes']);matched=set();hits=0
            for d in detections:
                index=max(range(len(gt)),key=lambda i:iou(d.bbox,gt[i])) if gt else None
                if index is not None and index not in matched and iou(d.bbox,gt[index])>=.5:
                    hits+=1;matched.add(index)
            tp+=hits;fp+=len(detections)-hits;fn+=len(gt)-hits
            rows.append(dict(name=f['name'],ground_truth=gt,detections=[asdict(d) for d in detections],tp=hits,fp=len(detections)-hits,fn=len(gt)-hits,elapsed_ms=elapsed))
            if tiled:
                for d in detections:
                    x1,y1,x2,y2=map(round,d.bbox);cv2.rectangle(image,(x1,y1),(x2,y2),(50,240,80),2)
                    cv2.putText(image,f'entrance {d.confidence:.2f}',(max(0,x1-30),max(18,y1-8)),0,.55,(50,240,80),1)
                output_dir=root/('real_predictions_'+args.run);output_dir.mkdir(exist_ok=True)
                imwrite_unicode(output_dir/(f['name']+'.jpg'),image)
        report['modes'][name]=dict(tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                                 median_warm_ms=float(np.median(times[1:])),frames=rows)
        report['modes'][name]['subsets']={}
        for subset,selected in [('latest_session_development',[r for r in rows if r['name'].startswith('20261105_212')]),
                                ('earlier_reference_not_trained',[r for r in rows if not r['name'].startswith('20261105_212')])]:
            report['modes'][name]['subsets'][subset]={k:sum(r[k] for r in selected) for k in ('tp','fp','fn')}
            report['modes'][name]['subsets'][subset]['frames']=len(selected)
        print(name,tp,fp,fn,flush=True)
    # Preserve FP32 ONNX compatibility with the app's existing OpenCV DNN.
    exported=model.export(format='onnx',imgsz=640,batch=1,dynamic=False,simplify=False,opset=12,nms=False,device='cpu')
    detector=EntranceDetector(Path(exported));parity=[]
    for index in (0,7,23,24,25,26):
        f=frames[index];image=imread_unicode(Path(f['path']))
        detections=detector.detect(image)
        reference=report['modes']['tiled']['frames'][index]['detections']
        same_count=len(reference)==len(detections)
        equivalent=same_count and all(any(iou(d.bbox,r['bbox'])>.95 and abs(d.confidence-r['confidence'])<.02 for r in reference) for d in detections)
        parity.append(dict(name=f['name'],detections=[asdict(d) for d in detections],elapsed_ms=detector.last_elapsed_ms,torch_onnx_equivalent=equivalent))
    report['opencv_onnx_checks']=parity
    report['models']=[{'file':str(p),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in (path,Path(exported))]
    (root/('evaluation.json' if args.run=='yolo11n' else 'evaluation_'+args.run+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    assert all(r['torch_onnx_equivalent'] for r in parity), 'ONNX parity failed; inspect evaluation.json before deployment'
    print(json.dumps({k:{q:v for q,v in r.items() if q!='frames'} for k,r in report['modes'].items()},indent=2))


if __name__=='__main__':main()
