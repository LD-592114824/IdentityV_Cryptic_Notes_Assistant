"""Mine development negatives while excluding every reviewed entrance neighborhood."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.entrance_yolo import image_tiles
from src.utils import imread_unicode


def overlaps(a,b,pad=16):
    return a[0]<b[2]+pad and a[2]>b[0]-pad and a[1]<b[3]+pad and a[3]>b[1]-pad


def main():
    root=Path('D:/IVH/training_runs/entrance_yolo_20261105')
    out=root/'dataset_hardneg'
    if (out/'manifest.json').exists():raise RuntimeError('Hard-negative dataset already exists')
    (out/'images/train').mkdir(parents=True,exist_ok=True);(out/'labels/train').mkdir(parents=True,exist_ok=True)
    frames=json.loads((root/'real_holdout_annotations.json').read_text(encoding='utf-8'))['frames']
    evaluated=json.loads((root/'evaluation.json').read_text(encoding='utf-8'))['modes']['tiled']['frames']
    rng=np.random.default_rng(20261106);records=[];seen=set()
    for f,ev in zip(frames,evaluated):
        if not f['name'].startswith('20261105_212'):continue  # Never train on the three earlier reference ROIs.
        image=imread_unicode(Path(f['path']));h,w=image.shape[:2]
        regions=[]
        for tile,x,y in image_tiles(image):regions.append((x,y,x+tile.shape[1],y+tile.shape[0]))
        for d in ev['detections']:
            a=d['bbox'];cx=(a[0]+a[2])/2;cy=(a[1]+a[3])/2
            # Smaller native-resolution context catches nearby distractors when
            # a full 640 tile would also contain the true entrance.
            regions.append((max(0,round(cx-64)),max(0,round(cy-64)),min(w,round(cx+64)),min(h,round(cy+64))))
        for region in regions:
            if any(overlaps(region,b) for b in f['boxes']):continue
            x1,y1,x2,y2=region;patch=image[y1:y2,x1:x2].copy()
            digest=hashlib.sha256(patch.tobytes()).hexdigest()
            if digest in seen:continue
            seen.add(digest)
            for variant in range(2):
                if patch.shape[:2]!=(640,640):
                    tile=np.full((640,640,3),(40,34,28),np.uint8)
                    ox=int(rng.integers(0,641-patch.shape[1]));oy=int(rng.integers(0,641-patch.shape[0]))
                    tile[oy:oy+patch.shape[0],ox:ox+patch.shape[1]]=patch
                else:tile=patch.copy()
                if variant:tile=np.clip(tile.astype(np.float32)*rng.uniform(.8,1.2)+rng.uniform(-3,4),0,255).astype(np.uint8)
                name=f'negative_{len(records):04}'
                cv2.imencode('.jpg',tile,[cv2.IMWRITE_JPEG_QUALITY,95])[1].tofile(out/'images/train'/f'{name}.jpg')
                (out/'labels/train'/f'{name}.txt').write_text('',encoding='ascii')
                records.append(dict(name=name,source=f['path'],source_sha256=f['sha256'],source_crop=list(region),variant=variant,
                                    true_entrance_boxes=f['boxes'],entrance_exclusion_padding=16))
    base=root/'dataset'
    (out/'data.yaml').write_text(f'path: {root.as_posix()}\ntrain:\n  - {base.as_posix()}/images/train\n  - {out.as_posix()}/images/train\nval: {base.as_posix()}/images/val\ntest: {base.as_posix()}/images/test\nnames:\n  0: entrance\n',encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps(dict(count=len(records),records=records,
        note='Latest 24 session frames now development data; their scores are no longer held-out performance. No positive real ROI is trained, no target is erased or mislabeled empty.'),ensure_ascii=False,indent=2),encoding='utf-8')
    print('hard negatives',len(records),'total training',944+len(records))


if __name__=='__main__':main()
