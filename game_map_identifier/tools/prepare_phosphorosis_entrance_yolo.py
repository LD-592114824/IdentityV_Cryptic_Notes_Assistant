"""Reproducible one-class dataset from clean templates only (no gameplay training)."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.phosphorosis_templates import load_catalog
from src.utils import imread_unicode, imwrite_unicode

SIZE = 640
YY, XX = np.mgrid[:SIZE, :SIZE].astype(np.float32)


def split_for(map_id):
    # Identical -1-floor layouts 02/03/07, 04/05, 09/15, 10/14 stay together.
    if map_id in ('04', '05', '08', '12'):
        return 'test'
    if map_id in ('09', '13', '15'):
        return 'val'
    return 'train'


def augment(image, rng, box):
    a = image.astype(np.float32)
    # Low-frequency, blue-gray lighting and fog rather than implausible rotations.
    if rng.random() < .7:
        glow = np.exp(-((XX-rng.uniform(0,SIZE))**2 + (YY-rng.uniform(0,SIZE))**2) / rng.uniform(80000,300000))
        a += glow[...,None] * np.array([rng.uniform(4,27),rng.uniform(2,20),rng.uniform(0,14)])
    if box is not None and rng.random() < .65:
        cx,cy = (box[:2]+box[2:])/2
        reveal = np.exp(-((XX-cx)**2+(YY-cy)**2)/rng.uniform(5000,85000))
        reveal = np.clip(reveal*2,0,1)
        bg = np.array([42,35,29],np.float32) + (YY/SIZE)[...,None]*rng.uniform(0,12)
        a = a*reveal[...,None] + bg*(1-reveal[...,None])
    a = a*rng.uniform(.65,1.4) + rng.uniform(-5,8)
    if rng.random() < .30:
        a = cv2.GaussianBlur(a,(3,3),rng.uniform(.35,.9))
    a += rng.normal(0,rng.uniform(0,1.8),a.shape)
    a = np.clip(a,0,255).astype(np.uint8)
    if box is not None and rng.random() < .18:
        # Partial occlusion; never erase more than a fifth of the target.
        x1,y1,x2,y2 = np.rint(box).astype(int)
        h = max(1,round((y2-y1)*.15))
        a[max(0,y1):max(0,y1)+h,max(0,x1):min(SIZE,x2)] = (45,38,31)
    return a


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('D:/IVH/training_runs/entrance_yolo_20261105/dataset'))
    args = parser.parse_args()
    out = args.output.resolve()
    if (out/'manifest.json').exists():
        raise RuntimeError('Dataset already exists; choose another output to preserve provenance.')
    out.mkdir(parents=True,exist_ok=True)
    catalog = [t for diff in ('difficulty','nightmare') for t in load_catalog(ROOT,diff,verify_hashes=True).floors]
    anchor = next(t for t in catalog if t.difficulty=='nightmare' and t.map_id=='12' and t.game_floor==-1)
    seed = imread_unicode(anchor.path)[843:891,550:604].copy()
    imwrite_unicode(out/'annotation_seed.png',seed)
    sources=[]
    for t in catalog:
        image=imread_unicode(t.path)
        _,score,_,pt=cv2.minMaxLoc(cv2.matchTemplate(image,seed,cv2.TM_CCOEFF_NORMED))
        if t.game_floor == -1:
            assert score > .99, (t.key,score)
            # Tight box around the visible door/arrow and outline; not its broad halo.
            box=[pt[0]+11,pt[1]+5,pt[0]+45,pt[1]+42]
        else:
            assert score < .8, (t.key,score)
            box=None
        sources.append(dict(key=t.key,path=str(t.path),map_id=t.map_id,floor=t.game_floor,
                            sha256=t.sha256,split=split_for(t.map_id),box=box,annotation_score=score))
    grouped=defaultdict(list)
    for r in sources:grouped[r['sha256']].append(r)
    unique=[]
    for group in grouped.values():
        # Shared empty-floor backgrounds must not leak across splits. Keep one
        # train copy, omit identical validation/test copies (retain all provenance).
        if group[0]['box'] is not None:
            assert len({r['split'] for r in group})==1
        group.sort(key=lambda r:(('train','val','test').index(r['split']),r['key']))
        row=dict(group[0]);row['aliases']=[r['key'] for r in group];unique.append(row)
    assert len([r for r in sources if r['box']])==29
    rng=np.random.default_rng(20261105)
    samples=[];counts=Counter();positive_counts=Counter()
    previews=[]
    for row in unique:
        image=imread_unicode(Path(row['path']));h,w=image.shape[:2]
        box=np.array(row['box'],np.float32) if row['box'] else None
        split=row['split'];positive_n=(48 if split=='train' else 16) if box is not None else 0
        negative_n=8 if split=='train' else 5
        for positive,n in ((True,positive_n),(False,negative_n)):
            for i in range(n):
                scale=float(rng.uniform(.36,1.08))
                for attempt in range(100):
                    if positive:
                        center=(box[:2]+box[2:])/2
                        target=rng.uniform(25,SIZE-25,2)
                        offset=target-center*scale
                    else:
                        center=rng.uniform([-w*.25,-h*.25],[w*1.25,h*1.25]);offset=np.array([SIZE/2,SIZE/2])-center*scale
                    projected=box*scale+np.tile(offset,2) if box is not None else None
                    overlap=projected is not None and projected[0]<SIZE and projected[1]<SIZE and projected[2]>0 and projected[3]>0
                    if positive or not overlap:break
                else:
                    # Small source maps may fit wholly inside a 640 tile. Move
                    # the entrance beyond the tile rather than mislabel it empty.
                    offset=np.array([-80.,SIZE/2])-(box[:2]+box[2:])/2*scale
                matrix=np.float32([[scale,0,offset[0]],[0,scale,offset[1]]])
                tile=cv2.warpAffine(image,matrix,(SIZE,SIZE),flags=cv2.INTER_AREA,borderValue=tuple(int(v) for v in image[0,0,:3]))
                label=projected if positive else None
                tile=augment(tile,rng,label)
                name=row['key'].replace('/','_')+f'_{"p" if positive else "n"}{i:03}'
                ip=out/'images'/split/(name+'.jpg');lp=out/'labels'/split/(name+'.txt')
                ip.parent.mkdir(parents=True,exist_ok=True);lp.parent.mkdir(parents=True,exist_ok=True)
                cv2.imencode('.jpg',tile,[cv2.IMWRITE_JPEG_QUALITY,int(rng.integers(82,100))])[1].tofile(ip)
                text=''
                if label is not None:
                    cx,cy=(label[:2]+label[2:])/2/SIZE;bw,bh=(label[2:]-label[:2])/SIZE
                    assert 0<cx<1 and 0<cy<1 and bw>0 and bh>0
                    text=f'0 {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}\n'
                    positive_counts[split]+=1
                lp.write_text(text,encoding='ascii');counts[split]+=1
                samples.append(dict(image=str(ip.relative_to(out)),source_sha256=row['sha256'],source_key=row['key'],positive=positive,
                                    source_to_tile=matrix.tolist()))
                if positive and i<2:
                    preview=tile.copy();x1,y1,x2,y2=np.rint(label).astype(int)
                    cv2.rectangle(preview,(x1,y1),(x2,y2),(40,240,70),2)
                    preview=cv2.resize(preview,(256,256));cv2.putText(preview,split+' '+row['key'].split('/')[1][0]+row['map_id'],(5,18),0,.45,(255,255,255),1)
                    previews.append(preview)
    (out/'data.yaml').write_text(f'path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: entrance\n',encoding='utf-8')
    manifest=dict(seed=20261105,class_name='entrance',floor_rule='positive only game floor -1; source floor-4',
                  template_count=len(sources),unique_template_count=len(unique),original_positive_templates=29,
                  original_negative_templates=87,counts=dict(counts),positive_counts=dict(positive_counts),sources=sources,
                  deduplicated_sources=unique,samples=samples,notes=['No game ROI used for training or threshold selection.',
                  'Shared icon sprite is identical across templates; template metrics do not establish real-game generalization.'])
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    canvas=np.zeros((((len(previews)+7)//8)*256,8*256,3),np.uint8)
    for i,a in enumerate(previews):canvas[i//8*256:(i//8+1)*256,i%8*256:(i%8+1)*256]=a
    imwrite_unicode(out/'augmentation_review.jpg',canvas)
    print(json.dumps({'counts':dict(counts),'positive_counts':dict(positive_counts),'unique_sources':len(unique)},indent=2))


if __name__=='__main__':main()
