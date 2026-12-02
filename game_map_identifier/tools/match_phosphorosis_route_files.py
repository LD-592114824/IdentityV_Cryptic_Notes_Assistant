"""Match annotated route sheets to clean floor templates; read-only sources."""
from pathlib import Path
import json
import cv2
import numpy as np

BASE=Path('C:/Users/LD/Desktop/磷光症')
OUT=Path(__file__).resolve().parents[1]/'reports/phosphorosis_routes_20261108'

def read(p,limit):
    im=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR)
    scale=min(1,limit/max(im.shape[:2]))
    if scale<1:im=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    return im

def features(im):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    gray=cv2.normalize(gray,None,0,255,cv2.NORM_MINMAX)
    kp,des=cv2.SIFT_create(nfeatures=6000,contrastThreshold=0.015,edgeThreshold=15).detectAndCompute(gray,None)
    return np.array([k.pt for k in kp],np.float32),des

def match(tp,td,rp,index):
    pairs=index.knnMatch(td,k=2)
    good=[a for a,b in pairs if a.distance<0.78*b.distance]
    if len(good)<4:return dict(inliers=0)
    src=np.float32([tp[m.queryIdx] for m in good]);dst=np.float32([rp[m.trainIdx] for m in good])
    mat,valid=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=4,maxIters=4000,confidence=.995)
    if mat is None:return dict(inliers=0)
    scale=float(np.hypot(mat[0,0],mat[1,0]));angle=float(np.degrees(np.arctan2(mat[1,0],mat[0,0])))
    n=int(valid.sum())
    if abs(angle)>5 or not .15<scale<4:return dict(inliers=0)
    keep=src[valid.ravel()>0]
    return dict(inliers=n,scale=scale,angle=angle,matrix=mat.tolist(),span=np.ptp(keep,axis=0).tolist())

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    templates={}
    for difficulty in ['困难','噩梦']:
        entries=[]
        for folder in sorted((BASE/f'磷光症-{difficulty}2026-11-05').glob('*/*/default-with-background')):
            for floor in (2,3,4):
                p=folder/f'floor-{floor}.png';im=read(p,850);pts,des=features(im)
                entries.append((folder.parent.name,floor,p,im.shape[:2],pts,des))
        templates[difficulty]=entries
    results=[]
    for author in ['凉哈皮','展十']:
        for path in sorted((BASE/f'{author}1108').rglob('*.jpg')):
            if '教学' in path.name:continue
            difficulty='困难' if '困难' in str(path) else '噩梦'
            im=read(path,2400);rp,rd=features(im)
            index=cv2.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=100));index.add([rd]);index.train()
            per_map={}
            for number,floor,tpath,shape,tp,td in templates[difficulty]:
                m=match(tp,td,rp,index);m.update(floor=floor,template=str(tpath),shape=shape)
                per_map.setdefault(number,[]).append(m)
            rankings=sorted([dict(number=k,score=sum(x['inliers'] for x in v),floors=v) for k,v in per_map.items()],key=lambda a:-a['score'])
            result=dict(source=str(path),author=author,difficulty=difficulty,route_shape=im.shape[:2],ranking=rankings)
            results.append(result)
            print(author,difficulty,path.name,[(x['number'],x['score']) for x in rankings[:3]],flush=True)
            (OUT/'matches.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
