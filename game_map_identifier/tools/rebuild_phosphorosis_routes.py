"""Reconstruct annotated routes in immutable clean-template coordinates.

Follows redraw_nightmare19_21_routes_on_clean_templates: separate semantic
ink, register each floor, inverse-transfer ink, keep the clean image as base.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import shutil
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from match_phosphorosis_route_files import BASE,OUT,read,features
from rebuild_nightmare_lianghapi_map01 import semantic_annotation_mask
from rebuild_nightmare_zhanshi_map01 import annotation_mask as zhanshi_annotation_mask

DEST=BASE/'重建路线图'
REPORT=OUT/'reconstruction'


def register(template,route,record,author):
    tp,td=features(template)
    initial=record.get('matrix')
    rh,rw=route.shape[:2];th,tw=template.shape[:2]
    if initial:
        matrix=np.asarray(initial,np.float64)
        corners=np.array([[0,0],[tw,0],[0,th],[tw,th]],np.float64)@matrix[:,:2].T+matrix[:,2]
        x0,y0=np.maximum(0,np.floor(corners.min(axis=0)-35).astype(int))
        x1,y1=np.minimum([rw,rh],np.ceil(corners.max(axis=0)+35).astype(int))
    elif author=='凉哈皮':
        x0,y0,x1,y1=0,int(rh*.14),rw,int(rh*.42)
    else:
        x0,y0,x1,y1=0,0,int(rw*.45),int(rh*.55)
    rp,rd=features(route[y0:y1,x0:x1]);rp+=np.array([x0,y0],np.float32)
    pairs=cv2.BFMatcher().knnMatch(td,rd,k=2)
    good=[a for a,b in pairs if a.distance<.83*b.distance]
    # Repeated flat-room corners must not all vote for a single route feature.
    unique={}
    for m in sorted(good,key=lambda m:m.distance):
        key=tuple(np.rint(rp[m.trainIdx]/2).astype(int))
        if key not in unique:unique[key]=m
    good=list(unique.values())
    src=np.float32([tp[m.queryIdx] for m in good]);dst=np.float32([rp[m.trainIdx] for m in good])
    if initial:
        near=np.linalg.norm(src@matrix[:,:2].T+matrix[:,2]-dst,axis=1)<20
        src,dst=src[near],dst[near]
    if len(src)<4:raise RuntimeError(f'Not enough floor features: {len(src)}')
    mat,keep=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=3.5,maxIters=10000,confidence=.999)
    if mat is None:raise RuntimeError('Registration failed')
    keep=keep.ravel()>0
    # Floor artwork is axis aligned. Fit independent x/y scales to the verified
    # correspondences, allowing author resizing without rotating the template.
    for _ in range(3):
        mat=np.zeros((2,3),np.float64)
        for axis in (0,1):
            s,t=np.linalg.lstsq(np.c_[src[keep,axis],np.ones(keep.sum())],dst[keep,axis],rcond=None)[0]
            mat[axis,axis]=s;mat[axis,2]=t
        errors=np.linalg.norm(src@mat[:,:2].T+mat[:,2]-dst,axis=1)
        keep=errors<3.5
    if keep.sum()<7 or min(mat[0,0],mat[1,1])<.2 or abs(mat[0,0]/mat[1,1]-1)>.15:
        raise RuntimeError(f'Weak floor registration: {keep.sum()}, {mat.tolist()}')
    return mat,dict(inliers=int(keep.sum()),median_px=float(np.median(errors[keep])),
        p95_px=float(np.percentile(errors[keep],95)),span=np.ptp(src[keep],axis=0).tolist())


def calibrate(rows):
    result=[];errors=[]
    for row in rows:
        route=read(Path(row['source']),2400)
        best=row['ranking'][0];entry={k:row[k] for k in ('source','author','difficulty')}
        entry.update(number=best['number'],route_shape=route.shape[:2],floors=[])
        for f in best['floors']:
            template=read(Path(f['template']),850)
            try:
                matrix,quality=register(template,route,f,row['author'])
                entry['floors'].append(dict(template=f['template'],floor=f['floor'],
                    matrix=matrix.tolist(),shape=template.shape[:2],quality=quality))
            except Exception as e:
                errors.append(dict(author=row['author'],difficulty=row['difficulty'],number=best['number'],floor=f['floor'],error=str(e)))
        result.append(entry)
        print(row['author'],row['difficulty'],best['number'],[(f['floor'],f['quality']['inliers']) for f in entry['floors']],flush=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    (REPORT/'calibration.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (REPORT/'calibration_errors.json').write_text(json.dumps(errors,ensure_ascii=False,indent=2),encoding='utf-8')
    print('ERRORS',len(errors),json.dumps(errors,ensure_ascii=False))


def semantic_ink(route,author):
    """Legacy author-specific color rules, vectorized compact-label selection.

    Muted room/corridor fills and gray watermarks are not guide ink. Include
    purple connectors for both authors (new mode's cross-floor marks).
    """
    hue,sat,val=cv2.split(cv2.cvtColor(route,cv2.COLOR_BGR2HSV))
    if author=='凉哈皮':
        red=(((hue<=8)|(hue>=172))&(sat>=115)&(val>=115))
        yellow=((hue>=17)&(hue<=43)&(sat>=105)&(val>=190))
        green=((hue>=38)&(hue<=92)&(sat>=100)&(val>=115))
        blue=((hue>=88)&(hue<=130)&(sat>=105)&(val>=135))
        cyan=((hue>=78)&(hue<=108)&(sat>=145)&(val>=135))
        maxw,maxh,ratio=180,90,10
    else:
        red=(((hue<=10)|(hue>=170))&(sat>=175)&(val>=185))
        yellow=((hue>=17)&(hue<=43)&(((sat>=165)&(val>=195))|((sat>=75)&(val>=210))))
        green=((hue>=38)&(hue<=95)&(sat>=145)&(val>=135))
        cyan=((hue>=78)&(hue<=100)&(sat>=145)&(val>=135))
        blue=np.zeros(hue.shape,bool)
        maxw,maxh,ratio=220,120,11
    purple=((hue>=130)&(hue<=169)&(sat>=150)&(val>=120))
    colored=(red|yellow|green|blue|cyan|purple).astype(np.uint8)*255
    # Recover the antialias around colored lines without copying old geometry.
    neighbors=cv2.dilate(colored,np.ones((3,3),np.uint8))>0
    colored=((colored>0)|(neighbors&(sat>=90)&(val>=100))).astype(np.uint8)*255
    white_raw=((sat<65)&(val>175)).astype(np.uint8)*255
    count,labels,stats,_=cv2.connectedComponentsWithStats(white_raw,8)
    keep=np.zeros(count,np.uint8)
    for i in range(1,count):
        x,y,w,h,area=stats[i]
        if area>=20 and h>=8 and w<=maxw and h<=maxh and max(w,h)/max(1,min(w,h))<=ratio:keep[i]=255
    white=keep[labels]
    return cv2.bitwise_or(colored,white)


def structure_mask(template):
    bg=template[0,0].astype(np.int16)
    delta=np.max(np.abs(template.astype(np.int16)-bg),axis=2)
    return ((delta>12)&(template.max(axis=2)>45)).astype(np.uint8)*255


def write(path,image):
    path.parent.mkdir(parents=True,exist_ok=True)
    cv2.imencode('.png',image)[1].tofile(str(path))


def transfer(route,mask,template,matrix):
    h,w=template.shape[:2]
    alpha=cv2.warpAffine(mask,matrix,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    # Room names and mine-cart captions often sit just outside a wall. Keep a
    # modest label margin instead of cutting those glyphs at the corridor edge.
    support=cv2.dilate(structure_mask(template),np.ones((3,3),np.uint8),iterations=90)
    alpha[support==0]=0
    ink=route.copy();ink[mask==0]=0
    premul=cv2.warpAffine(ink,matrix,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    a=alpha.astype(np.float32)/255
    color=np.zeros_like(premul)
    visible=alpha>0
    color[visible]=np.clip(premul[visible].astype(np.float32)/a[visible,None],0,255).astype(np.uint8)
    output=np.rint(template.astype(np.float32)*(1-a[:,:,None])+color.astype(np.float32)*a[:,:,None]).astype(np.uint8)
    assert np.array_equal(output[~visible],template[~visible])
    overlay=np.dstack((color,alpha))
    return output,overlay


def overview(images,entry):
    gap=35;header=110;labels=65
    width=sum(im.shape[1] for im in images[:3])+gap*4
    height=header+labels+max(im.shape[0] for im in images[:3])+gap
    fourth=images[3]
    height+=labels+fourth.shape[0]+gap
    canvas=np.full((height,width,3),images[0][0,0],np.uint8)
    pil=Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(pil)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',38)
    draw.text((gap,22),f"磷光症 · {entry['difficulty']} {entry['number']} · {entry['author']} · 干净底图路线重建",font=font,fill='#dce3eb')
    x=gap;positions=[]
    for i,im in enumerate(images[:3]):
        draw.text((x,header),f'负{i+1}层',font=font,fill='#e6cd68');positions.append((x,header+labels,im));x+=im.shape[1]+gap
    y=header+labels+max(im.shape[0] for im in images[:3])+gap
    draw.text((gap,y),'负4层 · 来源未标注路线，保留干净底图',font=font,fill='#a9b2bb')
    positions.append((gap,y+labels,fourth))
    canvas=cv2.cvtColor(np.array(pil),cv2.COLOR_RGB2BGR)
    for x,y,im in positions:canvas[y:y+im.shape[0],x:x+im.shape[1]]=im
    return canvas


def author_overview(route,mask,record):
    """Keep inter-floor dashed links in their original meaningful sheet layout."""
    h,w=route.shape[:2]
    canvas=np.full_like(route,route[0,0])
    for f in record['floors'][:3]:
        template=read(Path(f['template_file']),100000)
        matrix=np.asarray(f['template_to_source_route_matrix'])
        warped=cv2.warpAffine(template,matrix,(w,h),flags=cv2.INTER_LINEAR)
        support=cv2.warpAffine(structure_mask(template),matrix,(w,h),flags=cv2.INTER_NEAREST)
        canvas[support>0]=warped[support>0]
    canvas[mask>0]=route[mask>0]
    return restore_header(canvas,route,record)


def restore_header(canvas,route,record):
    if record['author']=='凉哈皮':
        entry=next(f for f in record['floors'] if f['game_floor']==-1)
        top=max(0,int(entry['template_to_source_route_matrix'][1][2])-35)
        # The header contains a reference screenshot, not a route floor. Keep
        # that inset intact instead of leaving isolated extracted icon fragments.
        canvas[:top]=route[:top]
    pil=Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(pil)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',max(16,min(32,round(canvas.shape[1]*.022))))
    label=f"干净底图 {record['number']} · {record['difficulty']} · {record['author']}"
    bounds=draw.textbbox((18,15),label,font=font)
    draw.rectangle((bounds[0]-6,bounds[1]-5,bounds[2]+6,bounds[3]+5),fill='#17202a')
    draw.text((18,15),label,font=font,fill='#e6e9ee')
    return cv2.cvtColor(np.array(pil),cv2.COLOR_RGB2BGR)


def build(entries):
    outputs=[]
    for entry in entries:
        source=Path(entry['source']);route=read(source,100000)
        mask=semantic_ink(route,entry['author'])
        directory=DEST/entry['difficulty']/entry['author']/entry['number']
        floor_records=[];images=[]
        def game_floor(f):
            return f.get('game_floor', f['floor']-5)
        for f in sorted(entry['floors'],key=game_floor,reverse=True):
            template_path=Path(f['template']);template=read(template_path,100000)
            # Convert the calibrated reduced-image coordinates back to originals.
            th,tw=template.shape[:2];ch,cw=f['shape'];rh,rw=route.shape[:2];crh,crw=entry['route_shape']
            m=np.vstack((np.asarray(f['matrix']),[0,0,1]))
            matrix=(np.diag([rw/crw,rh/crh,1])@m@np.diag([cw/tw,ch/th,1]))[:2]
            rebuilt,overlay=transfer(route,mask,template,matrix)
            floor=-game_floor(f);output=directory/f'负{floor}层.png';layer=directory/f'负{floor}层_路线层.png'
            write(output,rebuilt);write(layer,overlay);images.append(rebuilt)
            floor_records.append(dict(game_floor=-floor,template_file=str(template_path),
                template_sha256=hashlib.sha256(template_path.read_bytes()).hexdigest(),
                output=str(output),overlay=str(layer),size=[tw,th],
                template_to_source_route_matrix=matrix.tolist(),quality=f['quality'],
                annotation_pixels=int(np.count_nonzero(overlay[:,:,3])),
                clean_pixels_unchanged=True))
        fourth_path=Path(entry.get('fourth_template', Path(entry['floors'][0]['template']).parent/'floor-1.png'))
        fourth=read(fourth_path,100000);images.append(fourth)
        write(directory/'负4层.png',fourth)
        write(directory/'负4层_路线层.png',np.zeros((*fourth.shape[:2],4),np.uint8))
        floor_records.append(dict(game_floor=-4,template_file=str(fourth_path),
            template_sha256=hashlib.sha256(fourth_path.read_bytes()).hexdigest(),
            output=str(directory/'负4层.png'),overlay=str(directory/'负4层_路线层.png'),
            size=[fourth.shape[1],fourth.shape[0]],clean_pixels_unchanged=True,
            status='source_has_no_route_annotation',annotation_pixels=0))
        combined=directory.parent/(entry['number']+'.png')
        tiled=directory.parent/(entry['number']+'_分层总览.png');write(tiled,overview(images,entry))
        record={k:entry[k] for k in ('source','author','difficulty','number')}
        record.update(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),floors=floor_records,overview=str(combined),floor_overview=str(tiled))
        write(combined,author_overview(route,mask,record))
        (directory/'重建记录.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
        outputs.append(record)
        print('BUILT',entry['difficulty'],entry['author'],entry['number'],flush=True)
        (REPORT/'rebuild_manifest.json').write_text(json.dumps(outputs,ensure_ascii=False,indent=2),encoding='utf-8')
    return outputs


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--build',action='store_true');parser.add_argument('--overview-only',action='store_true');args=parser.parse_args()
    if args.overview_only:
        records=json.loads((REPORT/'rebuild_manifest.json').read_text(encoding='utf-8'))
        for record in records:
            primary=Path(record['overview']);tiled=primary.with_stem(primary.stem+'_分层总览')
            if not record.get('floor_overview'):
                shutil.copy2(primary,tiled)
            record['floor_overview']=str(tiled)
            route=read(Path(record['source']),100000)
            write(primary,author_overview(route,semantic_ink(route,record['author']),record))
            (primary.parent/record['number']/'重建记录.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
            print('OVERVIEW',record['difficulty'],record['author'],record['number'],flush=True)
        (REPORT/'rebuild_manifest.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    elif args.build:
        build(json.loads((REPORT/'calibration.json').read_text(encoding='utf-8')))
    else:
        rows=json.loads((OUT/'matches.json').read_text(encoding='utf-8'))
        calibrate(rows)
