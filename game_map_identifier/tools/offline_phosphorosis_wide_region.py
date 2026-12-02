"""Offline-only adaptive gray-region experiment. Never imported by the app.

The production crop/segment pipeline is observed, not replaced on disk. Existing
wall-supported evidence supplies seeds, never a veto on wide gray structures.
Annotation polygons are evaluation-only and cannot influence segmentation.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import phosphorosis_preprocess as production
from src.phosphorosis_joint import JointMatcher
from src.phosphorosis_floor import read_floor_tabs
from src.utils import imread_unicode, imwrite_unicode

OUT = ROOT / 'reports/phosphorosis_adaptive_gray_offline_20261105/v6_keep_ui'
DEBUG = ROOT / 'assets/debug/semantic_cv_location/phosphorosis'
FIXTURES = ROOT / 'tests/fixtures/phosphorosis_observations'
POLYGON = [[713,860],[783,812],[856,760],[895,735],[932,735],[916,785],[850,850],[770,911],[715,941]]


def selected_components(mask, anchor, minimum=80):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    support = np.bincount(labels[anchor > 0].ravel(), minlength=count)
    good = (stats[:,cv2.CC_STAT_AREA] >= minimum) & (support >= 8)
    good[0] = False
    return good[labels].astype(np.uint8) * 255


def centers(values, k, maximum=10000):
    values = values[::max(1,len(values)//maximum)].astype(np.float32)
    cv2.setRNGSeed(20261105)
    _, labels, means = cv2.kmeans(values, min(k,len(values)), None,
        (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,.1),3,cv2.KMEANS_PP_CENTERS)
    return means, np.bincount(labels.ravel(),minlength=len(means))


def distance_to(values, means):
    return np.sqrt(np.min(np.sum((values[:,:,None,:]-means[None,None,:,:])**2,axis=3),axis=2))


@dataclass
class AdaptiveResult:
    crop_mask: np.ndarray
    strong: np.ndarray
    weak: np.ndarray
    weighted: np.ndarray
    seed: np.ndarray
    background: np.ndarray
    info: dict


def adaptive_gray(image, raw_corridor, room, old_corridor, use_grabcut=True):
    started=time.perf_counter()
    zeros=np.zeros(image.shape[:2],np.uint8)
    lab=cv2.cvtColor(cv2.medianBlur(image,3),cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    seed=cv2.erode(old_corridor,np.ones((7,7),np.uint8))
    seed=selected_components(seed,seed,120)
    # Stable interiors only; remove peripheral thin islands and icon fragments.
    seed[(room>0)|(raw_corridor==0)]=0
    if cv2.countNonZero(seed)<120:
        return AdaptiveResult(room.copy(),zeros,zeros,zeros,seed,zeros,
            dict(status='no_reliable_gray_seed',elapsed_ms=(time.perf_counter()-started)*1000))
    fg_values=lab[seed>0]
    lo,hi=np.percentile(fg_values[:,0],[15,90])
    fg_values=fg_values[(fg_values[:,0]>=lo)&(fg_values[:,0]<=hi)]
    fg_means,fg_counts=centers(fg_values,2)
    # The old wall test can retain a second, dark background mode near rooms.
    # Do not teach that mode as gray foreground. This is a relative same-frame
    # comparison, not an absolute brightness cutoff shared across screenshots.
    fg_means=fg_means[fg_means[:,0]>=fg_means[:,0].max()-14.]
    fg_values=fg_values[np.min(np.linalg.norm(fg_values[:,None,:]-fg_means[None,:,:],axis=2),axis=1)<18.]
    # Learn background colors away from established structure. No outer-border
    # pixel is forced to background: visible maps may touch the ROI boundary.
    occupied=cv2.dilate(room|old_corridor,np.ones((41,41),np.uint8))
    bg_valid=(occupied==0)&(hsv[:,:,0]>=85)&(hsv[:,:,0]<=140)&(hsv[:,:,2]>15)
    bg_valid &= lab[:,:,0] < np.percentile(fg_values[:,0],20)-8
    if np.count_nonzero(bg_valid)<100:
        return AdaptiveResult(room|old_corridor,old_corridor,zeros,old_corridor,seed,zeros,
            dict(status='no_separable_background',elapsed_ms=(time.perf_counter()-started)*1000))
    bg_means,bg_counts=centers(lab[bg_valid],3)
    df=distance_to(lab,fg_means)
    db=distance_to(lab,bg_means)
    separation=float(np.min(np.linalg.norm(fg_means[:,None]-bg_means[None,:],axis=2)))
    # Relative per-frame color competition; thresholds are not fixed HSV bounds.
    possible=(raw_corridor>0)&(df <= db*1.12)&(df < max(14.,separation*.85))
    # Dim portions can share chromatic appearance with clear gray corridors even
    # when their luminance differs. Learn this cue from the same frame as well.
    chroma=np.stack((hsv[:,:,0]*.8,hsv[:,:,1]*.3),axis=2).astype(np.float32)
    bright_seed=(seed>0)&(df<12.)
    fg_chroma,_=centers(chroma[bright_seed],2)
    bg_chroma,_=centers(chroma[bg_valid],3)
    cf=distance_to(chroma,fg_chroma);cb=distance_to(chroma,bg_chroma)
    chroma_separation=float(np.min(np.linalg.norm(fg_chroma[:,None]-bg_chroma[None,:],axis=2)))
    dim_support=(cf < cb*.8)&(cf < max(3.,chroma_separation*.7))&(lab[:,:,0]<fg_means[:,0].min())
    possible |= (raw_corridor>0)&dim_support
    core=(raw_corridor>0)&(df < db*.62)
    seed &= core.astype(np.uint8)*255
    possible |= seed>0
    possible=cv2.morphologyEx(possible.astype(np.uint8)*255,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    possible &= raw_corridor
    # A real gray area can meet a room, with no uninterrupted path to a narrow
    # corridor. Room adjacency is weak support, never a definite foreground seed.
    anchor=seed | (possible & cv2.dilate(room,np.ones((9,9),np.uint8)))
    possible=selected_components(possible,anchor,120)
    certain_bg=((db < df*.55)&(room==0)).astype(np.uint8)*255
    segmented=possible.copy()
    gc_ms=0.
    if use_grabcut and cv2.countNonZero(seed)>100 and cv2.countNonZero(certain_bg)>100:
        # GrabCut sees rooms as foreground too, but rooms never become corridors.
        gc=np.full(image.shape[:2],cv2.GC_PR_BGD,np.uint8)
        gc[(possible|room)>0]=cv2.GC_PR_FGD
        gc[certain_bg>0]=cv2.GC_BGD
        gc[(raw_corridor==0)&(room==0)]=cv2.GC_BGD
        gc[seed>0]=cv2.GC_FGD
        gc[cv2.erode(room,np.ones((5,5),np.uint8))>0]=cv2.GC_FGD
        t=time.perf_counter()
        cv2.setRNGSeed(20261105)
        cv2.grabCut(image,gc,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),2,cv2.GC_INIT_WITH_MASK)
        gc_ms=(time.perf_counter()-t)*1000
        segmented=np.isin(gc,[cv2.GC_FGD,cv2.GC_PR_FGD]).astype(np.uint8)*255
        segmented &= raw_corridor
        segmented=selected_components(segmented,anchor,120)
    # Crop keeps bounded, seed-connected uncertain color support. Matching uses
    # lower weights for wide/blurred additions and no fabricated wall edges.
    keep=possible|segmented
    strong=old_corridor & segmented
    weak=keep & cv2.bitwise_not(strong)
    weighted=strong.copy()
    weighted[weak>0]=64
    return AdaptiveResult(room|keep,strong,weak,weighted,seed,certain_bg,
        dict(status='ok',foreground_centers=fg_means.tolist(),background_centers=bg_means.tolist(),
             color_separation=separation,chroma_separation=chroma_separation,seed_pixels=cv2.countNonZero(seed),
             strong_pixels=cv2.countNonZero(strong),weak_pixels=cv2.countNonZero(weak),
             grabcut_ms=gc_ms,elapsed_ms=(time.perf_counter()-started)*1000))


def extract(image,scale=1.):
    captured={}
    original=production.reject_corridor_fog
    def observe(im,corridor,room,rendering):
        old=original(im,corridor,room,rendering)
        captured.update(image=im.copy(),raw=corridor.copy(),room=room.copy(),old=old.copy())
        return old
    production.reject_corridor_fog=observe
    try:
        result=production.GamePreprocessor(ROOT).process(image,scale,scale/1.49)
    finally:
        production.reject_corridor_fog=original
    return captured,result


def extend_context(roi,captured,baseline,scale):
    """Recover RGB context before committing to a strong-only tight crop.

    Use the original ROI and the same broad HSV candidate range. Existing room,
    and icon/UI exclusions are retained in their exact coordinates. Recompute
    permissive color candidates from RGB: prior unknown/fog decisions must not
    irreversibly remove dim wide gray regions before this experiment sees them.
    """
    norm=roi if scale==1 else cv2.resize(roi,(round(roi.shape[1]/scale),round(roi.shape[0]/scale)))
    rx,ry,rw,rh=baseline.details['reference_crop']
    x0,y0=max(0,rx-96),max(0,ry-96)
    x1,y1=min(norm.shape[1],rx+rw+96),min(norm.shape[0],ry+rh+96)
    image=norm[y0:y1,x0:x1].copy()
    raw=cv2.inRange(cv2.cvtColor(image,cv2.COLOR_BGR2HSV),(94,8,50),(132,130,215))
    processor=production.GamePreprocessor(ROOT)
    # Keep the entire existing static UI exclusion, including bottom 14%, per
    # the user's explicit instruction. Excluded pixels are not missing-map errors.
    static=processor.static_mask(norm.shape,processor.config)
    excluded=static | processor.segmenter.build_icon_ignore_mask(norm,processor.config)
    raw[excluded[y0:y1,x0:x1]>0]=0
    room=np.zeros(image.shape[:2],np.uint8);old=room.copy()
    original=np.s_[ry-y0:ry-y0+rh,rx-x0:rx-x0+rw]
    room[original]=captured['room'];old[original]=captured['old']
    # Semantic icon-hole filling in the inherited pipeline can put a few pixels
    # back inside static exclusions. Apply UI exclusions as a final hard mask to
    # every semantic class, not just the newly reconstructed gray candidates.
    room[static[y0:y1,x0:x1]>0]=0
    old[static[y0:y1,x0:x1]>0]=0
    raw[room>0]=0
    return dict(image=image,raw=raw,room=room,old=old),[x0,y0,x1-x0,y1-y0]


def to_roi(mask, bounds, shape, scale):
    rx,ry,rw,rh=bounds
    x0,y0=round(rx*scale),round(ry*scale)
    x1,y1=min(shape[1],round((rx+rw)*scale)),min(shape[0],round((ry+rh)*scale))
    result=np.zeros(shape[:2],np.uint8)
    result[y0:y1,x0:x1]=cv2.resize(mask,(x1-x0,y1-y0),interpolation=cv2.INTER_NEAREST)
    return result


class FixedObservation:
    def __init__(self,observation):self.observation=observation
    def process(self,*args,**kwargs):return self.observation


def draw_review(name,roi,old,old_room,room,strong,weak,crop_mask,old_bounds,new_bounds,folder):
    # Review display uses the union of both crop rectangles, with context margin.
    x,y,w,h=cv2.boundingRect(crop_mask|old|room)
    x0,y0=max(0,x-25),max(0,y-25)
    x1,y1=min(roi.shape[1],x+w+25),min(roi.shape[0],y+h+25)
    view=np.s_[y0:y1,x0:x1]
    original=roi.copy()
    for box,color in ((old_bounds,(80,220,255)),(new_bounds,(220,225,70))):
        bx,by,bw,bh=box
        cv2.rectangle(original,(bx,by),(bx+bw-1,by+bh-1),color,2)
    before=roi.copy();before[(old|old_room)==0]=0
    after=roi.copy();after[crop_mask==0]=0
    semantic=np.zeros_like(roi)
    semantic[room>0]=(90,150,225)
    semantic[strong>0]=(120,210,90)
    semantic[weak>0]=(235,180,80)
    labels=['原图 · 黄框旧裁剪 / 青框新裁剪','现行掩膜','离线方案：裁剪保留区域','橙：房间  绿：可靠通道  蓝：弱证据']
    images=[original[view],before[view],after[view],semantic[view]]
    pw=520;ph=round(images[0].shape[0]*pw/images[0].shape[1])
    sheet=Image.new('RGB',(pw*2,ph*2+150),'#111923')
    draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    for i,(title,img) in enumerate(zip(labels,images)):
        ox=i%2*pw;oy=i//2*(ph+45)+35
        draw.text((ox+12,oy+9),title,font=font,fill='#dce7f3')
        sheet.paste(Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)).resize((pw,ph),Image.Resampling.LANCZOS),(ox,oy+38))
    draw.text((12,6),name,font=font,fill='white')
    draw.text((12,ph*2+125),'离线实验；弱证据仅低权重参与匹配，其边缘不当作墙线。',font=font,fill='#aabed1')
    sheet.save(folder/'comparison.png')


def run_case(name,path,engine,*,scale=1.,expected=None,negative=False,grabcut=True,synthetic=None):
    folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
    raw=imread_unicode(path) if synthetic is None else synthetic
    roi=raw.copy()
    if scale!=1:roi=cv2.resize(roi,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    reading=read_floor_tabs(roi)
    x,y,w,h=reading.excluded_rect;roi[y:y+h,x:x+w]=0
    t=time.perf_counter()
    captured,baseline=extract(roi,scale)
    captured_ms=(time.perf_counter()-t)*1000
    captured,reference=extend_context(roi,captured,baseline,scale)
    experiment=adaptive_gray(captured['image'],captured['raw'],captured['room'],captured['old'],grabcut)
    full=lambda a:to_roi(a,reference,roi.shape,scale)
    room,strong,weak,crop_mask=[full(a) for a in (captured['room'],experiment.strong,experiment.weak,experiment.crop_mask)]
    old=np.zeros(roi.shape[:2],np.uint8);old_room=old.copy()
    ox,oy,ow,oh=baseline.bounds
    old[oy:oy+oh,ox:ox+ow]=baseline.corridor
    old_room[oy:oy+oh,ox:ox+ow]=baseline.room
    weighted=full(experiment.weighted)
    bounds=cv2.boundingRect(crop_mask)
    bx,by,bw,bh=bounds
    if not bw or not bh:bounds=(0,0,roi.shape[1],roi.shape[0]);bx,by,bw,bh=bounds
    area=np.s_[by:by+bh,bx:bx+bw]
    # Only strong-mask boundaries supported by actual image gradients are walls.
    actual_edges=cv2.dilate(cv2.Canny(cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY),35,85),np.ones((3,3),np.uint8))
    edges=(cv2.Canny(room,60,120)|cv2.Canny(strong,60,120)) & actual_edges
    observation=production.GameObservation(room[area],weighted[area],edges[area],bounds,
        dict(pipeline='offline_adaptive_gray_v6_keep_ui',**experiment.info))
    engine.game_preprocessor=FixedObservation(observation)
    result=engine.match(roi,floor_hint=reading.game_floor,canvas_scale=scale,game_view=True)
    # Reuse the exact production baseline masks for controlled scoring comparison.
    engine.game_preprocessor=FixedObservation(baseline)
    baseline_result=engine.match(roi,floor_hint=reading.game_floor,canvas_scale=scale,game_view=True)
    ranked=lambda r:[dict(map_id=c.template.map_id,floor=c.template.game_floor,score=c.score,tx=c.tx,ty=c.ty) for c in r.candidates[:3]]
    record=dict(name=name,path=str(path) if path else 'synthetic',scale=scale,negative=negative,expected=expected,
        sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None,
        source_shape=list(raw.shape),old_bounds=list(baseline.bounds),new_bounds=list(bounds),
        old_corridor_pixels=cv2.countNonZero(old),new_strong_pixels=cv2.countNonZero(strong),new_weak_pixels=cv2.countNonZero(weak),
        preprocessing_base_ms=captured_ms,adaptive=experiment.info,old_reason=baseline_result.reason,new_reason=result.reason,
        old_candidates=ranked(baseline_result),new_candidates=ranked(result),floor_reading=reading.game_floor)
    if '230910' in name:
        polygon=np.rint(np.array(POLYGON)*scale).astype(np.int32)
        selected=np.zeros(roi.shape[:2],np.uint8);cv2.fillPoly(selected,[polygon],255)
        region=selected>0
        record['wide_interior_sample']={key:float(np.mean(mask[region]>0)) for key,mask in [('old',old),('new',strong|weak)]}
        record['wide_interior_sample']['pixels']=int(region.sum())
    for label,mask in [('crop_mask',crop_mask),('strong_corridor',strong),('weak_corridor',weak),('room_mask',room),('old_corridor',old),('seeds',full(experiment.seed)),('background_seeds',full(experiment.background))]:
        imwrite_unicode(folder/f'{label}.png',mask)
    masked=roi.copy();masked[crop_mask==0]=0
    imwrite_unicode(folder/'new_cropped_roi.png',roi[area])
    imwrite_unicode(folder/'new_masked_roi.png',masked[area])
    draw_review(name,roi,old,old_room,room,strong,weak,crop_mask,baseline.bounds,bounds,folder)
    (folder/'result.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in record.items() if k in ('name','old_bounds','new_bounds','new_candidates','new_reason','wide_interior_sample','adaptive')},ensure_ascii=False),flush=True)
    return record


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--suite',choices=['primary','extended'],default='primary');parser.add_argument('--no-grabcut',action='store_true')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    source_files=[ROOT/'src/phosphorosis_preprocess.py',ROOT/'src/phosphorosis_joint.py',ROOT/'src/phosphorosis_runtime.py',ROOT.parent/'game_map_localizer/config.yaml']
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    cv2.setNumThreads(4)
    engine=JointMatcher(ROOT,'nightmare');rows=[]
    cases=[('230910_development',DEBUG/'20261105_230910_124140_nightmare_43ce9b/input_roi.png',None,False),
           ('nightmare12_b1',FIXTURES/'nightmare12_b1.png',{'map_id':'12','floor':-1,'pose':[236.38,316.56]},False),
           ('nightmare12_b2',FIXTURES/'nightmare12_b2.png',{'map_id':'12','floor':-2,'pose':[-5.4,74.63]},False),
           ('entry_only',FIXTURES/'entrance_unknown_b1.png',None,False)]
    if args.suite=='extended':
        for path in sorted(DEBUG.glob('20261105_2309*/input_roi.png')):
            if '230910' not in str(path):cases.append((path.parent.name,path,None,False))
        for prefix in ('20261105_212602','20261105_212607','20261105_212609','20261105_212614'):
            path=next(DEBUG.glob(prefix+'*/input_roi.png'));cases.append((path.parent.name,path,None,True))
    for name,path,expected,negative in cases:
        rows.append(run_case(name,path,engine,expected=expected,negative=negative,grabcut=not args.no_grabcut))
    gradient=np.linspace(43,74,1474,dtype=np.uint8)[None,:].repeat(1332,axis=0)
    gradient=np.stack((gradient,(gradient*.85).astype(np.uint8),(gradient*.72).astype(np.uint8)),axis=2)
    for name,im in [('gradient',gradient),('flat_background',np.full((1332,1474,3),(65,52,41),np.uint8))]:
        rows.append(run_case(name,None,engine,negative=True,grabcut=not args.no_grabcut,synthetic=im))
    assert hashes=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},'Production files changed'
    (OUT/f'report_{args.suite}.json').write_text(json.dumps(dict(production_hashes=hashes,production_unchanged=True,yolo_used=False,grabcut=not args.no_grabcut,cases=rows),ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
