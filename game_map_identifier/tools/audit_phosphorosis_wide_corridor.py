"""Read-only runtime-stage audit of the user's 23:09 entrance sample."""
from pathlib import Path
import sys
import json
import hashlib
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import phosphorosis_preprocess as prep
from src.utils import imread_unicode, imwrite_unicode


def main():
    source = ROOT / 'assets/debug/semantic_cv_location/phosphorosis/20261105_230910_124140_nightmare_43ce9b'
    output = ROOT / 'reports/phosphorosis_wide_corridor_audit_20261105'
    output.mkdir(parents=True, exist_ok=True)
    roi = imread_unicode(source / 'input_roi.png')
    metadata = json.loads((source / 'result.json').read_text(encoding='utf-8'))
    x,y,w,h = metadata['floor_detection']['excluded_rect']
    working = roi.copy()
    working[y:y+h,x:x+w] = 0
    snapshots = {}

    def trace(frame, event, arg):
        if frame.f_code is prep.reject_corridor_fog.__code__ and event == 'return':
            for key in ('image','corridor','room','width','dist','wide','narrow','distance','paired','cleaned'):
                value = frame.f_locals[key]
                snapshots[key] = value.copy() if isinstance(value,np.ndarray) else value
        return trace

    previous_trace = sys.gettrace()
    sys.settrace(trace)
    try:
        result = prep.GamePreprocessor(ROOT).process(working,1.,1/1.49)
    finally:
        sys.settrace(previous_trace)
    bx,by,bw,bh = result.bounds
    crop = working[by:by+bh,bx:bx+bw]
    masked = crop.copy()
    masked[(result.room|result.corridor)==0]=0
    checks = dict(bounds=list(result.bounds)==metadata['preprocess']['match_bounds'],
                  cropped_roi=np.array_equal(crop,imread_unicode(source/'cropped_roi.png')),
                  masked_roi=np.array_equal(masked,imread_unicode(source/'masked_roi.png')),
                  corridor_mask=np.array_equal(result.corridor,cv2.imdecode(np.fromfile(source/'corridor_mask.png',np.uint8),0)))
    assert all(checks.values()), checks
    rx,ry,rw,rh = result.details['reference_crop']

    def full(mask):
        canvas=np.zeros(roi.shape[:2],np.uint8)
        canvas[ry:ry+rh,rx:rx+rw]=mask
        return canvas

    before=full(snapshots['corridor'])
    after=full(snapshots['cleaned'])
    room=full(snapshots['room'])
    polygon=np.array([[713,860],[783,812],[856,760],[895,735],[932,735],[916,785],[850,850],[770,911],[715,941]],np.int32)
    audit_region=np.zeros(roi.shape[:2],np.uint8)
    cv2.fillPoly(audit_region,[polygon],255)
    region=audit_region>0
    counts={name:int(np.count_nonzero(full(snapshots[key])[region])) for name,key in
            (('before_fog_filter','corridor'),('wide_rejection','wide'),('narrow_path','narrow'),('opposing_wall_rescue','paired'),('after_fog_filter','cleaned'))}
    counts['region_pixels']=int(region.sum())
    hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
    points=[]
    for px,py in ((745,880),(800,840),(860,785),(913,744)):
        iy,ix=py-ry,px-rx
        points.append(dict(roi_xy=[px,py],hsv=hsv[py,px].tolist(),before=int(before[py,px]),after=int(after[py,px]),
                           wide=int(snapshots['wide'][iy,ix]),distance_inside_candidate=float(snapshots['dist'][iy,ix]),
                           opposing_wall_rescue=int(snapshots['paired'][iy,ix])))
    # Counterfactual bypass is isolated to this process and never edits runtime code.
    original=prep.reject_corridor_fog
    prep.reject_corridor_fog=lambda image,corridor,room,scale:corridor
    try:
        bypass=prep.GamePreprocessor(ROOT).process(working,1.,1/1.49)
    finally:
        prep.reject_corridor_fog=original
    report=dict(source=str(source),source_sha256=hashlib.sha256((source/'input_roi.png').read_bytes()).hexdigest(),
                exact_runtime_reproduction=checks,preprocess=result.details,match_bounds=list(result.bounds),
                nominal_corridor_width=snapshots['width'],wide_distance_threshold=snapshots['width']*.7,
                rescue_pair_width_range=[snapshots['width']*.6,snapshots['width']*1.25],
                inspection_polygon=polygon.tolist(),inspection_note='Diagnostic inner-region selection only; not a full ground-truth annotation and never fed to matching.',
                region_counts=counts,sample_points=points,bypass_filter_bounds=list(bypass.bounds),production_modified=False)
    (output/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    # Same fixed inspection window for all panels; not an additional matcher crop.
    vx,vy,vw,vh=530,610,480,390
    view=np.s_[vy:vy+vh,vx:vx+vw]
    original_view=roi[view].copy()
    cv2.rectangle(original_view,(bx-vx,by-vy),(bx+bw-vx-1,by+bh-vy-1),(80,240,255),2)
    stage_before=roi.copy();stage_before[(before|room)==0]=0
    stage_after=roi.copy();stage_after[(after|room)==0]=0
    removed=roi.copy()
    rejected=(before>0)&(after==0)
    removed[rejected]=(removed[rejected]*.4+np.array([80,70,245])*.6).astype(np.uint8)
    images=[original_view,stage_before[view],stage_after[view],removed[view]]
    labels=['原始ROI局部 · 黄框为实际最终裁剪','进入新增去雾函数前 · 灰色区域仍在',
            '新增去雾函数后 · 大片灰色区域消失','红色：该去雾函数实际删除的候选']
    sheet=Image.new('RGB',(vw*2,vh*2+150),'#111923')
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    for i,(label,img) in enumerate(zip(labels,images)):
        ox=(i%2)*vw;oy=(i//2)*(vh+50)
        draw.text((ox+12,oy+13),label,font=font,fill='#e1ebf5')
        sheet.paste(Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)),(ox,oy+45))
    draw.text((12,vh*2+110),'同一位置、原尺寸对照；仅离线核查，未修改程序算法。',font=font,fill='#b9c8d8')
    sheet.save(output/'stage_comparison.png')
    for name,img in (('before_corridor',before),('after_corridor',after),('inspection_region',audit_region)):
        imwrite_unicode(output/f'{name}.png',img)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
