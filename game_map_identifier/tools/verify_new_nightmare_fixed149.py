"""Offline fixed 1.490 replay against newly numbered clean templates."""
from pathlib import Path
from datetime import datetime
import sys,json,hashlib,copy,time,shutil,re
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent))
from game_map_localizer.localize_frame import localize_image
from game_map_localizer.src.template_preprocessor import preprocess_template
from game_map_localizer.src.utils import load_yaml,imread_unicode,imwrite_unicode
LOCAL=ROOT.parent/'game_map_localizer'
DEST=Path('C:/Users/LD/Desktop/厄运之女/噩梦重建成果')
DEBUG=ROOT/'assets/debug/semantic_cv_location'
SCALE=1.490
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def select(run):
    mapping=[r for r in read(DEST/'编号对应表.json') if r['status']=='main']
    groups={};missing=[];audit=[];chosen=[]
    for r in mapping:
        for f in r['floors']:
            mid=f"nightmare_{r['program_id']}_{f['floor']}"
            ds=sorted(p for p in DEBUG.glob('*_'+mid) if (p/'input_roi.png').is_file() and (p/'config_runtime.json').is_file())
            if not ds:missing.append(mid);continue
            # Time-stratified sampling plus recent frames, before any matching.
            idx=sorted(set(np.linspace(0,len(ds)-1,min(24,len(ds))).astype(int).tolist()+list(range(max(0,len(ds)-8),len(ds)))))
            pool=[]
            for i in idx:
                p=ds[i];im=imread_unicode(p/'input_roi.png')
                if im.shape[:2]!=(1332,1474):
                    audit.append(dict(sample=str(p),excluded='nonreference_roi_size',size=list(im.shape[1::-1])));continue
                info=read(p/'scale_result.json') if (p/'scale_result.json').exists() else {}
                screen=info.get('scale_runtime',{}).get('screen_size')
                if screen and screen!=[2560,1440] and not info.get('scale_runtime',{}).get('reference_roi_normalization'):
                    audit.append(dict(sample=str(p),excluded='unverified_reference_resolution',screen=screen));continue
                small=cv2.resize(im,(368,333));hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
                h,s,v=cv2.split(hsv)
                mask=(((h>=95)&(h<=128)&(s>=10)&(s<=92)&(v>=72)&(v<=215))|((h>=6)&(h<=28)&(s>=40)&(s<=230)&(v>=45)&(v<=190))).astype(np.uint8)
                mask[:44,261:]=0;mask[286:]=0
                area=int(mask.sum());sig=cv2.resize(mask,(92,83),interpolation=cv2.INTER_NEAREST)>0
                pool.append(dict(sample=str(p),area=area,signature=sig,index=i))
            if not pool:missing.append(mid);continue
            target=5 if mid=='nightmare_10_1st' else (3 if f['floor']=='b1' else 1)
            order=sorted(pool,key=lambda x:-x['area']);picks=[order[0]]
            # Include a latest frame for priority floors, even when it is sparse.
            if target>1 and pool[-1]['sample']!=picks[0]['sample']:picks.append(pool[-1])
            for c in order:
                if len(picks)>=target:break
                if any(c['sample']==x['sample'] for x in picks):continue
                if all(np.count_nonzero(c['signature']&x['signature'])/max(1,np.count_nonzero(c['signature']|x['signature']))<.88 for x in picks):picks.append(c)
            for n,c in enumerate(picks):
                chosen.append(dict(map_id=mid,number=r['program_id'],floor=f['floor'],sample=c['sample'],screening_area=c['area'],rank=n,
                    template=str(Path(r['output'])/Path(f['source']).name),population=len(ds),screened=len(pool)))
            print('SELECT',mid,len(picks),len(ds),flush=True)
    write(run/'selection.json',dict(method='time-stratified up to24 plus latest8; visible structure area, diversity, latest priority sample; no match-result-based selection',samples=chosen,missing=missing,exclusions=audit))
    return chosen

def replay(run,chosen):
    base=load_yaml(LOCAL/'config.yaml');results=[];templates={}
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
    for i,item in enumerate(chosen):
        mid=item['map_id'];sample=Path(item['sample']);out=run/mid/f"sample_{item['rank']+1}";out.mkdir(parents=True,exist_ok=True)
        cfg=read(sample/'config_runtime.json')
        cfg.update(fixed_scale=SCALE,per_layout_scale_path='',adaptive_scale_refine_enabled=False,adaptive_scale_wide_fallback_enabled=False,
            roi_to_template_affine_runtime_enabled=False,temporal_alignment_enabled=False,pre_match_search_windows_enabled=False,
            enable_particle_filter=False,save_debug_images=False,save_full_debug_images=False,output_dir=str(out),output_dir_direct=True,
            processed_template_dir=str(run/'processed'),map_roi=None,top_k=8,candidate_pool_size=48,candidate_border_padding=256)
        for k in list(cfg):
            if k.startswith(('allowed_player','roi_to_template_affine')):cfg.pop(k,None)
        if item.get('extra_ignore_rois'):
            cfg['static_ignore_rois']=cfg.get('static_ignore_rois',[])+item['extra_ignore_rois']
        if mid not in templates:
            path=run/'templates'/(mid+'.png');path.parent.mkdir(exist_ok=True);shutil.copy2(item['template'],path)
            templates[mid]=preprocess_template(path,copy.deepcopy(base),None)
        template=templates[mid];roi=imread_unicode(sample/'input_roi.png');capture={}
        def observation(seg,bbox):capture.update(seg=seg,bbox=bbox)
        start=time.perf_counter()
        try:
            result=localize_image(str(LOCAL/'config.yaml'),str(sample/'input_roi.png'),mid,config_data=cfg,image_data=roi,
                template_data=template,observation_callback=observation,write_result=False,emit_console=False,detect_players=False)
            write(out/'raw_localizer_result.json',result)
            if result.get('best_scale') is None or result.get('best_position') is None:
                raise RuntimeError('Localizer returned no alignment; see raw_localizer_result.json')
            assert abs(result['best_scale']-SCALE)<1e-6 and result['mapping_mode']=='scale'
            ox,oy,ow,oh=result['observation_bbox'];bx,by=result['best_position'];cx,cy=template.crop_offset
            matrix=np.array([[SCALE,0,bx+cx-SCALE*ox],[0,SCALE,by+cy-SCALE*oy]],np.float32)
            inv=cv2.invertAffineTransform(matrix)
            clean=imread_unicode(Path(item['template']))
            # Template edge is in processed coordinates, hence use crop-relative mapping.
            proc_matrix=matrix.copy();proc_matrix[:,2]-=np.array([cx,cy])
            edge=cv2.warpAffine(template.edge_mask,cv2.invertAffineTransform(proc_matrix),(1474,1332),flags=cv2.INTER_NEAREST)
            seg=capture['seg'];obsedge=np.zeros(roi.shape[:2],np.uint8);obsmask=np.zeros_like(obsedge)
            obsedge[oy:oy+oh,ox:ox+ow]=seg.edge_mask;obsmask[oy:oy+oh,ox:ox+ow]=seg.map_mask
            support=cv2.dilate(obsmask,np.ones((11,11),np.uint8))>0
            visible=(edge>0)&support
            overlay=roi.copy();overlay[visible]=(40,230,245)
            ghost=cv2.warpAffine(clean,inv,(1474,1332));ghostview=cv2.addWeighted(roi,.65,ghost,.35,0)
            dist=cv2.distanceTransform((edge==0).astype(np.uint8),cv2.DIST_L2,3)
            values=dist[obsedge>0]
            metrics=dict(observed_edge_pixels=len(values),median_edge_distance_roi_px=float(np.median(values)) if len(values) else None,
                p90_edge_distance_roi_px=float(np.percentile(values,90)) if len(values) else None,
                within_3px=float(np.mean(values<=3)) if len(values) else None,
                note='Nearest edge diagnostic on matching evidence; not independent point-pair accuracy.')
            imwrite_unicode(out/'roi.png',roi);imwrite_unicode(out/'overlay.png',overlay);imwrite_unicode(out/'ghost.png',ghostview)
            imwrite_unicode(out/'observation_mask.png',obsmask);imwrite_unicode(out/'observation_edge.png',obsedge);imwrite_unicode(out/'template_edge_aligned.png',edge)
            imwrite_unicode(out/'cropped_roi.png',roi[oy:oy+oh,ox:ox+ow])
            # Inspect an observed crop in original ROI units, not resized-to-fit geometry.
            region=overlay[oy:oy+oh,ox:ox+ow];imwrite_unicode(out/'overlay_crop.png',region)
            side=Image.new('RGB',(1600,860),'#18222c');draw=ImageDraw.Draw(side)
            title=f"{mid} | 固定 Scale 1.490 | 仅拟合位移 | 样本 {item['rank']+1}"
            draw.text((15,10),title,font=font,fill='white')
            for j,(label,img) in enumerate([('原始 ROI（实际匹配裁剪）',roi[oy:oy+oh,ox:ox+ow]),('黄色：新底图边缘叠加',region)]):
                draw.text((j*800+15,50),label,font=font,fill='#b7d8ce');pic=Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB));pic.thumbnail((780,760));side.paste(pic,(j*800+(800-pic.width)//2,90+(760-pic.height)//2))
            side.save(out/'comparison.jpg',quality=95)
            record=dict(**item,scale=SCALE,roi_to_new_template=matrix.tolist(),metrics=metrics,
                score=result['top_k_candidates'][0]['score'],result=result,elapsed_seconds=time.perf_counter()-start,
                roi_sha256=sha(sample/'input_roi.png'),template_sha256=sha(item['template']),output=str(out))
            write(out/'result.json',record);results.append(record)
            print('REPLAY',i+1,len(chosen),mid,item['rank']+1,round(record['score'],3),metrics,flush=True)
        except Exception as exc:
            record=dict(**item,error=repr(exc),output=str(out));results.append(record);write(out/'error.json',record)
            print('ERROR',mid,repr(exc),flush=True)
        write(run/'results.json',results)

if __name__=='__main__':
    state=ROOT/'reports/misfortune_new_templates_20261108/fixed149_run_path.txt'
    if '--resume' in sys.argv:run=Path(state.read_text(encoding='utf-8'));chosen=read(run/'selection.json')['samples']
    else:
        run=Path('D:/IVH/offline_runs')/('nightmare_fixed149_roi_'+datetime.now().strftime('%Y%m%d_%H%M%S'));run.mkdir(parents=True)
        state.write_text(str(run),encoding='utf-8')
        paths=[ROOT/'config/nightmare_per_layout_semantic_cv_scales.json',ROOT/'config/nightmare_confirmed_semantic_cv_scales.json',LOCAL/'config.yaml']
        write(run/'runtime_hashes_before.json',{str(p):sha(p) for p in paths})
        chosen=select(run)
    if '--select-only' not in sys.argv:replay(run,chosen[:2] if '--pilot' in sys.argv else chosen)
    assert all(sha(p)==v for p,v in read(run/'runtime_hashes_before.json').items())
    print('RUN',run,flush=True)
