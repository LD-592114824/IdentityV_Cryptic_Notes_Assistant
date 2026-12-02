"""Offline structural point pairs -> affine fits for the approved 14-27 rebuilds.

Reuse existing high-resolution HTML inspector; never write runtime config.
Initial render placements locate the correct floor only. Target observations are
obtained by local normalized-image patch matching, not by transforming source
points and declaring those synthetic values calibration observations.
"""
from pathlib import Path
import sys, json, argparse, hashlib
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import imread_unicode, imwrite_unicode
from build_rebuilt_route_point_pair_affine_reviews import draw_selected_pairs, point_spread, structure_bbox
from universal_route_affine_calibrator import write_high_resolution_review

OUTPUT = ROOT / 'assets/debug/nightmare14_27_improved_point_pair_affines'
INPUTS = [Path(r'C:\Users\LD\Desktop\重建路线图_14-21_结构配准改进'),
          Path(r'C:\Users\LD\Desktop\9.30噩梦更新\重建路线图_22-27_结构配准改进')]
VERSIONS = {'lianghapi':'凉哈皮','zhanshi_fast':'展十速刷','zhanshi_full':'展十全棺'}
cv2.setNumThreads(4)

def apply(p, m):
    return np.asarray(p) @ m[:,:2].T + m[:,2]

def footprint(image):
    mask = (cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)>18).astype('uint8')
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask,8)
    result = np.zeros_like(mask)
    for i in range(1,n):
        if stats[i,cv2.CC_STAT_AREA]>=500: result[labels==i]=1
    return result

def fit(p,q):
    design = np.c_[p,np.ones(len(p))]
    assert np.linalg.matrix_rank(design)==3
    return np.linalg.lstsq(design,q,rcond=None)[0].T

def select(p, scores, mask, count=28):
    x,y,w,h=structure_bbox(mask)
    span=np.array([w,h],float)
    norm=(p-[x,y])/span
    cells=np.clip((norm*4).astype(int),0,3)
    minimum=max(18.,np.linalg.norm(span)*.035)
    chosen=[]
    def add(i):
        if i not in chosen and (not chosen or np.linalg.norm(p[chosen]-p[i],axis=1).min()>=minimum):
            chosen.append(int(i))
    # Anchor eight boundary directions, then every occupied grid cell.
    for d in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)):
        projection=norm@d
        for i in np.argsort(-projection)[:30]:
            before=len(chosen);add(i)
            if len(chosen)>before: break
    for cell in sorted(set(map(tuple,cells))):
        idx=np.where((cells==cell).all(axis=1))[0]
        for i in sorted(idx,key=lambda i:-scores[i]):
            before=len(chosen);add(i)
            if len(chosen)>before:break
    while len(chosen)<count:
        distances=np.min(np.linalg.norm(p[:,None]-p[chosen][None,:],axis=2),axis=1)
        i=int(np.argmax(distances))
        if distances[i]<minimum:break
        add(i)
    return np.array(chosen,int),minimum

def observations(template, route, seed, mode, alpha):
    fm=footprint(template)
    dist=cv2.distanceTransform(fm,cv2.DIST_L2,5)
    normalized=cv2.warpAffine(route,cv2.invertAffineTransform(seed),
        (template.shape[1],template.shape[0]),flags=cv2.INTER_LINEAR)
    gray=cv2.cvtColor(template,cv2.COLOR_BGR2GRAY)
    rg=cv2.cvtColor(normalized,cv2.COLOR_BGR2GRAY)
    hsv=cv2.cvtColor(normalized,cv2.COLOR_BGR2HSV)
    # Bright saturated annotation ink cannot be anchor centers. Patch matching
    # also masks it, so route paint cannot pull landmarks off the real geometry.
    ink=((hsv[:,:,1]>140)&(hsv[:,:,2]>125))
    if mode=='single':ink |= alpha>0
    ink=cv2.dilate(ink.astype('uint8'),np.ones((3,3),'uint8'))>0
    allowed=((dist>=3)&~ink).astype('uint8')*255
    candidates=cv2.goodFeaturesToTrack(gray,2800,.003,10,mask=fm*255,blockSize=5)
    if candidates is None: raise RuntimeError('no landmarks')
    p=[];q=[];scores=[]
    rh,rw=route.shape[:2]
    # 25px textured patches, +/-6px local search in template coordinates.
    radius=12;search=6
    used=set()
    for pt in candidates[:,0,:]:
        x,y=map(lambda v:int(round(v)),pt)
        if not allowed[y,x]:
            x0=max(0,x-12);y0=max(0,y-12)
            yy,xx=np.where(allowed[y0:y+13,x0:x+13])
            if not len(xx):continue
            nearest=np.argmin((xx+x0-x)**2+(yy+y0-y)**2)
            x,y=int(xx[nearest]+x0),int(yy[nearest]+y0)
        if (x,y) in used:continue
        used.add((x,y))
        pad=radius+search
        if x<pad or y<pad or x+pad>=gray.shape[1] or y+pad>=gray.shape[0]:continue
        patch=gray[y-radius:y+radius+1,x-radius:x+radius+1]
        if patch.std()<7:continue
        region=rg[y-pad:y+pad+1,x-pad:x+pad+1]
        valid=(~ink[y-radius:y+radius+1,x-radius:x+radius+1]).astype('uint8')
        if mode=='single':valid &= (alpha[y-radius:y+radius+1,x-radius:x+radius+1]==0).astype('uint8')
        if valid.sum()<100 or patch[valid>0].std()<7:continue
        response=cv2.matchTemplate(region,patch,cv2.TM_CCOEFF_NORMED,mask=valid)
        response=np.nan_to_num(response,nan=-1.,posinf=-1.,neginf=-1.)
        _,score,_,xy=cv2.minMaxLoc(response)
        if score<.85:continue
        dx,dy=xy
        # Reject ambiguous repeated structures away from the peak neighborhood.
        other=response.copy();other[max(0,dy-2):dy+3,max(0,dx-2):dx+3]=-1
        if score-float(other.max())<.015:continue
        peak=np.array([x+dx-search,y+dy-search],float)
        if mode!='single':
            for axis in (0,1):
                ix,iy=dx,dy
                if (axis==0 and 0<ix<12) or (axis==1 and 0<iy<12):
                    a=response[iy,ix-1] if axis==0 else response[iy-1,ix]
                    b=response[iy,ix]
                    c=response[iy,ix+1] if axis==0 else response[iy+1,ix]
                    denom=float(a-2*b+c)
                    if denom<-.0001:peak[axis]+=np.clip(.5*float(a-c)/denom,-.5,.5)
        target=apply(peak,seed)
        tx,ty=np.rint(target).astype(int)
        if not(2<=tx<rw-2 and 2<=ty<rh-2):continue
        # Both centers are inside the main geometry, target is not dark.
        px,py=np.rint(peak).astype(int)
        if not(0<=px<fm.shape[1] and 0<=py<fm.shape[0] and dist[py,px]>=2):continue
        if cv2.cvtColor(route[ty-1:ty+2,tx-1:tx+2],cv2.COLOR_BGR2GRAY).min()<=18:continue
        p.append([x,y]);q.append(target);scores.append(score)
    p=np.array(p,float);q=np.array(q,float);scores=np.array(scores)
    if len(p)<20:raise RuntimeError(f'only {len(p)} independent patch observations')
    coarse,inliers=cv2.estimateAffine2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=2.,maxIters=5000,confidence=.999)
    if coarse is None:raise RuntimeError('initial robust fit failed')
    keep=(inliers.ravel()>0)&(np.linalg.norm(apply(p,coarse)-q,axis=1)<=.85)
    p,q,scores=p[keep],q[keep],scores[keep]
    selected,minimum=select(p,scores,fm)
    pp,qq=p[selected],q[selected]
    matrix=fit(pp,qq)
    residual=np.linalg.norm(apply(pp,matrix)-qq,axis=1)
    held=np.ones(len(p),bool);held[selected]=False
    held_error=np.linalg.norm(apply(p[held],matrix)-q[held],axis=1)
    x,y,w,h=structure_bbox(fm)
    spread=point_spread(pp,(x,y,w,h))
    ys,xs=np.where(fm)
    hull=cv2.convexHull(np.c_[xs,ys].astype('float32'))
    hull_ratio=cv2.contourArea(cv2.convexHull(pp.astype('float32')))/cv2.contourArea(hull)
    spans=np.ptp(pp,axis=0)/[w,h]
    eligible_cells=len(set(map(tuple,np.clip(((p-[x,y])/[w,h]*4).astype(int),0,3))))
    metrics={'point_pairs':len(pp),'candidate_observations':len(p),'held_out_count':int(held.sum()),
        'rms_px':float(np.sqrt(np.mean(residual**2))),'max_fit_error_px':float(residual.max()),
        'held_out_p95_px':float(np.percentile(held_error,95)),'held_out_max_px':float(held_error.max()),
        'source_span_fraction':spans.tolist(),'convex_hull_coverage':hull_ratio,
        'eligible_grid_cells':eligible_cells,'grid_coverage':spread['grid_coverage'],
        'min_pair_distance':spread['min_pair_distance'],'required_min_pair_distance':minimum,
        'template_interior_min_px':float(dist[pp[:,1].astype(int),pp[:,0].astype(int)].min()),
        'fit_model':'full_affine_least_squares_from_selected_observed_pairs'}
    assert len(pp)>=16 and min(spans)>=.78 and hull_ratio>=.62,metrics
    assert spread['grid_coverage']>=min(8,eligible_cells),metrics
    assert spread['min_pair_distance']>=minimum-.001,metrics
    assert metrics['held_out_p95_px']<=1.5 and metrics['max_fit_error_px']<=1.5,metrics
    assert np.linalg.det(matrix[:,:2])>0 and np.isfinite(matrix).all()
    return pp,qq,matrix,metrics,fm,residual

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--maps',default='14-27');args=parser.parse_args()
    lo,hi=map(int,args.maps.split('-'))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    records=[];maps={}
    for folder in INPUTS:
        items=json.loads((folder/'重建配准记录.json').read_text(encoding='utf8'))
        items.sort(key=lambda r:(r['map_number'],r['version'],r['floor']))
        cache_path=None;combined=None
        for item in items:
            number=item['map_number'];version=item['version'];floor=item['floor']
            if not lo<=number<=hi:continue
            template_path=folder/'底图'/f'nightmare_{number}_{floor}.png'
            template=imread_unicode(template_path)
            single_path=Path(item['output_single']);combined_path=Path(item['output_combined'])
            if combined_path!=cache_path:
                combined=imread_unicode(combined_path);cache_path=combined_path
            alpha=imread_unicode(single_path.parent.parent/'路线层'/f'nightmare_{number}_{floor}_alpha.png')
            alpha=cv2.cvtColor(alpha,cv2.COLOR_BGR2GRAY)
            for mode in ('single','combined'):
                route_path=single_path if mode=='single' else combined_path
                route=imread_unicode(route_path) if mode=='single' else combined
                seed=np.array([[1.,0,0],[0,1.,0]]) if mode=='single' else np.array(item['template_to_source'],float)
                if mode=='combined':seed[1,2]-=item['combined_source_crop_y']
                pp,qq,matrix,metrics,fm,residual=observations(template,route,seed,mode,alpha)
                key=f'{"0三图" if mode=="combined" else "1单图"}_{VERSIONS[version]}_nightmare_{number}_{floor}'
                directory=OUTPUT/mode/version/f'nightmare_{number}_{floor}'
                directory.mkdir(parents=True,exist_ok=True)
                pair_path=directory/'selected_point_pairs.jpg'
                draw_selected_pairs(route,template,pp,qq,pair_path)
                # Test fitted matrix through real raster warp back to clean space.
                aligned=cv2.warpAffine(route,cv2.invertAffineTransform(matrix),(template.shape[1],template.shape[0]))
                blend=cv2.addWeighted(template,.5,aligned,.5,0)
                edge=cv2.Canny(cv2.cvtColor(template,cv2.COLOR_BGR2GRAY),40,100)
                blend[edge>0]=(255,170,20)
                imwrite_unicode(directory/'alignment_test.jpg',blend)
                imwrite_unicode(directory/'structure_interior_mask.png',(cv2.distanceTransform(fm,cv2.DIST_L2,5)>=3).astype('uint8')*255)
                record={'runtime_map_id':f'nightmare_{number}_{floor}','route_version':f'{mode}_{version}'+(f'_{floor}' if mode=='single' else ''),
                    'map_number':number,'floor':floor,'version':version,'target_format':mode,
                    'matrix_direction':'clean_template_xy_to_rebuilt_route_xy',
                    'template_image':str(template_path),'route_image':str(route_path),
                    'matrix':matrix.tolist(),'inverse_matrix':cv2.invertAffineTransform(matrix).tolist(),
                    'template_points':pp.tolist(),'route_points':qq.tolist(),'point_pair_residuals_px':residual.tolist(),
                    'metrics':metrics,'initial_render_placement_not_fitted_result':seed.tolist(),
                    'calibration_method':'automatic_observed_textured_patch_pairs_spatially_distributed',
                    'runtime_installed':False,'source_sha256':{'template':hashlib.sha256(template_path.read_bytes()).hexdigest(),
                    'route':hashlib.sha256(route_path.read_bytes()).hexdigest()},'debug_directory':str(directory)}
                write_high_resolution_review(directory/'alignment_review.html',title=key,template_path=template_path,
                    route_path=route_path,matrix=matrix,template_points=pp.tolist(),route_points=qq.tolist(),regions=[])
                (directory/'point_pairs_and_affine.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8')
                records.append(record);maps[key]=record
                print(f'{mode} {version} {number}_{floor}: pairs={len(pp)} span={metrics["source_span_fraction"]} hull={metrics["convex_hull_coverage"]:.3f} held95={metrics["held_out_p95_px"]:.3f}',flush=True)
                (OUTPUT/'progress.json').write_text(json.dumps({'completed':len(records),'last':key},ensure_ascii=False),encoding='utf8')
    (OUTPUT/'affine_candidates.json').write_text(json.dumps({'description':'14-27 improved rebuilds: clean to single/combined affine fits, review only','maps':maps},ensure_ascii=False,indent=2),encoding='utf8')
    (OUTPUT/'calibration_and_alignment_report.json').write_text(json.dumps({'records':records,'failed_checks':[],'runtime_installed':False},ensure_ascii=False,indent=2),encoding='utf8')
    print('FINISHED',len(records),flush=True)

if __name__=='__main__':main()
