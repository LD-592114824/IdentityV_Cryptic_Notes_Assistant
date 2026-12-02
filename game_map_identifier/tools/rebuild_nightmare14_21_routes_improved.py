"""Offline floor registration and route reconstruction; never changes runtime assets."""
from pathlib import Path
import json
import sys
import html
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(r"C:\Users\LD\Desktop\重建路线图_14-21_结构配准改进")
SOURCE = OUTPUT / "输入"
FLOORS = ("2nd", "1st", "b1")
VERSIONS = {"lianghapi": "凉哈皮", "zhanshi_fast": "展十/速刷", "zhanshi_full": "展十/全棺"}


def read(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def write(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, image)
    assert ok
    data.tofile(path)


def template_path(number, floor):
    return SOURCE / "干净模板底图" / f"nightmare_{number}_{floor}.png"


def structure_labels(image, kind):
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    if kind == "clean":
        room = (h <= 40) & (s >= 45) & (v >= 60)
        corridor = (h >= 80) & (h <= 150) & (s <= 110) & (v >= 38)
    elif kind == "lianghapi":
        room = (h <= 40) & (s >= 18) & (s < 155) & (v >= 65)
        corridor = (h >= 80) & (h <= 140) & (s > 5) & (s < 155) & (v >= 68)
    else:
        room = ((h <= 30) | (h >= 170)) & (s >= 28) & (s < 165) & (v >= 70)
        corridor = (h >= 80) & (h <= 135) & (s > 10) & (s < 175) & (v >= 70)
    masks = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for mask in (corridor, room):
        mask = cv2.morphologyEx(mask.astype(np.uint8)*255, cv2.MORPH_CLOSE, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        filtered = np.zeros_like(mask)
        for i in range(1, count):
            if stats[i, cv2.CC_STAT_AREA] >= 35:
                filtered[labels == i] = 255
        # Interior route strokes and stars must not become structural holes.
        contours, hierarchy = cv2.findContours(filtered, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is not None:
            for i, contour in enumerate(contours):
                if hierarchy[0, i, 3] >= 0 and cv2.contourArea(contour) < 1800:
                    cv2.drawContours(filtered, [contour], -1, 255, -1)
        masks.append(filtered)
    result = np.zeros(image.shape[:2], np.uint8)
    result[masks[0] > 0] = 1
    result[masks[1] > 0] = 2
    return result


def features(labels):
    normalized = np.choose(labels, [0, 90, 200]).astype(np.uint8)
    normalized = cv2.GaussianBlur(normalized, (3, 3), 0.65)
    return cv2.SIFT_create(nfeatures=3500, contrastThreshold=0.015, edgeThreshold=18).detectAndCompute(normalized, None)


def registration_score(clean_labels, route_labels, matrix):
    warped = cv2.warpAffine(clean_labels, matrix, (route_labels.shape[1], route_labels.shape[0]), flags=cv2.INTER_NEAREST)
    ious = []
    for c in (1, 2):
        a, b = warped == c, route_labels == c
        # Ignore other floors well outside this floor's bounding box.
        y, x = np.nonzero(warped)
        if not len(x):
            return 0.0
        window = np.zeros_like(a)
        window[max(0,y.min()-15):min(a.shape[0],y.max()+16), max(0,x.min()-15):min(a.shape[1],x.max()+16)] = True
        b &= window
        ious.append(float(np.count_nonzero(a & b)/max(1,np.count_nonzero(a | b))))
    return 0.4*ious[0]+0.6*ious[1]


def fit(clean_labels, route_labels, cached_route_features=None):
    ka, da = features(clean_labels)
    kb, db = cached_route_features or features(route_labels)
    if da is None or db is None:
        return None
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [a for a,b in pairs if a.distance < 0.83*b.distance]
    if len(good) < 5:
        return None
    source = np.float32([ka[p.queryIdx].pt for p in good])
    target = np.float32([kb[p.trainIdx].pt for p in good])
    candidates = []
    for estimate in (cv2.estimateAffinePartial2D, cv2.estimateAffine2D):
        matrix, inliers = estimate(source,target,method=cv2.RANSAC,ransacReprojThreshold=7.0,maxIters=12000,confidence=0.999,refineIters=20)
        if matrix is None:
            continue
        singular = np.linalg.svd(matrix[:,:2])[1]
        angle = np.degrees(np.arctan2(matrix[1,0],matrix[0,0]))
        if np.linalg.det(matrix[:,:2]) <= 0 or min(singular) < 0.12 or max(singular) > 3 or abs(angle) > 6:
            continue
        score = registration_score(clean_labels,route_labels,matrix)
        keep = inliers.ravel()>0
        points = source[keep]
        spread = float(cv2.contourArea(cv2.convexHull(points)) / max(1,np.count_nonzero(clean_labels))) if len(points)>2 else 0
        error = np.linalg.norm(cv2.transform(source[keep,None,:],matrix)[:,0,:]-target[keep],axis=1)
        candidates.append({"matrix": matrix.tolist(), "score": score,"matches":len(good),"inliers":int(keep.sum()),
                           "median_error":float(np.median(error)),"spread":spread,"angle":float(angle),
                           "template_points":source[keep].tolist(),"route_points":target[keep].tolist()})
    return max(candidates,key=lambda x:x['score']) if candidates else None


def refine(clean_labels, route_labels, result):
    if result is None:
        return None
    matrix = np.float32(result['matrix'])
    template = np.choose(clean_labels,[0.0,0.55,1.0]).astype(np.float32)
    source = np.choose(route_labels,[0.0,0.55,1.0]).astype(np.float32)
    try:
        correlation, proposed = cv2.findTransformECC(template,source,matrix.copy(),cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,90,1e-6),None,5)
        score = registration_score(clean_labels,route_labels,proposed)
        delta = np.linalg.norm(cv2.transform(np.float32(result['template_points'])[:,None,:],proposed)[:,0,:]-np.float32(result['route_points']),axis=1)
        if score > result['score'] and np.median(delta) < 6:
            result = dict(result, matrix=proposed.tolist(), score=score, median_error=float(np.median(delta)),
                          refined=True, ecc_correlation=float(correlation))
    except cv2.error:
        pass
    return result


def registration_prototype():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    records=[]
    for version, directory in VERSIONS.items():
        for number in range(14,22):
            file=next((SOURCE/directory).glob(f"nightmare_{number}.*"), None)
            if file is None:
                continue
            route=read(file)
            factor=min(1.0,1300/max(route.shape[:2]))
            small=cv2.resize(route,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
            labels=structure_labels(small,version)
            rf=features(labels)
            for candidate_number in [number]:
                for floor in FLOORS:
                    template=read(template_path(candidate_number,floor));tf=800/max(template.shape[:2])
                    tl=structure_labels(cv2.resize(template,None,fx=tf,fy=tf,interpolation=cv2.INTER_AREA),'clean')
                    result=refine(tl,labels,fit(tl,labels,rf))
                    record={"version":version,"source_number":number,"map_number":candidate_number,"floor":floor,"template_factor":tf,"route_factor":factor,"fit":result}
                    records.append(record)
                    print(version,number,'->',candidate_number,floor, None if result is None else {k:round(result[k],3) for k in ('score','inliers','median_error','spread')},flush=True)
    (OUTPUT/'registration_prototype.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')


PALETTE = {
    "secondary": (255,75,45), "cyan": (245,225,35), "red": (55,55,255),
    "purple": (240,55,220), "orange": (20,150,255), "yellow": (25,220,255),
    "green": (70,235,60), "white": (245,245,245), "pale_yellow": (135,250,250),
}


def annotation_masks(image, version):
    h,s,v=cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2HSV))
    if version=='lianghapi':
        conditions={
            'secondary':(h>=105)&(h<=135)&(s>=155)&(v>=135),
            'red':((h<=8)|(h>=172))&(s>=165)&(v>=135),
            'yellow':(h>=17)&(h<=43)&(s>=150)&(v>=175),
            'pale_yellow':(h>=17)&(h<=43)&(s>=65)&(s<150)&(v>=185),
            'green':(h>=38)&(h<=92)&(s>=145)&(v>=135),
            'white':(s<65)&(v>185),
        }
    else:
        conditions={
            'cyan':(h>=78)&(h<=104)&(s>=165)&(v>=165),
            'red':((h<=8)|(h>=172))&(s>=180)&(v>=180),
            'purple':(h>=123)&(h<=169)&(s>=175)&(v>=135),
            'orange':(h>=9)&(h<19)&(s>=185)&(v>=195),
            'yellow':(h>=19)&(h<=43)&(s>=170)&(v>=190),
            'pale_yellow':(h>=15)&(h<=38)&(s>=55)&(s<170)&(v>=210),
            'green':(h>=38)&(h<=77)&(s>=140)&(v>=135),
        }
    results={}
    for name,condition in conditions.items():
        raw=condition.astype(np.uint8)*255
        if name=='pale_yellow':
            raw=cv2.morphologyEx(raw,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        if version!='lianghapi' and name in ('red','cyan','purple'):
            # Recover the original stroke below translucent grey watermarks.
            # Only bridge short collinear gaps between substantial ink pieces;
            # do not grow colour masks into salmon rooms or join connector dots.
            count0,labels0,stats0,_=cv2.connectedComponentsWithStats(raw,8)
            major=stats0[:,cv2.CC_STAT_AREA]>=400
            major[0]=False
            seeds=major[labels0].astype(np.uint8)*255
            bridge=np.maximum(cv2.morphologyEx(seeds,cv2.MORPH_CLOSE,np.ones((1,51),np.uint8)),
                              cv2.morphologyEx(seeds,cv2.MORPH_CLOSE,np.ones((51,1),np.uint8)))
            hue={'red':((h<=8)|(h>=172)), 'cyan':((h>=78)&(h<=104)),
                 'purple':((h>=123)&(h<=169))}[name]
            weak=hue & (s>=110) & (v>=100)
            raw[(bridge>0)&weak]=255
        count,labels,stats,_=cv2.connectedComponentsWithStats(raw,8)
        mask=np.zeros_like(raw)
        for i in range(1,count):
            x,y,w,height,area=stats[i]
            if area<4:
                continue
            if name=='white' and (w>240 or height>150 or max(w,height)/max(1,min(w,height))>14):
                continue
            mask[labels==i]=255
        results[name]=mask
    return results


def floor_ink(mask, owner, version, name, geometry_distance=None):
    """Drop diagram connector dashes, without trimming solid route components.

    Cross-floor dashes have no destination on a single-floor canvas.  They remain
    intact in the combined diagram.  Keep complete label components so that the
    nearest-floor assignment cannot cut a numeral in half.
    """
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    keep=np.zeros_like(mask)
    for i in range(1,count):
        x,y,w,h,area=stats[i]
        if version=='lianghapi':
            dash=name in ('red','secondary') and w<=14 and h<=14 and area<=35
        else:
            dash=name not in ('green',) and w<=17 and h<=17 and area<=180
        if dash:
            continue
        if version=='lianghapi' and name=='yellow' and geometry_distance is not None:
            cx,cy=np.rint(centers[i]).astype(int)
            if geometry_distance[cy,cx]>6:
                continue
        local=labels[y:y+h,x:x+w]==i
        if version=='lianghapi' and name in ('red','secondary') and geometry_distance is not None:
            # Older author sheets have long, thin cross-floor dash segments.
            # Remove detached short ink outside the floor, preserving strokes
            # supported by actual room/corridor geometry and the combined links.
            outside=np.mean(geometry_distance[y:y+h,x:x+w][local]>3)
            if area<=180 and max(w,h)<=80 and min(w,h)<=5 and outside>=0.5:
                continue
        assigned=local & owner[y:y+h,x:x+w]
        if not np.any(assigned):
            continue
        if name in ('green','yellow') or (name=='white' and np.count_nonzero(assigned)/area>=0.5):
            keep[y:y+h,x:x+w][local]=255
        else:
            keep[y:y+h,x:x+w][assigned]=255
    return keep


def remove_detached_dash_tracks(mask, geometry_distance):
    """Recognize repeated collinear dashes, including those crossing a floor."""
    count,labels,stats,centers=cv2.connectedComponentsWithStats(mask,8)
    result=mask.copy()
    for horizontal in (True,False):
        candidates=[]
        for cc in range(1,count):
            x,y,w,h,area=stats[cc]
            length,thickness=(w,h) if horizontal else (h,w)
            if 6<=length<=80 and thickness<=5 and length>=3*thickness and area<=180:
                candidates.append(cc)
        axis=0 if horizontal else 1;other=1-axis
        tracks=[]
        for cc in sorted(candidates,key=lambda i:centers[i,other]):
            match=next((t for t in tracks if abs(centers[cc,other]-np.mean([centers[i,other] for i in t]))<=4),None)
            if match is None:
                tracks.append([cc])
            else:
                match.append(cc)
        for track in tracks:
            segments=[]
            for cc in sorted(track,key=lambda i:centers[i,axis]):
                if not segments or centers[cc,axis]-centers[segments[-1][-1],axis]>120:
                    segments.append([cc])
                else:
                    segments[-1].append(cc)
            for segment in segments:
                if len(segment)<3:
                    continue
                total=outside=0
                for cc in segment:
                    x,y,w,h,area=stats[cc];local=labels[y:y+h,x:x+w]==cc
                    total+=area;outside+=np.count_nonzero(geometry_distance[y:y+h,x:x+w][local]>3)
                if outside/total<0.5:
                    continue
                for cc in segment:
                    x,y,w,h,_=stats[cc];result[y:y+h,x:x+w][labels[y:y+h,x:x+w]==cc]=0
    return result


def remove_detached_caption_frames(mask, geometry_distance):
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    result=mask.copy()
    for cc in range(1,count):
        x,y,w,h,area=stats[cc]
        if w<300 or not 20<=h<=200 or w<4*h or area<300:
            continue
        local=labels[y:y+h,x:x+w]==cc
        if np.mean(geometry_distance[y:y+h,x:x+w][local]>5)>0.85:
            result[y:y+h,x:x+w][local]=0
    return result


def fit_label_bounds(paths, width, height):
    """Move an edge numeral/star inward; never move route or staircase strokes."""
    shifts=[]
    for component in paths:
        points=component[0]
        low=points.min(axis=0);high=points.max(axis=0)
        dx=max(0.0,3-low[0])+min(0.0,width-4-high[0])
        dy=max(0.0,3-low[1])+min(0.0,height-4-high[1])
        # Excessively remote labels belong to diagram legends, not this floor.
        if abs(dx)>160 or abs(dy)>160:
            continue
        if dx or dy:
            for polygon in component:
                polygon+=np.float32([dx,dy])
            shifts.append([float(dx),float(dy)])
    return shifts


def grouped_marker_vectors(mask, owner, owners, index, matrix, width, height, name):
    """Keep a multi-digit number/star or entrance caption as one visual unit."""
    raw=mask.copy()
    count,labels,stats,_=cv2.connectedComponentsWithStats(raw,8)
    for cc in range(1,count):
        x,y,w,h,area=stats[cc]
        if name=='yellow' and area<=180 and w<=17 and h<=17:
            raw[y:y+h,x:x+w][labels[y:y+h,x:x+w]==cc]=0
    extent=65 if name=='yellow' else 41
    joined=cv2.dilate(raw,cv2.getStructuringElement(cv2.MORPH_RECT,(extent,extent)))
    count,groups,stats,_=cv2.connectedComponentsWithStats(joined,8)
    paths=[];shifts=[]
    for cc in range(1,count):
        x,y,w,h,_=stats[cc]
        member=(groups[y:y+h,x:x+w]==cc)&(raw[y:y+h,x:x+w]>0)
        if not member.any() or not np.any(member & owner[y:y+h,x:x+w]):
            continue
        winner=int(np.argmax(np.bincount(owners[y:y+h,x:x+w][member],minlength=3)))
        if winner!=index:
            continue
        local=member.astype(np.uint8)*255
        adjusted=matrix.copy();adjusted[:,2]+=matrix[:,:2]@np.float32([x,y])
        pieces=vectors_for_mask(local,adjusted)
        if not pieces:
            continue
        points=np.concatenate([p[0] for p in pieces]);low=points.min(axis=0);high=points.max(axis=0)
        if name=='green':
            if np.any(low<1) or np.any(high>=np.float32([width-1,height-1])):
                continue
        else:
            dx=max(0.,3-low[0])+min(0.,width-4-high[0]);dy=max(0.,3-low[1])+min(0.,height-4-high[1])
            if abs(dx)>160 or abs(dy)>160:
                continue
            if dx or dy:
                for piece in pieces:
                    for polygon in piece:
                        polygon+=np.float32([dx,dy])
                shifts.append([float(dx),float(dy)])
        paths.extend(pieces)
    return paths,shifts


def vectors_for_mask(mask, matrix):
    contours,hierarchy=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    paths=[]
    for i,contour in enumerate(contours):
        if hierarchy[0,i,3]>=0:
            continue
        if len(contour)<3:
            # OpenCV represents a one-pixel-wide dash with one/two points.
            # Give it a pixel-width polygon instead of silently losing the link.
            points=contour.reshape(-1,2).astype(np.float32)
            if len(points)==1:
                points=points[0]+np.float32([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
            else:
                start,end=points
                direction=(end-start)/max(1.0,float(np.linalg.norm(end-start)))
                normal=np.float32([-direction[1],direction[0]])*.5
                start-=direction*.5;end+=direction*.5
                points=np.float32([start+normal,end+normal,end-normal,start-normal])
            paths.append([cv2.transform(points[None],matrix).reshape(-1,2)])
            continue
        contour=cv2.approxPolyDP(contour,0.45,True)
        component=[cv2.transform(contour.astype(np.float32),matrix).reshape(-1,2)]
        child=hierarchy[0,i,2]
        while child>=0:
            if len(contours[child])>=3:
                component.append(cv2.transform(cv2.approxPolyDP(contours[child],0.45,True).astype(np.float32),matrix).reshape(-1,2))
            child=hierarchy[0,child,0]
        paths.append(component)
    return paths


def paint_vectors(canvas, paths, color):
    alpha=np.zeros(canvas.shape[:2],np.uint8)
    for component in paths:
        outer=np.rint(component[0]*256).astype(np.int32)
        cv2.fillPoly(alpha,[outer],255,lineType=cv2.LINE_AA,shift=8)
        for hole in component[1:]:
            cv2.fillPoly(alpha,[np.rint(hole*256).astype(np.int32)],0,lineType=cv2.LINE_AA,shift=8)
    visible=alpha>0
    blend=alpha[visible,None].astype(np.float32)/255
    canvas[visible]=np.rint(canvas[visible].astype(np.float32)*(1-blend)+np.float32(color)*blend).astype(np.uint8)
    return alpha


def svg_paths(layers, width, height, background):
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           f'<image href="{html.escape(background)}" width="{width}" height="{height}"/>']
    for name,paths in layers.items():
        b,g,r=PALETTE[name]
        parts.append(f'<g id="{name}" fill="rgb({r},{g},{b})" fill-rule="evenodd">')
        for component in paths:
            text=[]
            for polygon in component:
                text.append('M '+' L '.join(f'{x:.2f},{y:.2f}' for x,y in polygon)+' Z')
            parts.append('<path d="'+' '.join(text)+'"/>')
        parts.append('</g>')
    parts.append('</svg>')
    return '\n'.join(parts)


def panel(image,width=480,height=430):
    from PIL import Image
    result=Image.new('RGB',(width,height),'#101722')
    picture=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
    picture.thumbnail((width-16,height-16))
    result.paste(picture,((width-picture.width)//2,(height-picture.height)//2))
    return result


def floor_footprint(template):
    # Some supplied clean canvases contain tiny isolated screenshot fragments.
    # They are preserved in native single images, but must not claim nearby
    # source headings as if those headings were room annotations.
    mask=(cv2.cvtColor(template,cv2.COLOR_BGR2GRAY)>18).astype(np.uint8)
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    keep=stats[:,cv2.CC_STAT_AREA]>=500
    keep[0]=False
    return keep[labels].astype(np.uint8)


def build_outputs():
    from PIL import Image,ImageDraw,ImageFont
    font=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',20)
    raw=json.loads((OUTPUT/'registration_prototype.json').read_text(encoding='utf-8'))
    selected=[item for item in raw if item['fit'] is not None and item['fit']['score']>=0.65]
    expected = sum(3 for directory in VERSIONS.values() for number in range(14,22)
                   if list((SOURCE/directory).glob(f'nightmare_{number}.*')))
    assert len(selected)==expected, [(i['version'],i['map_number'],i['floor']) for i in raw if i not in selected]
    assert len({(i['version'],i['map_number'],i['floor']) for i in selected})==expected
    only_version=sys.argv[sys.argv.index('--only-version')+1] if '--only-version' in sys.argv else None
    only_maps=set(map(int,sys.argv[sys.argv.index('--only-maps')+1].split(','))) if '--only-maps' in sys.argv else set(range(14,22))
    records=json.loads((OUTPUT/'重建配准记录.json').read_text(encoding='utf-8')) if only_version or '--only-maps' in sys.argv else []
    records=[r for r in records if not ((not only_version or r['version']==only_version) and r['map_number'] in only_maps)]
    for version,directory in VERSIONS.items():
        if only_version and version!=only_version:
            continue
        for number in range(14,22):
            if number not in only_maps:
                continue
            items=[i for i in selected if i['version']==version and i['map_number']==number]
            if not items:
                continue
            source_number=items[0]['source_number']
            source_file=next((SOURCE/directory).glob(f'nightmare_{source_number}.*'))
            route=read(source_file)
            ink=annotation_masks(route,version)
            matrices,templates,distances,footprints={}, {}, [], {}
            floor_bounds={}
            for floor in FLOORS:
                item=next(i for i in items if i['floor']==floor)
                matrix=np.float32(item['fit']['matrix'])
                matrix[:,:2]*=item['template_factor']/item['route_factor']
                matrix[:,2]/=item['route_factor']
                matrices[floor]=matrix
                templates[floor]=read(template_path(number,floor))
                structure=floor_footprint(templates[floor])
                footprints[floor]=structure
                warped=cv2.warpAffine(structure,matrix,(route.shape[1],route.shape[0]),flags=cv2.INTER_NEAREST)
                yy,xx=np.nonzero(warped)
                floor_bounds[floor]=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]
                distances.append(cv2.distanceTransform(1-warped,cv2.DIST_L2,3))
            distances=np.stack(distances)
            owners=np.argmin(distances,axis=0)
            single_ink=dict(ink)
            if version=='lianghapi':
                for name in ('red','secondary'):
                    single_ink[name]=remove_detached_dash_tracks(ink[name],np.min(distances,axis=0))
            else:
                single_ink['red']=remove_detached_caption_frames(ink['red'],np.min(distances,axis=0))
            if version=='lianghapi':
                # Pale floor titles are replaced by captions; retain pale room
                # outlines near geometry without copying introductory headings.
                ink['pale_yellow'][np.min(distances,axis=0)>12]=0
            three=np.zeros_like(route)
            for floor in FLOORS:
                matrix=matrices[floor];template=templates[floor]
                warped=cv2.warpAffine(template,matrix,(route.shape[1],route.shape[0]),flags=cv2.INTER_LINEAR)
                structure=footprints[floor]*255
                visible=cv2.warpAffine(structure,matrix,(route.shape[1],route.shape[0]),flags=cv2.INTER_NEAREST)>0
                three[visible]=warped[visible]
            # Preserve source cross-floor links on the combined diagram; the
            # per-floor products independently use the exact original clean canvas.
            identity=np.float32([[1,0,0],[0,1,0]])
            for name,mask in ink.items():
                paint_vectors(three,vectors_for_mask(mask,identity),PALETTE[name])
            output_dir=OUTPUT/directory
            combined_path=output_dir/'三图'/f'nightmare_{number}.png'
            combined_path.parent.mkdir(parents=True,exist_ok=True)
            crop_y=max(0,min(b[1] for b in floor_bounds.values())-max(70,int(route.shape[1]*.035))) if version=='lianghapi' else 0
            # Remove the introductory game screenshot area from Lianghapi22–24.
            # Floor captions are regenerated, not extracted from pale JPEG text.
            combined_image=Image.fromarray(cv2.cvtColor(three[crop_y:],cv2.COLOR_BGR2RGB))
            combined_draw=ImageDraw.Draw(combined_image)
            caption_font=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',max(26,int(route.shape[1]*.018)))
            floor_names={'2nd':'二楼','1st':'一楼','b1':'地下室'}
            for floor,bounds in floor_bounds.items():
                combined_draw.text((bounds[0]+10,max(0,bounds[1]-crop_y-caption_font.size-12)),floor_names[floor],font=caption_font,fill='#eeeeee')
            footer=max(75,int(route.shape[1]*.035))
            framed=Image.new('RGB',(combined_image.width,combined_image.height+footer),'#111821')
            framed.paste(combined_image,(0,0))
            ImageDraw.Draw(framed).text((20,combined_image.height+12),f'{number}号 · {directory}路线重建 · 路线来源：'+('凉哈皮' if version=='lianghapi' else '展十'),font=caption_font,fill='white')
            framed.save(combined_path)
            review=Image.new('RGB',(1480,1480),'#171d28')
            draw=ImageDraw.Draw(review)
            draw.text((20,12),f'{number}号 · {directory} · 左：原路线楼层，中：结构配准，右：干净底图重绘',font=font,fill='white')
            if source_number!=number:
                draw.text((20,42),f'已纠正源文件编号：nightmare_{source_number} 对应本图 {number}号',font=font,fill='#ffda62')
            for index,floor in enumerate(FLOORS):
                item=next(i for i in items if i['floor']==floor)
                matrix=matrices[floor];inverse=cv2.invertAffineTransform(matrix);template=templates[floor]
                h,w=template.shape[:2]
                clean_file=OUTPUT/'底图'/f'nightmare_{number}_{floor}.png'
                if not clean_file.exists():
                    write(clean_file,template)
                scale=float(np.sqrt(np.linalg.det(matrix[:,:2])))
                owner=(owners==index)&(distances[index]<=max(14,32*scale))
                output=template.copy();alpha=np.zeros((h,w),np.uint8);layers={};counts={}
                label_shifts=[]
                for name,mask in single_ink.items():
                    layer_owner=owner & (distances[index]<=2) if name=='white' else owner
                    isolated=floor_ink(mask,layer_owner,version,name,distances[index])
                    if version=='lianghapi' and name in ('green','yellow'):
                        # Give each whole marker to exactly one floor, using
                        # majority nearest-floor votes instead of any overlap.
                        cc_count,cc_labels,cc_stats,_=cv2.connectedComponentsWithStats(mask,8)
                        for cc in range(1,cc_count):
                            cx,cy,cw,ch,_=cc_stats[cc]
                            component=cc_labels[cy:cy+ch,cx:cx+cw]==cc
                            votes=owners[cy:cy+ch,cx:cx+cw][component]
                            winner=int(np.argmax(np.bincount(votes,minlength=3)))
                            if winner!=index:
                                isolated[cy:cy+ch,cx:cx+cw][component]=0
                    paths=vectors_for_mask(isolated,inverse)
                    if version!='lianghapi' and name in ('yellow','green'):
                        paths,shifts=grouped_marker_vectors(mask,owner,owners,index,inverse,w,h,name)
                        if name=='yellow':
                            label_shifts=shifts
                    elif name=='yellow':
                        label_shifts=fit_label_bounds(paths,w,h)
                    if name=='green' and version=='lianghapi':
                        if version=='lianghapi':
                            fit_label_bounds(paths,w,h)
                    layer_alpha=paint_vectors(output,paths,PALETTE[name])
                    alpha=np.maximum(alpha,layer_alpha);layers[name]=paths
                    counts[name]=int(np.count_nonzero(layer_alpha))
                unchanged=bool(np.array_equal(output[alpha==0],template[alpha==0]))
                assert unchanged and np.count_nonzero(alpha)>200
                single=output_dir/'单图'/f'nightmare_{number}_{floor}.png'
                write(single,output)
                write(output_dir/'路线层'/f'nightmare_{number}_{floor}_alpha.png',alpha)
                svg=output_dir/'矢量'/f'nightmare_{number}_{floor}.svg'
                svg.parent.mkdir(parents=True,exist_ok=True)
                from os.path import relpath
                svg.write_text(svg_paths(layers,w,h,relpath(clean_file,svg.parent).replace('\\','/')),encoding='utf-8')
                source_on_clean=cv2.warpAffine(route,inverse,(w,h),flags=cv2.INTER_LINEAR)
                write(OUTPUT/'配准证据'/version/f'nightmare_{number}_{floor}_source.png',source_on_clean)
                raw_clean_labels=structure_labels(template,'clean')
                route_labels=structure_labels(source_on_clean,version)
                overlay=np.zeros_like(template)
                template_edge=cv2.Canny(raw_clean_labels*100,50,150)>0
                source_edge=cv2.Canny(route_labels*100,50,150)>0
                overlay[template_edge]=(80,220,70)
                overlay[source_edge]=(220,70,220)
                overlay[template_edge & cv2.dilate(source_edge.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)]=(235,235,235)
                evidence=OUTPUT/'配准证据'/version/f'nightmare_{number}_{floor}_overlay.png'
                write(evidence,overlay)
                y=90+index*455
                for x,picture in zip((10,500,990),(source_on_clean,overlay,output)):
                    review.paste(panel(picture),(x,y+24))
                draw.text((20,y),f'{floor}  结构IoU={item["fit"]["score"]:.3f}；匹配内点={item["fit"]["inliers"]}',font=font,fill='white')
                record=dict(item,source_file=str(source_file),template_file=str(template_path(number,floor)),
                    template_to_source=matrix.tolist(),source_to_template=inverse.tolist(),
                    source_reprojection_median_px=item['fit']['median_error']/item['route_factor'],
                    output_single=str(single),output_combined=str(combined_path),output_svg=str(svg),
                    combined_source_crop_y=crop_y,combined_floor_bounds_in_source=floor_bounds[floor],
                    annotation_pixels=counts,clean_pixels_outside_annotation_identical=unchanged,
                    edge_label_shifts=label_shifts,single_floor_cross_floor_dashes=False,
                    runtime_installed=False)
                records.append(record)
            review_path=OUTPUT/'验收'/f'review_{version}_{number}.jpg'
            review.save(review_path,quality=94)
            print('BUILT',version,number,'source',source_number,flush=True)
    (OUTPUT/'重建配准记录.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')


def overview():
    from PIL import Image,ImageDraw,ImageFont
    font=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',26)
    for version,directory in VERSIONS.items():
        canvas=Image.new('RGB',(3200,2200),'#111821');draw=ImageDraw.Draw(canvas)
        draw.text((20,15),f'{directory} · 14–21号重建路线 · 上/中/下：二楼/一楼/地下室',font=font,fill='white')
        for column,number in enumerate(range(14,22)):
            draw.text((column*400+125,65),f'{number}号',font=font,fill='#ffdc68')
            for row,floor in enumerate(FLOORS):
                path=OUTPUT/directory/'单图'/f'nightmare_{number}_{floor}.png'
                if not path.exists():
                    continue
                image=Image.open(path).convert('RGB')
                image.thumbnail((390,665))
                canvas.paste(image,(column*400+(400-image.width)//2,125+row*675+(665-image.height)//2))
        canvas.save(OUTPUT/'验收'/f'overview_{version}.jpg',quality=95)


if __name__ == '__main__':
    if '--build' in sys.argv:
        build_outputs()
        overview()
    else:
        registration_prototype()
