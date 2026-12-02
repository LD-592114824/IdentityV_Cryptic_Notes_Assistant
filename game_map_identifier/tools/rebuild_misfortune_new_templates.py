"""Match every supplied default export and redraw runtime author routes on it."""
from pathlib import Path
import sys,json,hashlib,re,shutil,csv
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.utils import imread_unicode,imwrite_unicode
from match_phosphorosis_route_files import features,match,read

BASE=Path('C:/Users/LD/Desktop/厄运之女')
SOURCE=BASE/'噩梦全地图干净底图'
OLD=Path('D:/IVH/python-opencv-16-1-16-16/game_map_localizer/templates_nightmare_clean')
REPORT=ROOT/'reports/misfortune_new_templates_20261108'
DEST=BASE/'噩梦重建成果'


def foreground(im):
    bg=im[0,0].astype(np.int16)
    m=((np.max(np.abs(im.astype(np.int16)-bg),axis=2)>18)&(im.max(axis=2)>48)).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(m,8)
    keep=np.zeros(n,np.uint8);keep[1:]=(stats[1:,4]>max(12,im.shape[0]*im.shape[1]*.00008))
    return keep[labels]*255


def normalized(path):
    im=imread_unicode(path);m=foreground(im);x,y,w,h=cv2.boundingRect(m)
    n=cv2.resize(m[y:y+h,x:x+w],(320,320),interpolation=cv2.INTER_AREA)>100
    return n,(x,y,w,h)


def shape_identify():
    old={p:normalized(p) for p in OLD.glob('*.png')}
    records=[]
    for directory in sorted(SOURCE.rglob('default-with-background')):
        floors=[]
        for path in sorted(directory.glob('floor-*.png')):
            m,box=normalized(path);ranking=[]
            for p,(other,obox) in old.items():
                score=float(np.count_nonzero(m&other)/np.count_nonzero(m|other))
                ranking.append(dict(old=str(p),iou=score,bbox=obox))
            ranking.sort(key=lambda r:-r['iou'])
            floors.append(dict(source=str(path),bbox=box,ranking=ranking[:6]))
        records.append(dict(directory=str(directory),floors=floors))
        print(str(directory.relative_to(SOURCE)).encode('ascii','backslashreplace').decode(),
            [(Path(f['ranking'][0]['old']).stem,round(f['ranking'][0]['iou'],3)) for f in floors],flush=True)
    (REPORT/'shape_matches.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')


def align(newpath,oldpath,sift=None):
    new=imread_unicode(newpath);old=imread_unicode(oldpath)
    ns=min(1,850/max(new.shape[:2]));os=min(1,850/max(old.shape[:2]))
    nm=cv2.resize(foreground(new),None,fx=ns,fy=ns,interpolation=cv2.INTER_AREA)
    om=cv2.resize(foreground(old),None,fx=os,fy=os,interpolation=cv2.INTER_AREA)
    x,y,w,h=cv2.boundingRect(nm);ox,oy,ow,oh=cv2.boundingRect(om)
    candidates=[np.float32([[ow/w,0,ox-x*ow/w],[0,oh/h,oy-y*oh/h]])]
    if sift and sift.get('matrix'):candidates.append(np.float32(sift['matrix']))
    def score(m):
        warped=cv2.warpAffine(nm,m,(om.shape[1],om.shape[0]))>127
        target=om>127
        return float(np.count_nonzero(warped&target)/np.count_nonzero(warped|target))
    for initial in list(candidates):
        try:
            _,inverse=cv2.findTransformECC(om.astype(np.float32)/255,nm.astype(np.float32)/255,
                cv2.invertAffineTransform(initial),cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,100,1e-6),None,5)
            m=cv2.invertAffineTransform(inverse)
            if np.linalg.det(m[:,:2])>0 and max(abs(m[0,1]),abs(m[1,0]))<.04:
                candidates.append(m)
        except cv2.error:pass
    scored=sorted([(score(m),m) for m in candidates],key=lambda x:-x[0])
    value,m=scored[0]
    full=(np.diag([1/os,1/os,1])@np.vstack((m,[0,0,1]))@np.diag([ns,ns,1]))[:2]
    return full,dict(iou=value,initial_iou=score(candidates[0]),fit='foreground_ECC_affine_verified_by_IoU')


def calibrate():
    shapes=json.loads((REPORT/'shape_matches.json').read_text(encoding='utf-8'))
    sifts={f['source']:f for e in json.loads((REPORT/'matches.json').read_text(encoding='utf-8')) for f in e['floors']}
    records=[];unmatched=[]
    for e in shapes:
        ranks=[f['ranking'][0] for f in e['floors']]
        ids=[Path(r['old']).stem.split('_')[1] for r in ranks]
        if len(set(ids))!=1 or min(r['iou'] for r in ranks)<.6:
            unmatched.append(e);continue
        floors=[]
        for f,r in zip(e['floors'],ranks):
            selected=next((s for s in sifts[f['source']]['ranking'] if s['old']==r['old']),None)
            matrix,quality=align(Path(f['source']),Path(r['old']),selected)
            floors.append(dict(source=f['source'],old=r['old'],new_to_old=matrix.tolist(),quality=quality,
                floor=Path(r['old']).stem.split('_')[-1]))
        records.append(dict(directory=e['directory'],program_id=ids[0],floors=floors))
        print(ids[0],[(f['floor'],round(f['quality']['iou'],4)) for f in floors],flush=True)
        (REPORT/'calibration.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    (REPORT/'unmatched.json').write_text(json.dumps(unmatched,ensure_ascii=False,indent=2),encoding='utf-8')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


VERSIONS={'lianghapi':('凉哈皮',),'zhanshi':('展十','速刷版'),'zhanshi_full_coffin':('展十','全棺版')}
NAMES={'b1':'负一楼','1st':'一楼','2nd':'二楼'}


def route_ink(route,version):
    from rebuild_phosphorosis_routes import semantic_ink
    mask=semantic_ink(route,'凉哈皮' if version=='lianghapi' else '展十')
    if version=='lianghapi':
        # These legacy sheets have smaller lettering than the new-mode sheets.
        # Group disconnected glyph strokes before filtering, then retain only
        # the original white pixels (not the dilated grouping mask).
        _,s,v=cv2.split(cv2.cvtColor(route,cv2.COLOR_BGR2HSV))
        white=((s<70)&(v>170)).astype(np.uint8)*255
        grouped=cv2.dilate(white,np.ones((3,3),np.uint8))
        n,labels,stats,_=cv2.connectedComponentsWithStats(grouped,8)
        selected=np.zeros(n,np.uint8)
        for i in range(1,n):
            x,y,w,h,area=stats[i]
            if area>=10 and w<=184 and h<=94 and max(w,h)/max(1,min(w,h))<=11:selected[i]=255
        mask|=white&selected[labels]
    return mask


def sample_ink(route,mask,template,new_to_old,record):
    """Compose new -> old -> author coordinates, including legacy map05 blend."""
    h,w=template.shape[:2]
    m=np.asarray(new_to_old,np.float64)
    if record.get('piecewise'):
        piece=record['piecewise'];top=np.asarray(piece['upper_matrix']);bottom=np.asarray(piece['lower_matrix'])
        yy,xx=np.indices((h,w),np.float32)
        ox=m[0,0]*xx+m[0,1]*yy+m[0,2];oy=m[1,0]*xx+m[1,1]*yy+m[1,2]
        start,end=piece['source_y_blend'];weight=np.clip((oy-start)/max(1e-6,end-start),0,1)
        mx=((1-weight)*top[0,0]+weight*bottom[0,0])*ox+(1-weight)*top[0,2]+weight*bottom[0,2]
        my=((1-weight)*top[1,1]+weight*bottom[1,1])*oy+(1-weight)*top[1,2]+weight*bottom[1,2]
        warp=lambda im:cv2.remap(im,mx.astype(np.float32),my.astype(np.float32),cv2.INTER_LINEAR)
        transform=dict(type='new_to_old_then_vertical_blend',new_to_old=m.tolist(),piecewise=piece)
    else:
        matrix=(np.vstack((np.asarray(record['matrix']),[0,0,1]))@np.vstack((m,[0,0,1])))[:2]
        warp=lambda im:cv2.warpAffine(im,matrix,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        transform=dict(type='affine',matrix=matrix.tolist())
    alpha=warp(mask)
    support=cv2.dilate(foreground(template),np.ones((3,3),np.uint8),iterations=100)
    alpha[support==0]=0
    ink=route.copy();ink[mask==0]=0;premul=warp(ink)
    a=alpha.astype(np.float32)/255.;color=np.zeros_like(premul);visible=alpha>0
    color[visible]=np.clip(premul[visible].astype(np.float32)/a[visible,None],0,255).astype(np.uint8)
    image=np.rint(template.astype(np.float32)*(1-a[:,:,None])+color.astype(np.float32)*a[:,:,None]).astype(np.uint8)
    assert np.array_equal(image[~visible],template[~visible])
    return image,np.dstack((color,alpha)),transform


def merge_vertical(images,number,label):
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',36)
    width=max(im.shape[1] for _,im in images)+40
    height=sum(im.shape[0]+60 for _,im in images)+85
    canvas=Image.new('RGB',(width,height),'#1b202b');draw=ImageDraw.Draw(canvas)
    draw.text((20,15),f'厄运之女 · 噩梦 {number} · {label}',font=font,fill='#edf0f4')
    matrices={};y=85
    for floor,im in images:
        draw.text((20,y),NAMES[floor],font=font,fill='#a8d7c0');y+=50
        x=(width-im.shape[1])//2
        canvas.paste(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)),(x,y))
        matrices[floor]=[[1,0,x],[0,1,y]];y+=im.shape[0]+10
    return cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR),matrices


def build():
    from rebuild_phosphorosis_routes import semantic_ink
    records=json.loads((REPORT/'calibration.json').read_text(encoding='utf-8'))
    latest={}
    for e in records:latest[e['program_id']]=e['directory']
    configs={v:json.loads((ROOT/f'config/nightmare_{v}_route_map_affines.json').read_text(encoding='utf-8-sig'))['maps'] for v in VERSIONS}
    manifest=[];mapping=[]
    DEST.mkdir(parents=True,exist_ok=True)
    for entry in sorted(records,key=lambda e:(e['program_id'],e['directory'])):
        mid=entry['program_id'];directory=Path(entry['directory']);date=directory.parent.parent.name
        main=latest[mid]==entry['directory']
        container=DEST if main else DEST/'历史版本'/f'{mid}_{date}'
        clean_dir=container/'编号后的干净模板底图'/mid
        clean_dir.mkdir(parents=True,exist_ok=True)
        floors={f['floor']:f for f in entry['floors']}
        for p in directory.glob('*.png'):
            shutil.copy2(p,clean_dir/p.name);assert sha(p)==sha(clean_dir/p.name)
        clean_images={f:imread_unicode(Path(item['source'])) for f,item in floors.items()}
        clean_combined,_=merge_vertical([(f,clean_images[f]) for f in ('2nd','1st','b1')],mid,'干净底图')
        imwrite_unicode(clean_dir/'三层纵向总览.png',clean_combined)
        mapping.append(dict(program_id=mid,source_directory=str(directory),date=date,
            status='main' if main else 'historical_variant',output=str(clean_dir),floors=entry['floors']))
        for version,parts in VERSIONS.items():
            target=container/'重绘路线图'
            for part in parts:target=target/part
            floor_dir=target/mid;floor_dir.mkdir(parents=True,exist_ok=True)
            route_record=configs[version][f'nightmare_{mid}_b1']
            route_path=ROOT/route_record['route_image'];route=imread_unicode(route_path)
            mask=route_ink(route,version)
            rebuilt=[];floor_records=[]
            for floor in ('2nd','1st','b1'):
                f=floors[floor];template=clean_images[floor];record=configs[version][f'nightmare_{mid}_{floor}']
                assert ROOT/record['route_image']==route_path
                image,layer,transform=sample_ink(route,mask,template,f['new_to_old'],record)
                output=floor_dir/(NAMES[floor]+'.png');overlay=floor_dir/(NAMES[floor]+'_路线层.png')
                imwrite_unicode(output,image);imwrite_unicode(overlay,layer)
                count=int(np.count_nonzero(layer[:,:,3]));assert count>100
                floor_records.append(dict(floor=floor,template=str(clean_dir/Path(f['source']).name),
                    template_sha256=sha(Path(f['source'])),old_template=f['old'],old_template_sha256=sha(f['old']),
                    output=str(output),layer=str(overlay),size=[template.shape[1],template.shape[0]],
                    new_to_old=f['new_to_old'],old_to_route=record['matrix'],new_to_author_route=transform,
                    new_to_rebuilt=[[1,0,0],[0,1,0]],annotation_pixels=count,registration=f['quality']))
                rebuilt.append((floor,image))
            overview,placements=merge_vertical(rebuilt,mid,' · '.join(parts))
            overview_path=target/(mid+'.png');imwrite_unicode(overview_path,overview)
            for f in floor_records:f['new_to_combined']=placements[f['floor']]
            result=dict(program_id=mid,version=version,date=date,status='main' if main else 'historical_variant',
                source_route=str(route_path),source_route_sha256=sha(route_path),source_directory=str(directory),
                overview=str(overview_path),floors=floor_records)
            (floor_dir/'仿射与重建记录.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            manifest.append(result)
            (DEST/'重建索引.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
            print('BUILT',mid,date,version,flush=True)
    unmatched=json.loads((REPORT/'unmatched.json').read_text(encoding='utf-8'))
    for e in unmatched:
        directory=Path(e['directory']);out=DEST/'未对应当前程序的历史底图'/directory.parent.parent.name/directory.parent.name
        out.mkdir(parents=True,exist_ok=True)
        for p in directory.glob('*.png'):shutil.copy2(p,out/p.name)
        mapping.append(dict(program_id=None,source_directory=str(directory),status='unmatched_historical',output=str(out)))
    (DEST/'编号对应表.json').write_text(json.dumps(mapping,ensure_ascii=False,indent=2),encoding='utf-8')
    with (DEST/'编号对应表.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['程序编号','原始目录','状态','整理后目录'])
        writer.writerows((e['program_id'],e['source_directory'],e['status'],e['output']) for e in mapping)


def place_clean_floor(canvas,template,matrix,piecewise):
    from rebuild_nightmare_zhanshi_map01 import place_template,structural_mask
    if not isinstance(piecewise,dict):
        place_template(canvas,template,matrix,None)
        return
    # Invert the continuous vertical blend; forward-warping disjoint strips
    # leaves sampling gaps between adjacent strips in the overview.
    top=np.asarray(piecewise['upper_matrix']);bottom=np.asarray(piecewise['lower_matrix'])
    start,end=piecewise['source_y_blend']
    ys=np.linspace(0,template.shape[0]-1,template.shape[0]*8)
    weight=np.clip((ys-start)/(end-start),0,1)
    target_y=((1-weight)*top[1,1]+weight*bottom[1,1])*ys+(1-weight)*top[1,2]+weight*bottom[1,2]
    assert np.all(np.diff(target_y)>0)
    source_y=np.interp(np.arange(canvas.shape[0]),target_y,ys,left=-10000,right=-10000)
    weight=np.clip((source_y-start)/(end-start),0,1)
    scale=(1-weight)*top[0,0]+weight*bottom[0,0]
    shift=(1-weight)*top[0,2]+weight*bottom[0,2]
    mx=((np.arange(canvas.shape[1])[None,:]-shift[:,None])/scale[:,None]).astype(np.float32)
    my=np.broadcast_to(source_y[:,None],mx.shape).astype(np.float32)
    warped=cv2.remap(template,mx,my,cv2.INTER_LINEAR)
    mask=cv2.remap(structural_mask(template),mx,my,cv2.INTER_NEAREST)
    canvas[mask>0]=warped[mask>0]


def verify_and_review():
    from rebuild_phosphorosis_routes import semantic_ink
    from rebuild_nightmare_zhanshi_map01 import place_template
    records=json.loads((DEST/'重建索引.json').read_text(encoding='utf-8'))
    assert len(records)==87
    configs={v:json.loads((ROOT/f'config/nightmare_{v}_route_map_affines.json').read_text(encoding='utf-8-sig'))['maps'] for v in VERSIONS}
    count=0;minimum_iou=1
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23)
    review=DEST/'验收预览';review.mkdir(exist_ok=True)
    for record in records:
        route=imread_unicode(Path(record['source_route']));canvas=np.zeros_like(route)
        assert sha(record['source_route'])==record['source_route_sha256']
        for f in record['floors']:
            template=imread_unicode(Path(f['template']));output=imread_unicode(Path(f['output']))
            layer=cv2.imdecode(np.fromfile(f['layer'],np.uint8),cv2.IMREAD_UNCHANGED)
            assert template.shape==output.shape and layer.shape[:2]==template.shape[:2]
            assert sha(f['template'])==f['template_sha256'] and sha(f['old_template'])==f['old_template_sha256']
            a=layer[:,:,3].astype(np.float32)/255.
            expected=np.rint(template.astype(np.float32)*(1-a[:,:,None])+layer[:,:,:3].astype(np.float32)*a[:,:,None]).astype(np.uint8)
            assert np.array_equal(expected,output)
            assert np.array_equal(output[a==0],template[a==0])
            assert np.count_nonzero(a)>100
            count+=1;minimum_iou=min(minimum_iou,f['registration']['iou'])
            # Rebuild original author arrangement too, so cross-floor guides and
            # labels outside a tight clean-template canvas remain readable.
            old=imread_unicode(Path(f['old_template']))
            visible=template.copy();visible[foreground(template)==0]=0
            in_old=cv2.warpAffine(visible,np.asarray(f['new_to_old']),(old.shape[1],old.shape[0]))
            entry=configs[record['version']][f"nightmare_{record['program_id']}_{f['floor']}"]
            place_clean_floor(canvas,in_old,np.asarray(entry['matrix']),entry.get('piecewise'))
        mask=route_ink(route,record['version'])
        canvas[mask>0]=route[mask>0]
        # Keep an explicit program-number banner separate from old author labels.
        pil=Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(pil)
        title=f"程序编号 {record['program_id']} · "+' · '.join(VERSIONS[record['version']])
        draw.rectangle((0,0,min(pil.width,800),42),fill='#18232d');draw.text((10,5),title,font=font,fill='white')
        author_path=Path(record['overview']).with_stem(record['program_id']+'_作者布局')
        imwrite_unicode(author_path,cv2.cvtColor(np.asarray(pil),cv2.COLOR_RGB2BGR))
        record['author_overview']=str(author_path)
        (Path(record['floors'][0]['output']).parent/'仿射与重建记录.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
        print('VERIFIED',record['program_id'],record['date'],record['version'],flush=True)
    (DEST/'重建索引.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    for version in VERSIONS:
        group=[r for r in records if r['version']==version and r['status']=='main']
        assert len(group)==28
        for start in range(0,len(group),7):
            subset=group[start:start+7];board=Image.new('RGB',(1350,len(subset)*300+50),'#17202a');draw=ImageDraw.Draw(board)
            draw.text((15,8),' · '.join(VERSIONS[version])+' | 每行：二楼 / 一楼 / 地下室',font=font,fill='white')
            for i,r in enumerate(subset):
                y=50+i*300;draw.text((10,y),'程序 '+r['program_id'],font=font,fill='#c3ddc7')
                for j,f in enumerate(r['floors']):
                    pic=Image.open(f['output']);pic.thumbnail((430,264))
                    board.paste(pic,(j*450+(450-pic.width)//2,y+33))
            board.save(review/f"{version}_{subset[0]['program_id']}-{subset[-1]['program_id']}.jpg",quality=95)
    summary=dict(main_maps=28,versions=3,main_route_sets=84,historical_route_sets=3,
        verified_floor_images=count,min_structure_iou=minimum_iou,unmatched_historical_directories=1)
    (DEST/'校验报告.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary))


def refresh_labels():
    records=json.loads((DEST/'重建索引.json').read_text(encoding='utf-8'))
    config=json.loads((ROOT/'config/nightmare_lianghapi_route_map_affines.json').read_text(encoding='utf-8-sig'))['maps']
    for record in records:
        if record['version']!='lianghapi':continue
        route=imread_unicode(Path(record['source_route']));mask=route_ink(route,'lianghapi');rebuilt=[]
        for f in record['floors']:
            template=imread_unicode(Path(f['template']))
            entry=config[f"nightmare_{record['program_id']}_{f['floor']}"]
            image,layer,_=sample_ink(route,mask,template,f['new_to_old'],entry)
            imwrite_unicode(Path(f['output']),image);imwrite_unicode(Path(f['layer']),layer)
            f['annotation_pixels']=int(np.count_nonzero(layer[:,:,3]));f['label_mask_version']=2
            a=layer[:,:,3].astype(np.float32)/255.
            expected=np.rint(template.astype(np.float32)*(1-a[:,:,None])+layer[:,:,:3].astype(np.float32)*a[:,:,None]).astype(np.uint8)
            assert np.array_equal(image,expected) and np.array_equal(image[a==0],template[a==0])
            rebuilt.append((f['floor'],image))
        overview,_=merge_vertical(rebuilt,record['program_id'],'凉哈皮');imwrite_unicode(Path(record['overview']),overview)
        if record.get('author_overview'):
            author=imread_unicode(Path(record['author_overview']));safe=mask.copy();safe[:42]=0
            author[safe>0]=route[safe>0];imwrite_unicode(Path(record['author_overview']),author)
        (Path(record['floors'][0]['output']).parent/'仿射与重建记录.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
        print('LABELS',record['program_id'],record['date'],flush=True)
    (DEST/'重建索引.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    summary=json.loads((DEST/'校验报告.json').read_text(encoding='utf-8'))
    summary['small_label_refresh_verified_floors']=87
    (DEST/'校验报告.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')


def refresh_previews():
    records=json.loads((DEST/'重建索引.json').read_text(encoding='utf-8'))
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23)
    for record in records:
        if record['program_id']!='05' or record['version']=='lianghapi':continue
        config=json.loads((ROOT/f"config/nightmare_{record['version']}_route_map_affines.json").read_text(encoding='utf-8-sig'))['maps']
        route=imread_unicode(Path(record['source_route']));canvas=np.zeros_like(route)
        for f in record['floors']:
            template=imread_unicode(Path(f['template']));old=imread_unicode(Path(f['old_template']))
            visible=template.copy();visible[foreground(template)==0]=0
            in_old=cv2.warpAffine(visible,np.asarray(f['new_to_old']),(old.shape[1],old.shape[0]))
            entry=config[f"nightmare_05_{f['floor']}"]
            place_clean_floor(canvas,in_old,np.asarray(entry['matrix']),entry.get('piecewise'))
        mask=route_ink(route,record['version']);canvas[mask>0]=route[mask>0]
        pil=Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(pil)
        draw.rectangle((0,0,min(pil.width,800),42),fill='#18232d')
        draw.text((10,5),'程序编号 05 · '+' · '.join(VERSIONS[record['version']]),font=font,fill='white')
        imwrite_unicode(Path(record['author_overview']),cv2.cvtColor(np.asarray(pil),cv2.COLOR_RGB2BGR))
        print('OVERVIEW',record['version'],flush=True)
    group=[r for r in records if r['version']=='lianghapi' and r['status']=='main']
    for start in range(0,len(group),7):
        subset=group[start:start+7];board=Image.new('RGB',(1350,len(subset)*300+50),'#17202a');draw=ImageDraw.Draw(board)
        draw.text((15,8),'凉哈皮 | 每行：二楼 / 一楼 / 地下室',font=font,fill='white')
        for i,r in enumerate(subset):
            y=50+i*300;draw.text((10,y),'程序 '+r['program_id'],font=font,fill='#c3ddc7')
            for j,f in enumerate(r['floors']):
                pic=Image.open(f['output']);pic.thumbnail((430,264))
                board.paste(pic,(j*450+(450-pic.width)//2,y+33))
        board.save(DEST/'验收预览'/f"lianghapi_{subset[0]['program_id']}-{subset[-1]['program_id']}.jpg",quality=95)
    summary=json.loads((DEST/'校验报告.json').read_text(encoding='utf-8'))
    summary['piecewise_overviews_continuous_resampling']=2
    (DEST/'校验报告.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')


def identify():
    REPORT.mkdir(parents=True,exist_ok=True)
    old=[]
    for path in sorted(OLD.glob('*.png')):
        im=read(path,850);pts,des=features(im)
        index=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=65));index.add([des]);index.train()
        old.append((path,im.shape[:2],pts,index))
    records=[]
    for directory in sorted(SOURCE.rglob('default-with-background')):
        floors=[]
        for path in sorted(directory.glob('floor-*.png')):
            im=read(path,850);pts,des=features(im)
            ranks=[]
            for oldpath,shape,op,index in old:
                m=match(pts,des,op,index)
                m.update(old=str(oldpath),old_shape=shape)
                ranks.append(m)
            ranks.sort(key=lambda r:-r['inliers'])
            floors.append(dict(source=str(path),shape=im.shape[:2],ranking=ranks[:6]))
        records.append(dict(directory=str(directory),floors=floors))
        print(str(directory.relative_to(SOURCE)).encode('ascii','backslashreplace').decode(),
            [(Path(f['ranking'][0]['old']).stem,f['ranking'][0]['inliers']) for f in floors],flush=True)
        (REPORT/'matches.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    if '--shape' in sys.argv:shape_identify()
    elif '--calibrate' in sys.argv:calibrate()
    elif '--build' in sys.argv:build()
    elif '--verify' in sys.argv:verify_and_review()
    elif '--refresh-labels' in sys.argv:refresh_labels()
    elif '--refresh-previews' in sys.argv:refresh_previews()
    else:identify()
