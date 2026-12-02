"""Install user-approved rebuilt sheets and observed-pair affines, with backup."""
from pathlib import Path
import json,hashlib,shutil
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
RUN=Path(r'D:\IVH\deployment_runs\nightmare_routes_14_27_20261002')
REVIEW=ROOT/'assets/debug/nightmare14_27_improved_point_pair_affines'
DIRECTORIES={'lianghapi':'nightmare_route_maps_lianghapi_rebuilt',
    'zhanshi_fast':'nightmare_route_maps_zhanshi_rebuilt',
    'zhanshi_full':'nightmare_route_maps_zhanshi_full_coffin_rebuilt'}
CONFIGS={'lianghapi':'nightmare_lianghapi_route_map_affines.json',
    'zhanshi_fast':'nightmare_zhanshi_route_map_affines.json',
    'zhanshi_full':'nightmare_zhanshi_full_coffin_route_map_affines.json'}
FOLDERS=[Path(r'C:\Users\LD\Desktop\重建路线图_14-21_结构配准改进'),Path(r'C:\Users\LD\Desktop\9.30噩梦更新\重建路线图_22-27_结构配准改进')]

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def backup(p):
    p=p.resolve();assert p.is_relative_to(ROOT.resolve())
    dst=RUN/'backup'/p.relative_to(ROOT)
    if p.exists() and not dst.exists():
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
        assert sha(dst)==sha(p)
def loadimg(path):return cv2.imdecode(np.fromfile(path,dtype='uint8'),cv2.IMREAD_COLOR)
def saveimg(path,im):
    path.parent.mkdir(parents=True,exist_ok=True);ok,buf=cv2.imencode('.png',im);assert ok;buf.tofile(path)

def main():
    acceptance=read(REVIEW/'alignment_acceptance.json')
    assert acceptance['summary']['total_matrices']==252 and not acceptance['summary']['failed_checks']
    approved=list(read(REVIEW/'affine_candidates.json')['maps'].values())
    combined=[r for r in approved if r['target_format']=='combined'];assert len(combined)==126
    originals={}
    for folder in FOLDERS:
        for r in read(folder/'重建配准记录.json'):originals[(r['version'],r['map_number'],r['floor'])]=r
    oldcfg={v:read(ROOT/'config'/name) for v,name in CONFIGS.items()}
    newcfg={v:json.loads(json.dumps(c)) for v,c in oldcfg.items()}
    config=read(ROOT/'config/config.json')
    pending=[];files={};cropped=[]
    for r in combined:
        v,n,floor=r['version'],r['map_number'],r['floor'];mid=r['runtime_map_id']
        source=Path(r['route_image']);assert sha(source)==r['source_sha256']['route']
        native=ROOT.parent/'game_map_localizer/templates_nightmare_clean'/f'{mid}.png'
        approved_template=Path(r['template_image'])
        assert sha(approved_template)==r['source_sha256']['template']
        assert np.array_equal(loadimg(native),loadimg(approved_template)),f'current clean template pixels changed: {mid}'
        target=Path('assets')/DIRECTORIES[v]/f'{n}.png'
        staged=RUN/'staging'/target;staged.parent.mkdir(parents=True,exist_ok=True)
        if target not in files:shutil.copy2(source,staged);files[target]=sha(staged)
        image=loadimg(staged);matrix=np.array(r['matrix'],float)
        entry={'route_image':target.as_posix(),'template_image':f'../game_map_localizer/templates_nightmare_clean/{mid}.png',
            'matrix':matrix.tolist(),'inverse_matrix':r['inverse_matrix'],
            'matrix_direction':'clean_template_xy_to_rebuilt_combined_route_xy',
            'route_size':[image.shape[1],image.shape[0]],'template_points':r['template_points'],
            'route_points':r['route_points'],'metrics':r['metrics'],
            'fit_model':'full_affine_from_28_distributed_observed_point_pairs',
            'source':'user_approved_improved14_27_calibration_20261002','visual_review_approved':True,
            'source_sha256':r['source_sha256'],'runtime_template_sha256':sha(native)}
        if v=='lianghapi':
            original=originals[(v,n,floor)]
            x0,y0,x1,y1=map(int,original['combined_floor_bounds_in_source'])
            y0-=original['combined_source_crop_y'];y1-=original['combined_source_crop_y']
            padding=max(0,int(config.get('nightmare_lianghapi_single_floor_crop_padding',16)))
            x0=max(0,x0-padding);y0=max(0,y0-padding)
            x1=min(image.shape[1],x1+padding+1);y1=min(image.shape[0],y1+padding+1)
            assert x1>x0 and y1>y0
            # Lossless slicing only: no resampling, recoloring, or independent
            # reconstruction. The live GUI also crops after drawing markers.
            single=image[y0:y1,x0:x1].copy()
            single_target=Path('assets')/DIRECTORIES[v]/'single'/f'{mid}.png'
            saveimg(RUN/'staging'/single_target,single);files[single_target]=sha(RUN/'staging'/single_target)
            cropped_matrix=matrix.copy();cropped_matrix[:,2]-=[x0,y0]
            cropped_points=np.array(r['route_points'])-[x0,y0]
            assert ((cropped_points>=[0,0])&(cropped_points<[x1-x0,y1-y0])).all()
            entry.update(single_floor_crop_rect=[x0,y0,x1-x0,y1-y0],
                single_floor_image=single_target.as_posix(),single_floor_matrix=cropped_matrix.tolist(),
                single_floor_route_points=cropped_points.tolist(),single_floor_source='pixel_crop_of_installed_combined_png')
            cropped.append({'map_id':mid,'crop_rect':entry['single_floor_crop_rect'],'image':str(single_target),
                'matrix':cropped_matrix.tolist(),'exact_crop':True})
        newcfg[v]['maps'][mid]=entry
        pending.append({'version':v,'map_id':mid,'matrix':r['matrix'],'route_image':target.as_posix()})
    assert len(files)==84 and len(cropped)==42
    # Layouts 22-27 now have reviewed route sets; retain any unrelated staging.
    released={f'nightmare_{n}' for n in range(14,28)}
    config['nightmare_clean_template_only_layouts']=[x for x in config.get('nightmare_clean_template_only_layouts',[]) if x not in released]
    for v,name in CONFIGS.items():
        newcfg[v]['updated_at']='2026-10-02'
        write(RUN/'staging/config'/name,newcfg[v])
        for key,entry in oldcfg[v]['maps'].items():
            number=int(key.split('_')[1])
            if not 14<=number<=27:assert newcfg[v]['maps'][key]==entry
    write(RUN/'staging/config/config.json',config)
    write(RUN/'staged_manifest.json',{'files':{str(k):v for k,v in files.items()},'matrices':pending,'crops':cropped})
    # Back up all competing extension names before replacing: runtime resolver
    # prefers JPG, so leaving an older JPG next to the new PNG would load it.
    for v,directory in DIRECTORIES.items():
        for n in range(14,28):
            for ext in ('.jpg','.jpeg','.png'):
                p=ROOT/'assets'/directory/f'{n}{ext}'
                backup(p)
        for n in range(14,28):
            for ext in ('.jpg','.jpeg'):
                p=(ROOT/'assets'/directory/f'{n}{ext}').resolve()
                assert p.is_relative_to((ROOT/'assets'/directory).resolve())
                if p.exists():
                    assert sha(RUN/'backup'/p.relative_to(ROOT))==sha(p)
                    p.unlink()
    for relative,expected in files.items():
        dst=ROOT/relative;backup(dst);dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(RUN/'staging'/relative,dst);assert sha(dst)==expected
    for name in (*CONFIGS.values(),'config.json'):
        dst=ROOT/'config'/name;backup(dst);shutil.copy2(RUN/'staging/config'/name,dst)
    # Review contact sheet of the exact deployed crops.
    canvas=Image.new('RGB',(2800,2040),'#141b24');draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',19)
    draw.text((15,10),'凉哈皮14–27号正式单图 · 全部由已安装三图直接裁剪',font=font,fill='white')
    for i,n in enumerate(range(14,28)):
        for j,floor in enumerate(('2nd','1st','b1')):
            im=Image.open(ROOT/'assets'/DIRECTORIES['lianghapi']/'single'/f'nightmare_{n}_{floor}.png').convert('RGB')
            im.thumbnail((388,294));x=(i%7)*400;y=55+(i//7)*990+j*330
            canvas.paste(im,(x+(400-im.width)//2,y+27));draw.text((x+10,y),f'{n}号 {floor}',font=font,fill='white')
    canvas.save(RUN/'凉哈皮单图_三图裁剪验收.jpg',quality=94)
    write(RUN/'installation.json',{'success':True,'combined_images':42,'lianghapi_single_crops':42,
        'runtime_affines':126,'backup':str(RUN/'backup'),'released_layouts':sorted(released),
        'source_calibration':str(REVIEW/'affine_candidates.json'),'installed_files_sha256':{str(k):v for k,v in files.items()}})
    print('INSTALLED 42 combined sheets, 42 exact Lianghapi crops, 126 full affines',flush=True)

if __name__=='__main__':main()
