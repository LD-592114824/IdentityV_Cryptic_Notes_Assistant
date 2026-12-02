"""Offline GUI-call replay of supplied screenshots; never sends game input."""
from pathlib import Path
import argparse
import json
import sys
import types
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import gui
from src.capture import CaptureTarget
from src.recognition_profiles import get_recognition_profile
from src.utils import imread_unicode, imwrite_unicode


class FloorReadComplete(Exception):
    pass


def packaged_methods(executable):
    from PyInstaller.archive.readers import CArchiveReader
    archive = CArchiveReader(str(executable)).open_embedded_archive('PYZ.pyz')
    module = archive.extract('src.gui')
    cls = next(c for c in module.co_consts if getattr(c,'co_name','')=='GameMapIdentifierGUI')
    methods = {}
    for name in ('_capture_alignment_roi', '_capture_and_run_semantic_cv_location'):
        code = next(c for c in cls.co_consts if getattr(c,'co_name','')==name)
        function = types.FunctionType(code, vars(gui), name)
        function.__kwdefaults__ = getattr(gui.GameMapIdentifierGUI,name).__kwdefaults__
        methods[name] = function
    return methods


def replay(image, app, profile, size, origin, methods=None):
    width,height = size
    scale=min(width/2560,height/1440)
    cw,ch=round(2560*scale),round(1440*scale)
    canvas=np.zeros((height,width,3),np.uint8)
    ox,oy=(width-cw)//2,(height-ch)//2
    canvas[oy:oy+ch,ox:ox+cw]=cv2.resize(image,(cw,ch))
    target=CaptureTarget(*origin,width,height,'game_client','第五人格')
    output=dict(profile=profile,client_size=list(size),origin=list(origin))
    backend=types.SimpleNamespace(
        project_config=types.SimpleNamespace(app=app),
        recognition_profile=get_recognition_profile(profile),
        _active_route_overlay_request_id=1,
        _active_route_layout_id=lambda:'offline_floor_audit',
        _active_floor_suffix=get_recognition_profile(profile).entry_floor,
        raw_panel=types.SimpleNamespace(set_image=lambda image:None),
        roi_panel=types.SimpleNamespace(set_image=lambda image:None),
        _set_main_alignment_preview=lambda image:None)
    methods=methods or {n:getattr(gui.GameMapIdentifierGUI,n) for n in
        ('_capture_alignment_roi','_capture_and_run_semantic_cv_location')}
    backend._capture_alignment_roi=types.MethodType(methods['_capture_alignment_roi'],backend)
    original=gui.detect_open_map_floor

    def read(roi, **kwargs):
        output['roi']=roi.copy()
        output['capture_roi']=list(backend.last_alignment_capture.roi)
        details=kwargs.setdefault('debug_details',{})
        try:
            floor,margin,*_=original(roi,**kwargs)
            output.update(floor=floor,margin=margin)
        except ValueError as exc:
            output.update(floor=None,error=str(exc))
        output['details']=details
        raise FloorReadComplete()

    def grab(rect):
        x,y,w,h=rect
        return canvas[y-origin[1]:y-origin[1]+h,x-origin[0]:x-origin[0]+w].copy()
    with patch('src.location_capture.resolve_game_capture_target',return_value=target), \
         patch('src.location_capture.grab_screen_roi',side_effect=grab), \
         patch('src.gui.detect_open_map_floor',side_effect=read):
        try: methods['_capture_and_run_semantic_cv_location'](backend,None)
        except FloorReadComplete: pass
    return output


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--nightmare',type=Path,required=True)
    parser.add_argument('--difficulty',type=Path,required=True)
    parser.add_argument('--old-install',type=Path,required=True)
    parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    app=json.loads((ROOT/'config/config.json').read_text(encoding='utf-8-sig'))
    old_app=json.loads((args.old_install/'config/config.json').read_text(encoding='utf-8-sig'))
    release_app=json.loads((args.release/'config/config.json').read_text(encoding='utf-8-sig'))
    old_methods=packaged_methods(args.old_install/'GameMapIdentifier.exe')
    release_methods=packaged_methods(args.release/'GameMapIdentifier.exe')
    report={}
    board=Image.new('RGB',(1500,900),'#111b22')
    draw=ImageDraw.Draw(board)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
    small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    draw.text((28,15),'实际 GUI 截图 → 楼层识别调用链回放（原图 2560 × 1440）',font=font,fill='white')
    for row,(profile,expected) in enumerate((('nightmare','2nd'),('difficulty','1st'))):
        image=imread_unicode(getattr(args,profile))
        assert image.shape[:2]==(1440,2560)
        current=replay(image,app,profile,(2560,1440),(0,0))
        released=replay(image,release_app,profile,(2560,1440),(0,0),release_methods)
        old=replay(image,old_app,profile,(2560,1440),(0,0),old_methods)
        assert current['floor']==released['floor']==expected
        assert old['floor'] is None, old
        sizes=[]
        for size in ((1280,720),(1536,864),(1920,1080),(2048,1152),(2560,1440),(2560,1600),(3440,1440)):
            result=replay(image,app,profile,size,(-120,75))
            assert result['floor']==expected and result['margin']>50,result
            result.pop('roi')
            sizes.append(result)
        y=75+row*410
        title='噩梦：二楼' if profile=='nightmare' else '困难：一楼'
        draw.text((28,y),title,font=font,fill='#b4dccb')
        display=image.copy()
        for box in current['details']['tab_boxes'].values():
            x0,y0,x1,y1=box
            cv2.rectangle(display,(830+x0,41+y0),(830+x1,41+y1),(120,255,160),3)
        preview=Image.fromarray(cv2.cvtColor(display,cv2.COLOR_BGR2RGB))
        preview.thumbnail((590,340))
        board.paste(preview,(28,y+42))
        for col,(label,data) in enumerate((('1.0.13 已安装旧版',old),('2.0.0 发布包 / 当前开发端',current))):
            x=650+col*420
            draw.text((x,y),label,font=small,fill='white')
            boxes=data['details']['tab_boxes']
            x0=min(v[0] for v in boxes.values());y0=min(v[1] for v in boxes.values())
            x1=max(v[2] for v in boxes.values());y1=max(v[3] for v in boxes.values())
            roi=data['roi']
            crop=Image.fromarray(cv2.cvtColor(roi[y0:y1,x0:x1],cv2.COLOR_BGR2RGB))
            crop.thumbnail((350,260))
            board.paste(crop,(x,y+42))
            result_text=(f"识别成功，亮度分差 {data['margin']:.2f}" if data['floor'] else '识别失败：仍在采样旧横向区域')
            draw.text((x,y+315),result_text,font=small,fill='#b4dccb' if data['floor'] else '#efa18e')
        for name,data in (('development',current),('release_2_0_0',released),('installed_1_0_13',old)):
            imwrite_unicode(args.output/f'{profile}_{name}_roi.png',data.pop('roi'))
        report[profile]=dict(development=current,release_2_0_0=released,installed_1_0_13=old,resolutions=sizes)
    board.save(args.output/'comparison.png')
    (args.output/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:{n:report[k][n].get('floor') for n in ('development','release_2_0_0','installed_1_0_13')} for k in report},ensure_ascii=False))


if __name__=='__main__':main()
