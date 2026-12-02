"""Verify output geometry/base preservation and make floor review sheets."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from rebuild_phosphorosis_routes import DEST,REPORT,read

records=json.loads((REPORT/'rebuild_manifest.json').read_text(encoding='utf-8'))
assert len(records)==56
checks=[]
for entry in records:
    assert hashlib.sha256(Path(entry['source']).read_bytes()).hexdigest()==entry['source_sha256']
    for floor in entry['floors']:
        clean=read(Path(floor['template_file']),100000)
        result=read(Path(floor['output']),100000)
        assert clean.shape==result.shape
        if floor['game_floor']==-4:
            assert np.array_equal(clean,result)
            continue
        layer=cv2.imdecode(np.fromfile(floor['overlay'],np.uint8),cv2.IMREAD_UNCHANGED)
        assert layer.shape[:2]==clean.shape[:2] and layer.shape[2]==4
        alpha=layer[:,:,3].astype(np.float32)/255
        expected=np.rint(clean.astype(np.float32)*(1-alpha[:,:,None])+layer[:,:,:3].astype(np.float32)*alpha[:,:,None]).astype(np.uint8)
        assert np.array_equal(result,expected)
        assert np.array_equal(result[alpha==0],clean[alpha==0])
        assert hashlib.sha256(Path(floor['template_file']).read_bytes()).hexdigest()==floor['template_sha256']
        hue,sat,val=cv2.split(cv2.cvtColor(layer[:,:,:3],cv2.COLOR_BGR2HSV))
        red=((hue<=10)|(hue>=170))&(sat>120)&(val>110)&(alpha>.5)
        red_pixels=int(np.count_nonzero(red))
        assert red_pixels>50,(entry['number'],entry['author'],floor['game_floor'])
        checks.append(dict(author=entry['author'],difficulty=entry['difficulty'],number=entry['number'],
            floor=floor['game_floor'],red_route_pixels=red_pixels,clean_pixels_unchanged=True,size=floor['size']))
preview=DEST/'验收总览';preview.mkdir(exist_ok=True)
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
for author in ['凉哈皮','展十']:
    for difficulty in ['困难','噩梦']:
        group=sorted([r for r in records if r['author']==author and r['difficulty']==difficulty],key=lambda r:r['number'])
        for start in range(0,len(group),5):
            page=group[start:start+5]
            board=Image.new('RGB',(1080,len(page)*300+55),'#151d27');draw=ImageDraw.Draw(board)
            draw.text((15,10),f'{difficulty} · {author} · 干净底图重建 | 从左到右：负1、负2、负3层',font=font,fill='white')
            for row,entry in enumerate(page):
                y=55+row*300;draw.text((10,y),f"底图 {entry['number']}",font=font,fill='#b9d6bd')
                for col,floor in enumerate(entry['floors'][:3]):
                    pic=Image.open(floor['output']);pic.thumbnail((340,265))
                    board.paste(pic,(col*360+(360-pic.width)//2,y+28))
            board.save(preview/f"{difficulty}_{author}_{page[0]['number']}-{page[-1]['number']}.jpg",quality=93)
summary=dict(route_sets=len(records),annotated_floors=len(checks),unannotated_floor4=56,checks=checks)
(preview/'校验结果.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
(DEST/'重建索引.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k!='checks'}))
