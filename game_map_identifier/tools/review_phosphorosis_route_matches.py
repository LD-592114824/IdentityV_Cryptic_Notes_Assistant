"""Make visual contact sheets of matched -2 floor geometry, without modifying originals."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from match_phosphorosis_route_files import OUT,read

rows=json.loads((OUT/'matches.json').read_text(encoding='utf-8'))
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',14)
for author in ['凉哈皮','展十']:
    for difficulty in ['困难','噩梦']:
        group=sorted([r for r in rows if r['author']==author and r['difficulty']==difficulty],key=lambda r:r['ranking'][0]['number'])
        board=Image.new('RGB',(1440,80+((len(group)+2)//3)*265),'#121b25')
        draw=ImageDraw.Draw(board)
        draw.text((20,15),f'{difficulty} · {author} | 左：干净底图 / 右：路线图对应负二层',font=font,fill='white')
        for i,r in enumerate(group):
            best=r['ranking'][0];f=next(f for f in best['floors'] if f['floor']==3)
            template=read(Path(f['template']),850);route=read(Path(r['source']),2400)
            aligned=cv2.warpAffine(route,np.asarray(f['matrix']), (template.shape[1],template.shape[0]),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            x=(i%3)*480;y=65+(i//3)*265
            draw.text((x+10,y),f"底图 {best['number']} · 匹配点 {best['score']} / 次选 {r['ranking'][1]['score']}",font=font,fill='#a4e3c1')
            for j,im in enumerate((template,aligned)):
                pic=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));pic.thumbnail((224,220))
                board.paste(pic,(x+10+j*230+(224-pic.width)//2,y+33))
        board.save(OUT/f'review_{difficulty}_{author}.jpg',quality=92)
print('contact sheets ready')
