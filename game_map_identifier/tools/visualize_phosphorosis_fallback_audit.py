"""Show other historical ROI frames that trigger the removed fallback policy."""
from pathlib import Path
import json
import math
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/phosphorosis_strict_anchor_20261106'
rows=json.loads((OUT/'historical_audit.json').read_text(encoding='utf-8'))
rows=[r for r in rows if r['name']!='entrance_unknown_b1' and r.get('details',{}).get('entrance_anchor',{}).get('fallback')]
font=lambda n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)

def info(r):
    loc=r['details']['entrance_local_results']
    ranked=sorted([(k,v) for k,v in loc.items() if v['top_k_candidates']],
        key=lambda kv:(-kv[1]['top_k_candidates'][0]['score'],kv[0]))
    best=ranked[0] if ranked else None
    return (f"局部最高 {best[1]['top_k_candidates'][0]['score']:.2%} · 候选{best[0].split('/')[2]}" if best else '局部窗口内无有效候选'),best

def card(r,width,height):
    im=Image.new('RGB',(width,height),(23,32,43));d=ImageDraw.Draw(im)
    time=r['name'].split('_')[1];time=f'{time[:2]}:{time[2:4]}:{time[4:]}'
    a=r['details']['entrance_anchor'];bbox=a['detections'][0]['bbox'];confidence=a['detections'][0]['confidence']
    subtitle,best=info(r)
    d.text((16,10),time+'  历史困难库回放',font=font(20 if width<600 else 24),fill=(230,238,246))
    d.text((16,43),f'YOLO {confidence:.2%}  |  '+subtitle,font=font(15 if width<600 else 20),fill=(239,198,123))
    raw=Image.open(r['path']).convert('RGB')
    # Display crop contains the exact matching crop and detected entrance.
    local=r['details']['entrance_local_results'];b=next(iter(local.values()))['observation_bbox'];x,y,w,h=b
    crop=(max(0,int(min(x,bbox[0])-20)),max(0,int(min(y,bbox[1])-20)),
          min(raw.width,int(max(x+w,bbox[2])+20)),min(raw.height,int(max(y+h,bbox[3])+20)))
    display=raw.crop(crop);scale=min((width-32)/display.width,(height-130)/display.height)
    display=display.resize((round(display.width*scale),round(display.height*scale)),Image.Resampling.LANCZOS)
    pd=ImageDraw.Draw(display)
    box=[(bbox[0]-crop[0])*scale,(bbox[1]-crop[1])*scale,(bbox[2]-crop[0])*scale,(bbox[3]-crop[1])*scale]
    pd.rectangle(box,outline=(52,242,173),width=2 if width<600 else 3)
    im.paste(display,(16+(width-32-display.width)//2,87))
    d.text((16,height-34),'旧回退：'+('得分低于45%' if best else '没有有效候选'),font=font(17 if width<600 else 21),fill=(187,201,217))
    return im

cols=4;cw,ch=450,430
gallery=Image.new('RGB',(cols*cw+40,math.ceil(len(rows)/cols)*ch+125),(12,19,27))
gd=ImageDraw.Draw(gallery);gd.text((22,14),'其他20张会触发旧回退策略的历史ROI',font=font(29),fill='white')
gd.text((22,60),'16张低分、4张无候选；绿色框为YOLO入口。连续采样，记录选择困难库，地图真值未确认。',font=font(21),fill=(183,201,217))
for i,r in enumerate(rows):gallery.paste(card(r,cw-12,ch-12),(20+(i%cols)*cw,110+(i//cols)*ch))
gallery.save(OUT/'other_20_samples.png')
selected=[rows[0],next(r for r in rows if r['details']['entrance_anchor']['fallback_reason']=='no_candidate')]
detail=Image.new('RGB',(1580,850),(12,19,27));dd=ImageDraw.Draw(detail)
dd.text((24,16),'两种旧回退情况｜检测到了入口，CV局部结果不同',font=font(28),fill='white')
dd.text((24,61),'根据历史ROI离线复现；按当时记录的困难模板库，不代表已确认地图编号。',font=font(20),fill=(180,199,215))
for i,r in enumerate(selected):detail.paste(card(r,758,718),(24+i*782,105))
detail.save(OUT/'representative_samples.png')
(OUT/'sample_index.json').write_text(json.dumps([dict(name=r['name'],path=r['path'],reason=r['details']['entrance_anchor']['fallback_reason'],summary=info(r)[0]) for r in rows],ensure_ascii=False,indent=2),encoding='utf-8')
print('saved',len(rows))
