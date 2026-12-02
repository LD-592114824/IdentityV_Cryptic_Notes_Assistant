"""Offline evaluation against local historical author sheets and native layers."""
from pathlib import Path
import argparse
import json
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.route_reconstruction import template_catalog,read_image,reconstruct,export_result,write_image


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    ph=json.loads(Path('C:/Users/LD/Desktop/磷光症/重建路线图/重建索引.json').read_text(encoding='utf8'))
    mi=json.loads(Path('C:/Users/LD/Desktop/厄运之女/噩梦重建成果/重建索引.json').read_text(encoding='utf8'))
    cases=[]
    for difficulty in ['困难','噩梦']:
        for author in ['凉哈皮','展十']:
            row=next(x for x in ph if x['difficulty']==difficulty and x['author']==author)
            f=row['floors'][0];mode='phosphorosis-'+('difficulty' if difficulty=='困难' else 'nightmare')
            cases.append(dict(mode=mode,number=row['number'],floor=str(f['game_floor']),author=author,
                native=f['output'],original=row['source'],layer=f['overlay']))
    for author in ['lianghapi','zhanshi']:
        row=next(x for x in mi if x['version']==author and x['status']=='main')
        f=row['floors'][0]
        cases.append(dict(mode='misfortune-nightmare',number=row['program_id'],floor=f['floor'],author=author,
            native=f['output'],original=row['source_route'],layer=f['layer']))
    records=[]
    for index,case in enumerate(cases):
        tp=template_catalog(ROOT,case['mode'])[case['number'],case['floor']];template=read_image(tp)
        for kind in ['native','original']:
            path=Path(case[kind]);name=f'{index+1:02d}_{kind}';start=time.perf_counter()
            try:
                result=reconstruct(template,read_image(path))
                manifest=export_result(result,template,tp,path,output/name,case)
                metrics={}
                if kind=='native':
                    layer=cv2.imdecode(np.fromfile(case['layer'],np.uint8),cv2.IMREAD_UNCHANGED)
                    # Existing alpha is a reference from the old author-specific
                    # pipeline, not independent human-labelled ground truth.
                    reference=layer[:,:,3]>200
                    metrics['native_reference_core_recall']=float(np.mean(result.mask[reference]>128))
                    metrics['outside_reference_fraction']=float(np.mean(result.mask[layer[:,:,3]==0]>0))
                records.append(dict(name=name,status='review',seconds=time.perf_counter()-start,
                    metrics=metrics,registration=manifest))
                print(name,'OK',manifest['inliers'],metrics,flush=True)
            except Exception as exc:
                records.append(dict(name=name,status='rejected',error=str(exc)))
                print(name,'REJECTED',str(exc)[:220],flush=True)
    # Controlled palette variants on a real native clean map, with known alpha.
    case=cases[2];tp=template_catalog(ROOT,case['mode'])[case['number'],case['floor']]
    template=read_image(tp)
    layer=cv2.imdecode(np.fromfile(case['layer'],np.uint8),cv2.IMREAD_UNCHANGED)
    alpha=layer[:,:,3].astype(np.float32)/255
    variants=[('purple',(215,70,180)),('white',(245,245,245)),('grey',(150,150,150)),('black',(8,8,8))]
    for label,color in variants:
        route=np.rint(template*(1-alpha[:,:,None])+np.array(color)*alpha[:,:,None]).astype(np.uint8)
        path=output/f'input_{label}.png';write_image(path,route)
        name=f'palette_{label}'
        result=reconstruct(template,route)
        manifest=export_result(result,template,tp,path,output/name,case)
        core=alpha>.9
        recall=float(np.mean(result.mask[core]>128))
        outside=float(np.mean(result.mask[alpha==0]>0))
        records.append(dict(name=name,status='review',core_recall=recall,outside_alpha_fraction=outside,
                            registration=manifest))
        print(name,'recall',recall,'outside',outside,flush=True)
    (output/'results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf8')
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
    montage=Image.new('RGB',(1440,len(cases)*400),(20,27,35));draw=ImageDraw.Draw(montage)
    for i,case in enumerate(cases):
        name=f'{i+1:02d}_original';directory=output/name
        draw.text((12,i*400+8),f'{case["mode"]} {case["number"]} {case["author"]}（作者原图）',font=font,fill='white')
        if not directory.exists():
            draw.text((20,i*400+80),'结构配准未通过，请使用手动对应点',font=font,fill='#f1b890');continue
        for j,filename in enumerate(['clean.png','rebuilt.png','route_layer.png']):
            im=Image.open(directory/filename).convert('RGBA');bg=Image.new('RGBA',im.size,(20,27,35,255));bg.alpha_composite(im)
            thumb=ImageOps.contain(bg.convert('RGB'),(470,350));montage.paste(thumb,(j*480,i*400+42))
    montage.save(output/'overview.jpg')
    links=''.join(f'<li><a href="{r["name"]}/preview.html">{r["name"]}</a></li>' if r['status']=='review'
                  else f'<li>{r["name"]}: registration rejected</li>' for r in records)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>自定义路线导入离线验证</h1>'
        '<p>参考标注来自既有重建成果，不代表人工标注准确率。原始合图仍需检查墙边残留。</p><ul>'+links+'</ul>',encoding='utf8')


if __name__=='__main__':main()
