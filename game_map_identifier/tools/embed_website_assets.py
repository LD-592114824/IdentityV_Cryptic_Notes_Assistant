"""Embed installed route resources into the single-file website preview.

Only resize/encode copies for browser delivery; source pixels and credits stay
untouched. No application configuration, map geometry or runtime is changed.
"""
from pathlib import Path
import base64
import hashlib
import io
import json
import re
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT/'website/index.html'


def encoded(path, bound, quality):
    with Image.open(path) as original:
        image=original.convert('RGB')
        image.thumbnail((bound,bound),Image.Resampling.LANCZOS)
        stream=io.BytesIO();image.save(stream,format='WEBP',quality=quality,method=6)
        return 'data:image/webp;base64,'+base64.b64encode(stream.getvalue()).decode('ascii')


def main():
    config=json.loads((ROOT/'config/config.json').read_text(encoding='utf-8-sig'))
    routes=[];provenance=[]
    variants=[
        ('difficulty','full','difficulty_zhanshi_full_coffin_route_maps_dir','展十 · 全棺版','全棺','一楼 / 二楼','展十小抄分享团 · 保留原图署名'),
        ('difficulty','fast','difficulty_zhanshi_fast_route_maps_dir','展十 · 速刷版','速刷','一楼 / 二楼','展十小抄分享团 · 保留原图署名'),
        ('nightmare','liang','nightmare_lianghapi_route_maps_dir','凉哈皮老师版','凉哈皮','负一楼 / 一楼 / 二楼','凉哈皮老师 · 保留原图署名'),
        ('nightmare','fast','nightmare_zhanshi_fast_route_maps_dir','展十 · 速刷版','速刷','负一楼 / 一楼 / 二楼','展十小抄分享团 · 保留原图署名'),
        ('nightmare','full','nightmare_zhanshi_full_coffin_route_maps_dir','展十 · 全棺版','全棺','负一楼 / 一楼 / 二楼','展十小抄分享团 · 保留原图署名'),
    ]
    for number in (7,14,23):
        for profile,version,key,label,short,floors,credit in variants:
            folder=Path(config[key]);folder=folder if folder.is_absolute() else ROOT/folder
            stem=f'map_{number:02d}' if profile=='difficulty' else str(number)
            path=next((folder/(stem+ext) for ext in ('.jpg','.jpeg','.png') if (folder/(stem+ext)).exists()),None)
            if not path:raise FileNotFoundError(str(folder/stem))
            with Image.open(path) as im:ratio=im.width/im.height
            routes.append(dict(profile=profile,version=version,title=f'{number:02d} 号布局',id=f'{"MAP" if profile=="difficulty" else "NIGHTMARE"} {number:02d}',label=label,short=short,floors=floors,credit=credit,ratio=ratio,thumb=encoded(path,640,82),full=encoded(path,2048,91)))
            provenance.append(dict(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),profile=profile,version=version,number=number))
    folder=Path(config['nightmare_clean_template_dir'])
    for floor,floor_name in [('b1','负一楼'),('1st','一楼'),('2nd','二楼')]:
        path=folder/f'nightmare_07_{floor}.png'
        with Image.open(path) as im:ratio=im.width/im.height
        routes.append(dict(profile='nightmare',version='clean',title='07 号布局',id=f'N07 / {floor.upper()}',label='干净模板底图',short=floor_name,floors=floor_name,credit='程序实际干净模板 · 未叠加玩家位置',ratio=ratio,thumb=encoded(path,640,82),full=encoded(path,2048,91)))
        provenance.append(dict(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),profile='nightmare',version='clean',floor=floor))
    orbit=[];orbit_provenance=[]
    for number in (1,2,4,7,14,18,23):
        for floor,floor_name in [('b1','负一楼'),('1st','一楼'),('2nd','二楼')]:
            path=folder/f'nightmare_{number:02d}_{floor}.png'
            with Image.open(path) as im:ratio=im.width/im.height
            orbit.append(dict(profile='nightmare',version='clean',title=f'{number:02d} 号布局',id=f'N{number:02d} / {floor.upper()}',label='干净模板底图',short=floor_name,floors=floor_name,credit='程序实际干净模板 · 未叠加玩家位置',ratio=ratio,thumb=encoded(path,640,86),full=encoded(path,2048,91)))
            orbit_provenance.append(dict(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),profile='nightmare',version='clean',number=number,floor=floor))
    def screenshot(name):
        return 'data:image/png;base64,'+base64.b64encode((ROOT/'reports'/name).read_bytes()).decode('ascii')
    data=dict(routes=routes,orbit=orbit,main=screenshot('qt_main_ready.png'),scale=screenshot('qt_scale_v2_difficulty_existing_1120x760_1.png'))
    html=PAGE.read_text(encoding='utf-8')
    pattern=r'/\* EMBEDDED_ASSETS_START \*/.*?/\* EMBEDDED_ASSETS_END \*/'
    html,count=re.subn(pattern,lambda _: '/* EMBEDDED_ASSETS_START */ '+json.dumps(data,ensure_ascii=False,separators=(',',':'))+' /* EMBEDDED_ASSETS_END */',html,flags=re.S)
    if count!=1:raise RuntimeError('Expected exactly one asset block')
    PAGE.write_text(html,encoding='utf-8')
    (ROOT/'website/asset_sources.json').write_text(json.dumps(dict(routes=provenance,orbit=orbit_provenance,screenshots=['reports/qt_main_ready.png','reports/qt_scale_v2_difficulty_existing_1120x760_1.png'],conversion='Full image aspect ratio retained. WebP resized copies, no crop. Original assets unchanged.',assetsEmbedded=True),ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Created standalone index.html: {len(routes)} gallery images, {len(orbit)} clean orbit templates, two UI captures; {PAGE.stat().st_size/1024/1024:.2f} MiB')


if __name__=='__main__':main()
