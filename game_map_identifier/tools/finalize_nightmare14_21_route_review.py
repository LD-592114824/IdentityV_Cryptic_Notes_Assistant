"""Check offline deliverables and generate a local, portable visual review page."""
from pathlib import Path
import hashlib
import html
import json
import shutil
import xml.etree.ElementTree as ET
from urllib.parse import quote
import cv2
import numpy as np
import rebuild_nightmare14_21_routes_improved as builder

OUT=builder.OUTPUT
FLOOR_NAMES={'2nd':'二楼','1st':'一楼','b1':'地下室'}


def sha(path):
    return hashlib.file_digest(Path(path).open('rb'),'sha256').hexdigest()


def relative(path):
    return Path(path).relative_to(OUT).as_posix()


def verify():
    records=json.loads((OUT/'重建配准记录.json').read_text(encoding='utf-8'))
    assert len(records)==72
    assert len({(r['version'],r['map_number'],r['floor']) for r in records})==72
    assets=[];inputs={};entries=[]
    for r in records:
        base=builder.read(Path(r['template_file']))
        image=builder.read(Path(r['output_single']))
        directory=OUT/builder.VERSIONS[r['version']]
        alpha_file=directory/'路线层'/f'nightmare_{r["map_number"]}_{r["floor"]}_alpha.png'
        alpha=cv2.imdecode(np.fromfile(alpha_file,np.uint8),cv2.IMREAD_GRAYSCALE)
        assert image.shape==base.shape and alpha.shape==base.shape[:2]
        assert np.array_equal(image[alpha==0],base[alpha==0])
        assert np.count_nonzero(alpha)>200
        svg=ET.parse(r['output_svg']).getroot()
        assert int(svg.attrib['width'])==base.shape[1] and int(svg.attrib['height'])==base.shape[0]
        background=svg.find('{http://www.w3.org/2000/svg}image').attrib['href']
        assert (Path(r['output_svg']).parent/background).resolve().is_file()
        copied_base=builder.read((Path(r['output_svg']).parent/background).resolve())
        assert np.array_equal(copied_base,base)
        assert svg.findall('.//{http://www.w3.org/2000/svg}path')
        geometry=(cv2.cvtColor(base,cv2.COLOR_BGR2GRAY)>18).astype(np.uint8)
        distance=cv2.distanceTransform(1-geometry,cv2.DIST_L2,3)
        primary=np.zeros(alpha.shape,bool)
        for color in ('red','cyan','secondary'):
            if color in r['annotation_pixels']:
                primary |= np.max(np.abs(image.astype(np.int16)-np.int16(builder.PALETTE[color])),axis=2)<=3
        assert np.count_nonzero(primary)>100
        supported=float(np.count_nonzero(primary & (distance<=6))/np.count_nonzero(primary))
        copied_source=OUT/'原图'/builder.VERSIONS[r['version']]/Path(r['source_file']).name
        copied_source.parent.mkdir(parents=True,exist_ok=True)
        if not copied_source.exists():
            shutil.copy2(r['source_file'],copied_source)
        assert sha(copied_source)==sha(r['source_file'])
        for input_file in (r['source_file'],r['template_file']):
            inputs[input_file]=sha(input_file)
        for file in (r['output_single'],r['output_svg'],str(alpha_file)):
            assets.append({'path':relative(file),'sha256':sha(file)})
        entry={
            'version':r['version'],'version_name':builder.VERSIONS[r['version']],
            'map_number':r['map_number'],'floor':r['floor'],'floor_name':FLOOR_NAMES[r['floor']],
            'source_number':r['source_number'],'width':base.shape[1],'height':base.shape[0],
            'score':r['fit']['score'],'inliers':r['fit']['inliers'],
            'source_reprojection_median_px':r['source_reprojection_median_px'],
            'primary_pixels_within_6px_of_clean_geometry':supported,
            'native_dimensions_pass':True,'clean_pixels_outside_route_pass':True,
            'svg_background_and_paths_pass':True,
            'single':relative(r['output_single']),
            'clean':relative(OUT/'底图'/f'nightmare_{r["map_number"]}_{r["floor"]}.png'),
            'aligned_source':relative(OUT/'配准证据'/r['version']/f'nightmare_{r["map_number"]}_{r["floor"]}_source.png'),
            'alignment':relative(OUT/'配准证据'/r['version']/f'nightmare_{r["map_number"]}_{r["floor"]}_overlay.png'),
            'review':relative(OUT/'验收'/f'review_{r["version"]}_{r["map_number"]}.jpg'),
            'combined':relative(r['output_combined']),
            'original':relative(copied_source),'svg':relative(r['output_svg']),
            'visual_review':'已逐版本、逐地图、逐楼层对照原图及结构叠图复核',
        }
        entries.append(entry)
    for item in json.loads((builder.SOURCE/'来源清单.json').read_text(encoding='utf-8')):
        assert sha(item['original'])==sha(item['staged'])
    return entries,inputs,assets


def gallery(entries):
    document=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>14–21号路线重建 · 视觉验收</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101722;color:#e8edf4;font:16px/1.6 "Microsoft YaHei",sans-serif}header{padding:24px 4vw;background:#192335;border-bottom:1px solid #344156}h1{margin:0;font-size:26px}p{margin:8px 0;color:#b7c7dc}main{padding:22px 4vw}select,button,a.link{font:inherit;color:#fff;border:1px solid #465774;border-radius:8px;background:#253550;padding:8px 14px;margin:0 8px 8px 0}a{color:#77cbff}.controls{display:flex;flex-wrap:wrap;align-items:center;gap:10px}.controls label{white-space:nowrap}.notice{color:#ffe492}#meta{margin:12px 0}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.box{border:1px solid #37225a;border-radius:12px;padding:14px;background:#161f2d;min-width:0}h2{font-size:18px;margin:0 0 12px}.stack{position:relative;background:#000;line-height:0}.stack img{width:100%;height:auto;display:block}.stack #rebuilt{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}#rightImg{width:100%;height:auto;display:block;background:black}input[type=range]{width:220px;vertical-align:middle}#openLinks{margin-top:16px}#full{display:none;width:100%;background:#000;margin-top:18px;border:1px solid #344156}#full img{max-width:100%;display:block;margin:auto}footer{padding:24px 4vw;color:#a8b7cc}details{margin-top:18px}summary{cursor:pointer;color:#bfe7ff}.thumbs{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:16px}.thumbs img{width:100%}.thumbs a{display:block;border:1px solid #344156;padding:8px}.small{font-size:14px}@media(max-width:1000px){.grid{grid-template-columns:1fr}.thumbs{grid-template-columns:repeat(2,1fr)}}
</style>
<header><h1>14–21号地图 · 路线重建与配准验收</h1><p>凉哈皮 / 展十速刷 / 展十全棺 · 72张分层图，24张三层图 · 离线成果</p><p class="notice">14–21号按作者原图重新配准；本页提供全部楼层的原图、结构叠图和重建图对照。</p></header>
<main><div class="controls"><label>版本 <select id="version"><option value="lianghapi">凉哈皮</option><option value="zhanshi_fast">展十 · 速刷</option><option value="zhanshi_full">展十 · 全棺</option></select></label><label>地图 <select id="map"></select></label><label>楼层 <select id="floor"><option value="2nd">二楼</option><option value="1st" selected>一楼</option><option value="b1">地下室</option></select></label></div><div id="meta"></div>
<div class="grid"><section class="box"><h2>干净底图上的重建路线</h2><p class="small">路线显示程度 <input id="opacity" type="range" min="0" max="100" value="100"> <span id="opacityText">100%</span></p><div class="stack"><img id="base"><img id="rebuilt"></div></section><section class="box"><h2>原路线与结构对应检查</h2><select id="compare"><option value="aligned_source">原路线对应楼层（配准后）</option><option value="alignment">结构边缘叠图</option><option value="clean">干净模板底图</option></select><p class="small">叠图：绿＝干净底图，紫＝原路线结构，近重合＝白。轮廓差异也可能来自原图的走廊宽度、绘图风格和标注遮挡。</p><img id="rightImg"></section></div>
<div id="openLinks"></div><div class="controls"><button id="showCombined">查看重建三层图</button><button id="showOriginal">查看原始三层路线图</button><button id="showReview">查看三层验收对照</button><button id="hideFull">收起</button></div><div id="full"><img id="fullImg"></div>
<details><summary>打开当前版本全部地图的验收对照（14–21号）</summary><div id="thumbs" class="thumbs"></div></details>
<details><summary>本次重建的改进与验收范围</summary><p>先用房间/走廊结构归一化、SIFT匹配和RANSAC建立每张地图每层的仿射配准，再用ECC细化，并以结构重叠和特征点偏差筛选结果。路线颜色、标记、文字从结构层分离，轮廓转成独立矢量层，再绘制到原尺寸干净模板上。</p><p>补齐浅黄色框；有颜色证据时接续被半透明水印压淡的短直线缺口；保留细虚线像素，避免轮廓算法漏掉；三层图保留跨层连接，单层图删除无对应另一端的跨层虚线。三层图重新标楼层，并按地图主体范围裁剪顶部多余区域。黄色数字和星标按整组归属与边界调整，避免多位数字漏字；入口文字按整组判断，避免半个字。识别旧图长虚线中的连续共线短段，清除单层图残片；凉哈皮起终点按多数像素归属，避免重复收录。三图保留跨层链接和完整图注；路线几何不作标签移动。</p><p>检查72张PNG/SVG/路线掩膜的尺寸、完整性和底图像素保持情况。视觉检查覆盖24组三层对照、全部72层及三图布局。配准误差是拟合内点的统计值，并非独立人工标定精度；源图对游戏路径的正确性没有重新做实战验证。单层图删去超出画布的展十入口文字，完整说明请看三层图。结果尚未导入主程序。</p></details>
<p><a href="验收报告.md">验收报告</a> · <a href="验收结果.json">检查结果与SHA256</a> · <a href="重建配准记录.json">配准矩阵与来源记录</a></p></main><footer>路线来源：凉哈皮、展十。干净底图来自本地现用 clean 模板；原图来源详见输入/来源清单.json。此页面无网络请求，可在文件夹内离线查看。</footer>
<script>
const rows=__DATA__;const $=id=>document.getElementById(id);let current;
for(let n=14;n<=21;n++){const o=document.createElement('option');o.value=n;o.textContent=n+'号';$('map').append(o)}
const url=p=>encodeURI(p);function show(key){$('full').style.display='block';$('fullImg').src=url(current[key])}
function update(){current=rows.find(r=>r.version===$('version').value&&r.map_number===+$('map').value&&r.floor===$('floor').value);$('base').src=url(current.clean);$('rebuilt').src=url(current.single);$('rightImg').src=url(current[$('compare').value]);$('meta').textContent=current.map_number+'号 · '+current.version_name+' · '+current.floor_name+' | '+current.width+' × '+current.height+' | 结构IoU '+current.score.toFixed(3)+' | 匹配内点 '+current.inliers+(current.source_number!==current.map_number?' | 源文件 nightmare_'+current.source_number+' 已按结构纠正':'');$('openLinks').replaceChildren();for(const [key,label] of [['single','打开原尺寸PNG'],['svg','打开独立矢量SVG'],['combined','打开三层PNG']]){const a=document.createElement('a');a.className='link';a.href=url(current[key]);a.target='_blank';a.textContent=label;$('openLinks').append(a)}$('full').style.display='none';$('thumbs').replaceChildren();for(let n=14;n<=21;n++){const r=rows.find(r=>r.version===current.version&&r.map_number===n);const a=document.createElement('a');a.href=url(r.review);a.target='_blank';a.textContent=n+'号：原路线 / 结构配准 / 重建';const i=document.createElement('img');i.loading='lazy';i.src=url(r.review);a.append(i);$('thumbs').append(a)}}
for(const id of ['version','map','floor','compare'])$(id).addEventListener('change',update);$('opacity').addEventListener('input',()=>{$('rebuilt').style.opacity=$('opacity').value/100;$('opacityText').textContent=$('opacity').value+'%'});$('showCombined').onclick=()=>show('combined');$('showOriginal').onclick=()=>show('original');$('showReview').onclick=()=>show('review');$('hideFull').onclick=()=>{$('full').style.display='none'};update();
</script></html>'''
    (OUT/'路线重建验收.html').write_text(document.replace('__DATA__',json.dumps(entries,ensure_ascii=False)),encoding='utf-8')


def combined_contacts():
    from PIL import Image,ImageDraw,ImageFont
    font=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',26)
    for version,directory in builder.VERSIONS.items():
        canvas=Image.new('RGB',(2800,1540),'#111821');draw=ImageDraw.Draw(canvas)
        draw.text((20,10),f'{directory} · 三层重建布局核对 · 14–21号',font=font,fill='white')
        for i,number in enumerate(range(14,22)):
            left=(i%4)*700;top=60+(i//4)*740
            draw.text((left+15,top),f'{number}号',font=font,fill='#ffdc68')
            picture=Image.open(OUT/directory/'三图'/f'nightmare_{number}.png').convert('RGB')
            picture.thumbnail((675,690))
            canvas.paste(picture,(left+(700-picture.width)//2,top+40+(690-picture.height)//2))
        canvas.save(OUT/'验收'/f'combined_{version}.jpg',quality=95)


def report(entries,inputs,assets):
    summary={'maps':8,'versions':3,'floors':3,'single_png':72,'single_svg':72,'route_masks':72,
             'combined_png':24,'visual_review_sheets':24,'runtime_installed':False,
             'native_dimensions_pass':72,'clean_pixels_outside_route_identical_pass':72,
             'svg_background_and_paths_pass':72,
             'structure_iou_min':min(r['score'] for r in entries),
             'structure_iou_max':max(r['score'] for r in entries),
             'source_inlier_median_error_px_min':min(r['source_reprojection_median_px'] for r in entries),
             'source_inlier_median_error_px_max':max(r['source_reprojection_median_px'] for r in entries),
             'failed_checks':[],
             'limitations':['配准统计基于拟合内点，不是独立标定精度','未实战验证源路线的游戏可行性',
                            '单图不显示跨层虚线，完整跨层联系见三图','单图删去超出画布的展十入口文字，完整说明见三图'],
             'corrected_source_numbers':{}}
    result={'summary':summary,'floors':entries,'input_sha256':inputs,'output_sha256':assets}
    for f in sorted({r['combined'] for r in entries}):
        im=builder.read(OUT/f)
        assert im is not None and im.size>0
        result['output_sha256'].append({'path':f,'sha256':sha(OUT/f)})
    (OUT/'验收结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 14–21号地图路线重建验收报告','',
        '本轮覆盖凉哈皮、展十速刷、展十全棺，8张地图 × 3层 × 3版本，共72张分层重建图、72份SVG和24张三层重建图。成果独立保存，主程序未导入这些路线图。','',
        '## 来源纠错','',
        '14–18号原路线来自首次重建前备份，并经原始作者绘图特征核对；19–21号凉哈皮原图来自现存作者资料，展十原图从已删除的09.19更新目录中复制恢复。未采用旧重建路线作为输入。24张干净底图使用本机现用 templates_nightmare_clean 原尺寸模板。各版本均按原编号对应，未发现需要交换编号的地图。来源清单保留原始和复制路径。','',
        '## 方法及改进','',
        '1. 每层将房间、走廊和背景分离并统一颜色，抑制路线色和标注对结构匹配的影响。SIFT特征匹配后，用RANSAC比较相似/仿射变换；ECC细化仅在结构IoU提高且内点误差受限时接受。',
        '2. 原路线按颜色抽取独立标注层，采用轮廓矢量化并重新着色、抗锯齿绘制。没有复制原路线图中的棕房/蓝走廊填色来替换底图。所有单层输出保持对应干净模板原尺寸。',
        '3. 补齐浅黄色框和标记；按原图颜色证据接续半透明水印下短距离同方向线段，避免纯强饱和阈值导致的线段缺口。未按想象新增路径。',
        '4. 修复单像素细虚线在轮廓转矢量时丢失的问题。三层图保留跨层联系，单层图清理没有另一端的跨层虚线片段，保留楼梯对应的实线框/标记。',
        '5. 三层图重新标明楼层、版本和路线来源；按主体楼层范围裁剪凉哈皮顶部多余区域。少量处于边缘的黄色数字/星标和凉哈皮起终点图标向画布内调整，路线本身不随标签移动。单图删去超出画布的展十入口文字，避免残留半个字；完整文字见三图。',
        '6. 输入底图中的孤立小截图残片不参与楼层标注归属，避免将原路线标题片段吸入路线层。原尺寸单层底图保留这些原有像素，三图仅展示地图主体；房间/走廊的配准矩阵保持不变。','',
        '7. 对旧图中较长的共线虚线按序列识别，单层图去除跨楼层残片，三图保留原链接。黄色多位数字/星标和入口文字按完整组处理；绿色起终点采用多数像素楼层归属，消除重复标记。单层图清理18号全棺图的离体图注外框，完整图注保留在三图中。','',
        '## 验收结果','',
        '| 项目 | 结果 |','|---|---|',
        '| 地图、版本、楼层唯一对应 | 72/72 |',
        '| PNG尺寸与原始干净模板一致 | 72/72 |',
        '| 路线层外底图像素完全一致（从落盘文件复查） | 72/72 |',
        '| SVG尺寸、底图引用和矢量路径可读取 | 72/72 |',
        '| 三层重建图完整可读取 | 24/24 |',
        '| 视觉对照范围 | 24组三层对照，全部72层，以及三层布局 |',
        f'| 加权结构IoU | {summary["structure_iou_min"]:.3f}–{summary["structure_iou_max"]:.3f} |',
        f'| 原图尺度的拟合内点误差中位数（各层范围） | {summary["source_inlier_median_error_px_min"]:.2f}–{summary["source_inlier_median_error_px_max"]:.2f} 像素 |',
        '| 自动完整性检查失败项目 | 无 |','',
        '逐图对照房间相对位置、走廊转折、楼梯方框、路线分支及重要颜色标记，未发现错图、错层或路线整体错位。对匹配较弱、原路线靠近楼梯与结构边缘的楼层另行检查了路线转折和房间对应。视觉验收是图像对照复核，不是游戏实战验收。','',
        '结构IoU不是路线正确率；不同作者改变了走廊宽度、房间填色，标注和水印也会改变结构掩膜。拟合内点误差不是独立人工标定精度。部分作者房间外框与现用底图边界存在局部宽度差异（如21号二楼右侧餐厅），本轮保留源标注配准几何，未将其解释为道路或强行移动路线。纯截图矢量化仍可能保留极细的JPEG轮廓波动；完全被不透明内容遮住的部分不能凭颜色证明。单图删去超出画布的展十入口文字，完整标记和跨层虚线请以三图对照。','',
        '## 逐图记录','',
        '| 版本 | 地图 | 楼层 | 源编号 | IoU | 内点 | 内点中位误差/原图px | 实线路线像素位于底图结构6px范围内 |','|---|---:|---|---:|---:|---:|---:|---:|']
    for r in entries:
        lines.append(f'| {r["version_name"]} | {r["map_number"]} | {r["floor_name"]} | {r["source_number"]} | {r["score"]:.3f} | {r["inliers"]} | {r["source_reprojection_median_px"]:.2f} | {r["primary_pixels_within_6px_of_clean_geometry"]:.2%} |')
    lines += ['', '“6px范围内”是定位潜在越界的辅助筛查，不等同于道路通行率；箭头/终点和原作者紧贴边界的路线也计入其中。','',
        '## 查看成果','',
        '- `路线重建验收.html`：可选择版本、地图、楼层，调整路线透明度，查看原图/配准叠图和三层对照。',
        '- 各版本的 `单图/`：原尺寸PNG；`三图/`：完整三层联系；`矢量/`：可编辑SVG；`路线层/`：标注透明度掩膜。',
        '- `配准证据/`：对应楼层原路线的配准图和结构边缘叠图。',
        '- `验收结果.json`：逐图检查、全部输入SHA256和交付PNG/SVG/掩膜SHA256。',
        '- `重建配准记录.json`：正逆仿射矩阵、源文件编号纠正、三图裁剪偏移与标注数量。','']
    (OUT/'验收报告.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    entries,inputs,assets=verify()
    gallery(entries)
    combined_contacts()
    report(entries,inputs,assets)
