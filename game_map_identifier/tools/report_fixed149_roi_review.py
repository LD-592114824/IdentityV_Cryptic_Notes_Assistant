"""Human-review pack for fixed-scale offline replays, retaining all failures."""
from pathlib import Path
import json,html,shutil,csv,sys,hashlib
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
run=Path((ROOT/'reports/misfortune_new_templates_20261108/fixed149_run_path.txt').read_text(encoding='utf-8'))
DEST=Path('C:/Users/LD/Desktop/厄运之女/噩梦重建成果')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
base=read(run/'results.json');toast=read(run/'toast_diagnostic/results.json');supp=read(run/'supplement/results.json')
nonmap={'nightmare_06_b1','nightmare_06_2nd','nightmare_12_1st','nightmare_18_1st','nightmare_19_1st'}
toast_ids={r['map_id'] for r in toast}
for r in base:
    r['review_group']='原样回放'
    if r['rank']==0 and r['map_id'] in nonmap:r['review_status']='无效：地图关闭/其它场景'
    elif r['rank']==0 and r['map_id']=='nightmare_20_2nd':r['review_status']='无效：游戏地图未缩至最小'
    elif r['rank']==0 and r['map_id'] in toast_ids:r['review_status']='提示文字干扰，见独立屏蔽对照'
    else:r['review_status']='主要结构贴合；细节请看叠加图'
for r in toast:r.update(review_group='提示文字离线屏蔽对照',review_status='固定1.490恢复贴合（非原样预处理）')
for r in supp:r.update(review_group='有效地图补测',review_status='主要结构贴合；信息跨度见原图')
allrows=base+toast+supp
valid=[r for r in base if r['review_status'].startswith('主要')]+toast+supp
selection=read(run/'selection.json')
def stats(a):
    return dict(samples=len(a),floor_ids=len({r['map_id'] for r in a}),
        median_of_edge_distance_medians=float(np.median([r['metrics']['median_edge_distance_roi_px'] for r in a])),
        median_within_3px=float(np.median([r['metrics']['within_3px'] for r in a])),
        range_within_3px=[min(r['metrics']['within_3px'] for r in a),max(r['metrics']['within_3px'] for r in a)],
        median_of_p90=float(np.median([r['metrics']['p90_edge_distance_roi_px'] for r in a])))
summary=dict(fixed_scale=1.490,scale_direction='ROI pixels to new-template pixels',reference_roi_size=[1474,1332],
    initial_replays=len(base),controlled_toast_replays=len(toast),supplement_replays=len(supp),total_replays=len(allrows),
    main_structure_supported=stats(valid),basement=stats([r for r in valid if r['floor']=='b1']),
    map10_first=stats([r for r in valid if r['map_id']=='nightmare_10_1st']),
    missing_reference_roi_floor_ids=selection['missing'],program_written=False,scale_optimization=False,
    metrics_note='Nearest template edge distance on observed matching evidence; not independent manual point error, not a calibrated probability.',
    initial_failures_retained=True,visual_exclusions=dict(non_map=5,nonminimum_zoom=1,toast_contamination=5))
write(run/'review_summary.json',summary);write(run/'review_records.json',allrows)
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)

for mid in ['nightmare_01_b1','nightmare_16_b1','nightmare_17_b1','nightmare_10_1st']:
    r=next(r for r in base if r['map_id']==mid and r['rank']==0);out=Path(r['output'])
    edge=np.asarray(Image.open(out/'observation_edge.png'))
    pts=cv2.goodFeaturesToTrack(edge,200,.05,35)
    pts=pts.reshape(-1,2);chosen=[pts[np.argmin(pts.sum(axis=1))]]
    for _ in range(2):chosen.append(pts[np.argmax(np.min(np.sum((pts[:,None,:]-np.asarray(chosen)[None,:,:])**2,axis=2),axis=1))])
    board=Image.new('RGB',(1320,1040),'#17212d');draw=ImageDraw.Draw(board)
    draw.text((15,12),mid+' | 固定1.490 | 原图与叠加均按2倍显示',font=font,fill='white')
    original=Image.open(out/'roi.png');overlay=Image.open(out/'overlay.png');boxes=[]
    for j,(x,y) in enumerate(chosen):
        x=int(np.clip(x-110,0,1474-220));y=int(np.clip(y-110,0,1332-220));box=[x,y,x+220,y+220];boxes.append(box)
        draw.text((j*440+8,50),f'ROI区域 ({x},{y})；原始',font=font,fill='#c5dcca')
        board.paste(original.crop(box).resize((440,440),Image.Resampling.NEAREST),(j*440,90))
        draw.text((j*440+8,550),'黄色边缘叠加',font=font,fill='#eede7a')
        board.paste(overlay.crop(box).resize((440,440),Image.Resampling.NEAREST),(j*440,590))
    board.save(out/'zoom_review.jpg',quality=96);write(out/'zoom_boxes.json',boxes)

for r in allrows:
    out=Path(r['output']);title=r['map_id']+' · 样本'+str(r['rank']+1)+' · '+r['review_group']
    if 'error' in r:
        shutil.copy2(Path(r['sample'])/'input_roi.png',out/'roi.png')
        (out/'review.html').write_text('<meta charset="utf-8"><h1>'+html.escape(title)+'</h1><p>'+html.escape(r['review_status'])+'</p><img style="max-width:100%" src="roi.png">',encoding='utf-8');continue
    details=html.escape(json.dumps({k:r[k] for k in ['sample','scale','roi_to_new_template','metrics','score','review_status']},ensure_ascii=False,indent=2))
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>TITLE</title><style>body{font:15px Microsoft YaHei;background:#17212d;color:#e8edf3;margin:20px}button,select{padding:8px;margin-right:8px}.stage{max-height:80vh;overflow:auto;background:#101722}img{display:block}pre{white-space:pre-wrap}a{color:#9cddcf}</style><h2>TITLE</h2><p>STATUS。Scale固定1.490，只搜索平移。黄色是新底图边缘，原截图保持不变；黄色仅在可见结构附近显示。</p><select id="mode"><option value="overlay.png">完整ROI边缘叠加</option><option value="roi.png">原始ROI</option><option value="ghost.png">完整虚像混合</option><option value="comparison.jpg">裁剪前后对照</option><option value="observation_mask.png">实际匹配掩膜</option><option value="overlay_crop.png">实际裁剪叠加</option></select><select id="zoom"><option value=".6">60%</option><option value="1" selected>100%</option><option value="2">200%</option></select><button id="blink">闪烁比对</button><div class="stage"><img id="im" src="overlay.png"></div><p><a href="result.json">完整结果与来源</a></p><details><summary>数值和坐标</summary><pre>DETAILS</pre></details><script>const im=document.getElementById('im'),mode=document.getElementById('mode'),zoom=document.getElementById('zoom');let timer=null,t=false;function show(){clearInterval(timer);timer=null;im.src=mode.value}im.onload=()=>im.style.width=im.naturalWidth*Number(zoom.value)+'px';mode.onchange=show;zoom.onchange=()=>im.onload();document.getElementById('blink').onclick=()=>{if(timer){clearInterval(timer);timer=null;return}timer=setInterval(()=>{t=!t;im.src=t?'roi.png':'overlay.png'},650)};</script></html>'''
    (out/'review.html').write_text(page.replace('TITLE',html.escape(title)).replace('STATUS',html.escape(r['review_status'])).replace('DETAILS',details),encoding='utf-8')

with (run/'逐样本回放.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    w=csv.writer(stream);w.writerow(['地图','样本','组别','判断','Scale','匹配分数','边缘距离中位数ROIpx','3px内比例','P90距离ROIpx','源ROI'])
    for r in allrows:
        m=r.get('metrics',{});w.writerow([r['map_id'],r['rank']+1,r['review_group'],r['review_status'],1.490,r.get('score'),m.get('median_edge_distance_roi_px'),m.get('within_3px'),m.get('p90_edge_distance_roi_px'),r['sample']])
trs=[]
for r in allrows:
    rel=Path(r['output']).relative_to(run).as_posix();m=r.get('metrics',{})
    metric=f"{m['median_edge_distance_roi_px']:.2f} px / {m['within_3px']:.1%}" if m else '无对齐结果'
    trs.append(f'<tr data-floor="{r["floor"]}" data-map="{r["number"]}"><td>{r["map_id"]} #{r["rank"]+1}</td><td>{r["review_group"]}</td><td>{r["review_status"]}</td><td>{metric}</td><td><a href="{rel}/review.html">原图/叠加/闪烁</a></td></tr>')
text=f'''# Scale 1.490 真实ROI离线贴合验证

固定Scale=1.490（ROI→新底图），虚像倍率1/1.490≈0.671141。客户端2560×1440，ROI1474×1332；只搜索平移，没有重新搜索Scale、旋转或非等比形变。

主样本目录共发现6301份历史噩梦ROI。先按时间分层、结构面积、差异性和最新样本选取106份，覆盖62个楼层（21个地图编号）；地下室20个编号共60份、10号一楼5份。不是将6301份全部回放。其它22个楼层没有本次可用的基准分辨率ROI，明细见review_summary.json。

主要结论：正常打开且地图缩至最小的样本支持这批新底图使用1.490。地下室01、16、17等原先知识库支持较弱的项目，在真实ROI中墙线和长走廊贴合良好；10号一楼5份不同观察范围均未见明显随跨度累积的尺寸偏移。26号地下室无可用样本，不能算已通过。

106份原样回放中，95份主要结构贴合；5份是地图未打开的其它场景；1份20号二楼为明显放大后的游戏地图；5份被动态提示文字污染。全部原始失败保留，不算通过。

5份动态提示文字样本仅在独立离线对照中额外屏蔽 y=106..293、x=0..1031 提示区域，其余匹配参数和Scale保持不变，均恢复贴合。该屏蔽不是主程序修复，也未混入原样成功数。另补测5份正常地图ROI。合计116次回放，其中105次提供有效贴合证据。

地下室有效证据59份，边缘距离中位数的中位数 {summary['basement']['median_of_edge_distance_medians']:.3f} ROI像素，3像素内比例的中位数 {summary['basement']['median_within_3px']:.2%}。10号一楼5份该比例为 {summary['map10_first']['range_within_3px'][0]:.2%}–{summary['map10_first']['range_within_3px'][1]:.2%}。

这些距离是参与匹配的可见边缘到模板最近边缘的诊断值，不是独立人工角点误差，也不代表每条边都精确重合。少量楼梯纹理、雾边、图标附近仍有局部差异；05号地下室样本2的P90较大，原图已保留供查看。总体不能推出28图所有84楼层全部经过实测。

所有叠加以实际程序 localize_image 的裁剪/掩膜及匹配结果生成。历史ROI采用各自保存的预处理配置，保留对应历史横向/最新竖向页签的静态排除。新模板使用当前噩梦模板预处理配置；输出和缓存仅在本次离线目录。运行时配置哈希未改变，未写Scale，未接入底图，未发布程序。
'''
(run/'验证说明.md').write_text(text,encoding='utf-8')
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>固定1.490贴合验证</title><style>body{font:15px Microsoft YaHei;background:#17212d;color:#e8edf3;max-width:1400px;margin:25px auto;padding:20px}p{line-height:1.8}a{color:#9bddd1}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #43515d;text-align:left}select{padding:9px;margin:10px}img{max-width:100%}thead{position:sticky;top:0;background:#273542}</style><h1>新噩梦底图 · 固定 Scale 1.490</h1><p>正常最小缩放样本支持1.490；重点地下室与10号一楼未见明显累积尺度偏移。尚未接入程序。</p><p>106次原样回放 + 5次提示文字屏蔽对照 + 5次正常ROI补测。覆盖62/84个楼层，26号地下室等缺少样本。失败和不适用项全部保留。</p><p><a href="验证说明.md">完整验证说明</a> · <a href="逐样本回放.csv">逐样本明细</a> · <a href="review_summary.json">统计JSON</a></p><h2>重点叠加结果</h2><p>黄色线为新底图边缘。点击每个样本可在原图、叠加、虚像之间切换或闪烁比较。</p><p><a href="nightmare_01_b1/sample_1/zoom_review.jpg">01号地下室2倍局部</a> · <a href="nightmare_16_b1/sample_1/zoom_review.jpg">16号地下室2倍局部</a> · <a href="nightmare_17_b1/sample_1/zoom_review.jpg">17号地下室2倍局部</a> · <a href="nightmare_10_1st/sample_1/zoom_review.jpg">10号一楼2倍局部</a></p><img src="nightmare_01_b1/sample_1/comparison.jpg"><img src="nightmare_10_1st/sample_1/comparison.jpg"><h2>全部回放（原始失败未删除）</h2><select id="f"><option value="">全部楼层</option><option value="b1">地下室</option><option value="1st">一楼</option><option value="2nd">二楼</option></select><select id="map"><option value="">全部编号</option>OPTIONS</select><table><thead><tr><th>地图/样本</th><th>回放组别</th><th>检查结果</th><th>边缘中位距 / 3px内</th><th>查看</th></tr></thead><tbody>ROWS</tbody></table><script>const f=document.getElementById('f'),m=document.getElementById('map');function filter(){for(const r of document.querySelectorAll('tbody tr'))r.hidden=Boolean((f.value&&r.dataset.floor!==f.value)||(m.value&&r.dataset.map!==m.value))}f.onchange=m.onchange=filter;</script></html>'''
options=''.join(f'<option value="{n:02}">{n:02}</option>' for n in range(1,29))
(run/'叠加验收.html').write_text(page.replace('ROWS',''.join(trs)).replace('OPTIONS',options),encoding='utf-8')
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in read(run/'runtime_hashes_before.json').items())
export=DEST/('Scale1490_ROI验证_'+run.name.removeprefix('nightmare_fixed149_roi_'))
shutil.copytree(run,export,dirs_exist_ok=True)
print(json.dumps(dict(export=str(export),summary=summary),ensure_ascii=False,indent=2))
