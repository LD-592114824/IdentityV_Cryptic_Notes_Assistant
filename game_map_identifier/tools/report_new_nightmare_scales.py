"""Package candidate scales and evidence; never promote predictions to anchors."""
from pathlib import Path
import json,csv,html,shutil,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reports/misfortune_new_templates_20261108/plot_dependencies'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DEST=Path('C:/Users/LD/Desktop/厄运之女/噩梦重建成果')
run=Path((ROOT/'reports/misfortune_new_templates_20261108/scale_run_path.txt').read_text(encoding='utf-8'))
rows=json.loads((run/'batch_results.json').read_text(encoding='utf-8'))
main=[r for r in rows if r['source_status']=='main']
assert len(main)==84 and len(rows)==90 and all('prediction' in r for r in rows)
names={'b1':'地下室（-1楼）','1st':'一楼','2nd':'二楼'}
stats={}
for floor in names:
    a=[r for r in main if r['floor']==floor]
    v=[r['prediction']['scale_roi_to_template'] for r in a]
    c=[r['registration_crosscheck']['transferred_scale'] for r in a if r.get('registration_crosscheck',{}).get('reference_eligible')]
    stats[floor]=dict(count=len(a),room_median=float(np.median(v)),room_min=min(v),room_max=max(v),
        valid_transfer_count=len(c),valid_transfer_median=float(np.median(c)),
        corridor_median=float(np.median([r['prediction']['corridor_scale'] for r in a])))
weak=[r['key']+'_'+r['floor'] for r in main if r['prediction']['status']!='supported_candidate']
disagree=[r['key']+'_'+r['floor'] for r in main if r.get('registration_crosscheck',{}).get('reference_eligible') and (r['registration_crosscheck'].get('relative_difference') or 0)>.02]
summary=dict(reference_client_size=[2560,1440],reference_roi_size=[1474,1332],
    scale_direction='ROI pixels to clean-template pixels',main_floors=84,total_floors=90,
    algorithm_supported_candidates=84-len(weak),weak_room_support=weak,transfer_disagreement_over_2pct=disagree,
    floor_statistics=stats,independent_game_roi_validation=False,program_written=False,
    note='候选均为离线评估；知识库同一地图及同SHA底图已从房间推断参照中排除。旧图换算单独列示，不参与候选选择。')
(run/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')

with (run/'逐图Scale候选.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    writer=csv.writer(stream);writer.writerow(['条目','程序编号','楼层','来源状态','候选Scale_ROI到模板','虚像倍率_倒数','一致房间数','算法状态','走廊候选','旧标定换算','旧记录可作参照','两法相对差异','新旧横纵伸缩差','待核查','模板路径'])
    for r in rows:
        p=r['prediction'];c=r.get('registration_crosscheck',{});key=r['key']+'_'+r['floor']
        writer.writerow([r['key'],r['program_id'],names[r['floor']],r['source_status'],p['scale_roi_to_template'],p['scale_template_to_roi'],p['consensus_rooms'],p['status'],p['corridor_scale'],c.get('transferred_scale'),c.get('reference_eligible'),c.get('relative_difference'),c.get('anisotropy'),key in weak or key in disagree,r['template']])

plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
fig,axes=plt.subplots(3,1,figsize=(13,9),sharex=True)
for ax,(floor,name) in zip(axes,names.items()):
    a=[r for r in main if r['floor']==floor];x=np.array([int(r['program_id']) for r in a])
    ax.plot(x,[r['prediction']['scale_roi_to_template'] for r in a],'o-',label='房间知识库候选',color='#207e9b',markersize=4)
    refs=[r for r in a if r.get('registration_crosscheck',{}).get('reference_eligible')]
    ax.scatter([int(r['program_id']) for r in refs],[r['registration_crosscheck']['transferred_scale'] for r in refs],marker='x',color='#d28128',label='有效旧标定 + 新旧配准换算')
    ax.axhline(1.490,color='#777777',linestyle='--',linewidth=.8,label='1.490 参考线（非标定结论）')
    ax.set_ylabel(name+' Scale');ax.grid(alpha=.2);ax.set_ylim(1.455,1.515)
axes[0].legend(loc='upper left',ncol=3,fontsize=9)
axes[-1].set_xticks(range(1,29));axes[-1].set_xlabel('当前程序地图编号')
fig.suptitle('厄运之女噩梦新底图：两种离线评估的比较\n基准客户端 2560×1440；ROI 1474×1332；尚无本批新底图的独立游戏 ROI 验证',fontsize=12)
fig.tight_layout();fig.savefig(run/'Scale候选对照.png',dpi=140);plt.close(fig)

lines=['# 新底图 Scale 离线评估','',
'已评估当前28张地图的84个楼层，以及6张历史底图。这里只使用 default-with-background 干净底图；不测量路线图。',
'知识库有效：78条已记录Scale，71个有效楼层参照，717个可用房间。每张图的房间预测排除同一地图全部楼层和同SHA整图。',
'','Scale方向：ROI像素 → 干净模板像素；虚像倍率为1/Scale。基准客户端2560×1440，ROI1474×1332。',
'','| 楼层 | 房间候选中位数 | 房间候选范围 | 有效旧标定换算中位数 | 换算参照数 |',
'|---|---:|---|---:|---:|']
for f,s in stats.items():lines.append(f"| {names[f]} | {s['room_median']:.6f} | {s['room_min']:.6f}–{s['room_max']:.6f} | {s['valid_transfer_median']:.6f} | {s['valid_transfer_count']} |")
lines+=['','## 结论与适用范围',
'一、二楼的房间推断集中在1.49附近；可将1.490作为后续真实ROI试验的起点。地下室房间推断约1.476，旧标定换算约1.487，两法存在系统差异，暂不据此断言地下室必须另设1.476，也不能认定整批所有楼层已验证为同一Scale。',
'旧标定换算公式：S_new = S_old / mean(singular_values(A_new_to_old))。每项同时保留横纵分量、非等比程度、配准IoU和旧标定来源。旧图可能存在绘制拉伸，旧标定本身也有误差；换算不是独立游戏截图验证。',
'走廊测量主峰为约58个新模板像素，得到约1.518–1.540的楼层中位数，与房间结果有偏差。已检查普通直走廊测量位置，未通过修改宽度或挑选候选消除差异；描边定义和参照尺寸可能造成系统偏差，原因尚未独立证实。',
f'84个楼层中，{84-len(weak)}项满足工具的房间支持与一致性条件，{len(weak)}项房间支持不足：'+', '.join(weak)+'。支持条件通过不等于真实定位精度已验收。',
'两法差异超过2%的有效参照项：'+', '.join(disagree)+'，应优先用真实ROI做长跨度点对核查。',
'程序25、26的6个旧楼层没有已记录Scale，只有知识库预测；没有伪造旧标定换算值。',
'历史02单列，不重复计入28张统计；未对应当前程序的历史23只评估尺寸，未分配程序编号。该项prediction.json中的nightmare_99仅是调用工具的占位ID，不是识图结论。',
'未执行save，程序配置与知识库文件哈希保持不变；没有把候选回填成建库锚点。',
'','## 逐图表（房间知识库候选；不是已确认值）','| 程序编号 | 地下室 | 一楼 | 二楼 |','|---|---:|---:|---:|']
for mid in range(1,29):
    vals=[next(r['prediction']['scale_roi_to_template'] for r in main if r['program_id']==f'{mid:02}' and r['floor']==f) for f in names]
    lines.append(f'| {mid:02} | '+ ' | '.join(f'{v:.6f}' for v in vals)+' |')
(run/'评估说明.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

trs=[]
for r in rows:
    p=r['prediction'];c=r.get('registration_crosscheck',{});key=r['key']+'_'+r['floor']
    flag=key in weak or key in disagree
    rel=Path(r['prediction_dir']).relative_to(run).as_posix()
    old=f"{c['transferred_scale']:.6f}" if c else '无标定'
    if c and not c['reference_eligible']:old+='（不作有效参照）'
    trs.append(f'<tr data-floor="{r["floor"]}" data-main="{int(r["source_status"]=="main")}" data-flag="{int(flag)}"><td>{html.escape(r["key"])}</td><td>{names[r["floor"]]}</td><td>{p["scale_roi_to_template"]:.6f}</td><td>{p["scale_template_to_roi"]:.6f}</td><td>{p["consensus_rooms"]}</td><td>{old}</td><td>{"优先核查" if flag else "候选"}</td><td><a href="{rel}/review.html">证据与测量</a> · <a href="{rel}/prediction.json">JSON</a></td></tr>')
intro='<p>一、二楼候选约1.49；地下室两法存在分歧。所有结果均未经过本批底图的独立游戏ROI验证，未写入程序。</p><p>黄色箭头表示走廊测量，绿色框为参与投票的房间。房间推断排除同图参考；旧标定换算仅作单独交叉检查。</p>'
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>噩梦新底图 Scale 评估</title><style>body{font:15px "Microsoft YaHei",sans-serif;background:#18212c;color:#e7edf2;max-width:1250px;margin:30px auto;padding:0 20px}a{color:#8bd7d7}p{line-height:1.8}table{border-collapse:collapse;width:100%}th,td{padding:10px;border-bottom:1px solid #3a4859;text-align:left}thead{position:sticky;top:0;background:#26313f}select,label{margin:12px 20px 18px 0}tr[data-flag="1"]{background:#443923}img{width:100%}details{margin:20px 0}</style><h1>厄运之女 · 噩梦新底图 Scale 评估</h1>INTRO<p>客户端2560×1440；ROI1474×1332；Scale方向：ROI → 模板。</p><p><a href="评估说明.md">完整说明与逐图结果</a> · <a href="逐图Scale候选.csv">CSV明细</a> · <a href="summary.json">汇总JSON</a></p><img src="Scale候选对照.png" alt="离线候选对照"><select id="floor"><option value="">全部楼层</option><option value="b1">地下室</option><option value="1st">一楼</option><option value="2nd">二楼</option></select><label><input type="checkbox" id="main" checked>仅当前28图</label><label><input type="checkbox" id="flag">仅优先核查项</label><table><thead><tr><th>编号/历史来源</th><th>楼层</th><th>房间Scale候选</th><th>1/Scale</th><th>一致房间</th><th>旧标定换算</th><th>评估</th><th>材料</th></tr></thead><tbody>ROWS</tbody></table><details><summary>全部测量位置总览</summary><img src="measurements_b1.jpg"><img src="measurements_1st.jpg"><img src="measurements_2nd.jpg"></details><script>function filter(){for(const r of document.querySelectorAll('tbody tr'))r.hidden=Boolean((floor.value&&r.dataset.floor!==floor.value)||(document.getElementById('main').checked&&r.dataset.main!=='1')||(flag.checked&&r.dataset.flag!=='1'))}for(const e of document.querySelectorAll('input,select'))e.onchange=filter;filter()</script></html>'''
(run/'评估总览.html').write_text(page.replace('INTRO',intro).replace('ROWS',''.join(trs)),encoding='utf-8')
export=DEST/('Scale评估_'+run.name.removeprefix('nightmare_scale_inference_'))
shutil.copytree(run,export,dirs_exist_ok=True)
print(json.dumps(dict(export=str(export),summary=summary),ensure_ascii=False,indent=2))
