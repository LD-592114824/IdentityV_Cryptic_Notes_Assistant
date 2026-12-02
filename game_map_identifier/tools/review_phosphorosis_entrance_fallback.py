"""Visualize saved pre-fallback results, validating masks via the real localizer."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.phosphorosis_joint import JointMatcher,Candidate,render_candidate
from src.phosphorosis_floor import read_floor_tabs
from src.utils import imread_unicode,imwrite_unicode

out=ROOT/'reports/phosphorosis_entrance_anchor_20261106/fallback_review'
out.mkdir(exist_ok=True)
rows=json.loads((out.parent/'replay.json').read_text(encoding='utf-8'))
r=next(r for r in rows if r['case']=='entrance_unknown_b1' and r['path']=='entrance' and r['run']==0)
a=r['details']['entrance_anchor'];local=r['details']['entrance_local_results']
ranking=sorted(local.items(),key=lambda kv:(-kv[1]['top_k_candidates'][0]['score'],kv[0]))
key,saved=ranking[0]
image=imread_unicode(ROOT/'tests/fixtures/phosphorosis_observations/entrance_unknown_b1.png')
match=image.copy();x,y,w,h=read_floor_tabs(image).excluded_rect;match[y:y+h,x:x+w]=0
engine=JointMatcher(ROOT,'nightmare');floor=engine.catalog.floor('01',-1);prepared=engine.shared.template(floor)
point=engine.shared.entrance_anchors.template_point(floor)
cfg=dict(engine.shared.config,map_roi=None,per_layout_scale_path='',fixed_scale=1.49,
    temporal_alignment_enabled=False,save_debug_images=False,save_full_debug_images=False)
captured=[]
result=engine.shared.localizer.localize_image('config.yaml','',key,config_data=cfg,
    image_data=match,template_data=prepared,write_result=False,emit_console=False,detect_players=False,
    translation_anchor=dict(roi_point=a['roi_entrance'],template_point=point,radius_px=48),
    observation_callback=lambda s,b:captured.append((s,b)))
assert list(result['best_position'])==saved['best_position']
assert abs(result['top_k_candidates'][0]['score']-saved['top_k_candidates'][0]['score'])<1e-6
seg,bounds=captured[-1];assert list(bounds)==saved['observation_bbox']
x,y,w,h=bounds;scale=saved['best_scale'];bx,by=saved['best_position'];cx,cy=prepared.crop_offset
candidate=Candidate(floor,saved['top_k_candidates'][0]['score'],1/scale,
    x-(bx+cx)/scale,y-(by+cy)/scale,int(cv2.countNonZero(seg.map_mask)),prepared=prepared)
_,overlay=render_candidate(candidate,image.shape)
imwrite_unicode(out/'local_candidate01_overlay.png',overlay)
raw=image[y:y+h,x:x+w];masked=raw.copy();masked[(seg.room_mask|seg.corridor_mask)==0]=0
for name,data in [('actual_cropped_roi',raw),('actual_masked_roi',masked),('actual_edge_mask',seg.edge_mask)]:
    imwrite_unicode(out/(name+'.png'),data)

def font(n):return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
def canvas(size,title,subtitle):
    im=Image.new('RGB',size,(18,25,33));d=ImageDraw.Draw(im)
    d.text((28,18),title,font=font(27),fill=(235,241,247))
    d.text((28,59),subtitle,font=font(17),fill=(172,187,204))
    return im,d
def rgb(im):return Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))

yim,draw=canvas((1260,760),'YOLO入口检测｜触发回退的原始样本',
    '读取已保存的检测结果；坐标单位为参考ROI像素，原点在ROI左上角。')
bbox=a['detections'][0]['bbox'];u,v=a['roi_entrance'];full=rgb(image);fd=ImageDraw.Draw(full)
fd.rectangle(bbox,outline=(66,238,175),width=4)
full.thumbnail((660,610),Image.Resampling.LANCZOS);yim.paste(full,(28,100))
draw.text((28,720),'完整ROI（仅缩放显示）',font=font(18),fill=(180,195,208))
zoom=rgb(image).crop((540,550,730,750)).resize((456,480),Image.Resampling.NEAREST)
zd=ImageDraw.Draw(zoom)
zd.rectangle([(bbox[0]-540)*2.4,(bbox[1]-550)*2.4,(bbox[2]-540)*2.4,(bbox[3]-550)*2.4],outline=(66,238,175),width=3)
yim.paste(zoom,(760,106))
draw.text((760,604),'入口检测置信度：96.43%',font=font(22),fill=(66,238,175))
draw.text((760,641),f'中心：({u:.2f}, {v:.2f})',font=font(20),fill='white')
draw.text((760,677),'绿色框 = 检测框；此处确实有门图标',font=font(18),fill=(180,195,208))
yim.save(out/'01_yolo_detection.png')

comp=raw.copy()
template_edges=cv2.Canny(prepared.map_mask,40,100)  # visualization outline only; NOT matching edges
source_edges=np.zeros((floor.height,floor.width),np.uint8)
source_edges[cy:cy+template_edges.shape[0],cx:cx+template_edges.shape[1]]=template_edges
warped=cv2.warpAffine(source_edges,candidate.matrix,(image.shape[1],image.shape[0]),flags=cv2.INTER_NEAREST)[y:y+h,x:x+w]
comp[warped>0]=(80,235,175)
lim,ld=canvas((1120,1320),'回退前局部CV结果｜15张地图同分',
    '01号仅作为同分代表展示，并非确认地图；掩膜及CV边缘来自共享定位器实际预处理。')
panels=[('实际匹配裁剪 223×238',rgb(raw)),('实际结构掩膜覆盖的ROI',rgb(masked)),
    ('实际CV边缘',Image.fromarray(seg.edge_mask).convert('RGB')),('01号最佳位置：模板轮廓贴合',rgb(comp))]
for idx,(label,pic) in enumerate(panels):
    px=28+(idx%2)*550;py=108+(idx//2)*568
    ld.text((px,py),label,font=font(21),fill=(224,233,243))
    lim.paste(pic.resize((446,476),Image.Resampling.NEAREST),(px,py+40))
ld.text((28,1248),'01—15号：均为68.8515%；预测点与最佳位置每轴偏差≤1.13个ROI像素。',font=font(20),fill=(175,231,207))
ld.text((28,1282),'回退规则：局部只有一个匹配峰时需≥70%；本次68.85%未通过。',font=font(20),fill=(245,199,131))
lim.save(out/'02_local_search_result.png')
summary=dict(source_report=str(out.parent/'replay.json'),run=0,yolo=a['detections'],
    actual_crop=list(bounds),fallback_reason=a['fallback_reason'],
    representative='01 (tie order only, not confirmed identity)',
    all_maps=[dict(map_id=k.split('/')[2],score=v['top_k_candidates'][0]['score'],
        best_position=v['best_position'],local_peak_count=len(v['top_k_candidates']),position_margin=v['confidence']) for k,v in ranking],
    pipeline_replay_equal_to_saved=True)
(out/'review.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(out)
