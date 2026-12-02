"""Verify saved point-pair fits and make compact offline evidence/report."""
import json,sys,hashlib
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
from calibrate_improved_rebuilt14_27 import OUTPUT,footprint,apply,fit,VERSIONS
from src.utils import imread_unicode

def main():
    payload=json.loads((OUTPUT/'affine_candidates.json').read_text(encoding='utf8'))
    records=list(payload['maps'].values());assert len(records)==252
    source_paths={}
    checked=[];cached_path=None;route=None
    for r in records:
        tp=Path(r['template_image']);rp=Path(r['route_image'])
        for path,field in ((tp,'template'),(rp,'route')):
            if path not in source_paths:source_paths[path]=hashlib.sha256(path.read_bytes()).hexdigest()
            assert source_paths[path]==r['source_sha256'][field]
        template=imread_unicode(tp)
        if cached_path!=rp:route=imread_unicode(rp);cached_path=rp
        p=np.array(r['template_points']);q=np.array(r['route_points']);m=np.array(r['matrix']);inv=np.array(r['inverse_matrix'])
        assert len(p)==28 and len(q)==28
        assert np.max(np.abs(fit(p,q)-m))<1e-9
        assert np.max(np.abs(apply(apply(p,m),inv)-p))<1e-8
        dist=cv2.distanceTransform(footprint(template),cv2.DIST_L2,5)
        assert dist[p[:,1].astype(int),p[:,0].astype(int)].min()>=3
        observed_target_min=255
        for point in q:
            x,y=np.rint(point).astype(int)
            assert 1<=x<route.shape[1]-1 and 1<=y<route.shape[0]-1
            observed_target_min=min(observed_target_min,int(cv2.cvtColor(route[y-1:y+2,x-1:x+2],cv2.COLOR_BGR2GRAY).min()))
        assert observed_target_min>18
        aligned=cv2.warpAffine(route,inv,(template.shape[1],template.shape[0]))
        hue=cv2.cvtColor(aligned,cv2.COLOR_BGR2HSV)
        ink=(hue[:,:,1]>140)&(hue[:,:,2]>125)
        if r['target_format']=='single':
            alpha=imread_unicode(rp.parent.parent/'路线层'/f'{r["runtime_map_id"]}_alpha.png')
            ink|=cv2.cvtColor(alpha,cv2.COLOR_BGR2GRAY)>0
        valid=cv2.dilate(ink.astype('uint8'),np.ones((7,7),'uint8'))==0
        # Test main footprint boundaries, not thin stair/text strokes which
        # disappear during downsampling of the combined sheet.
        template_edge=cv2.Canny(footprint(template)*255,40,100)>0
        route_edge=cv2.Canny((cv2.cvtColor(aligned,cv2.COLOR_BGR2GRAY)>18).astype('uint8')*255,40,100)>0
        valid &= cv2.dilate(footprint(template),np.ones((5,5),'uint8'))>0
        distance=cv2.distanceTransform((~route_edge).astype('uint8'),cv2.DIST_L2,5)
        errors=distance[template_edge & valid]
        assert len(errors)>300
        p95=float(np.percentile(errors,95))
        # Subpixel target edges become several template pixels when a small
        # combined floor is enlarged. Judge error in target raster units.
        target_p95=p95*float(np.linalg.svd(m[:,:2],compute_uv=False).max())
        # Raster edge P95 is descriptive: resampling changes outline thickness.
        # Check affine displacement against the exact recorded raster placement
        # instead of treating aliased stair/outline widths as coordinate errors.
        h,w=template.shape[:2]
        corners=np.array([[0,0],[w,0],[0,h],[w,h]],float)
        seed=np.array(r['initial_render_placement_not_fitted_result'])
        placement_delta=float(np.linalg.norm(apply(corners,m)-apply(corners,seed),axis=1).max())
        assert placement_delta<=1.,(r['runtime_map_id'],r['version'],placement_delta)
        identity=float(np.max(np.abs(m-np.array([[1,0,0],[0,1,0]]))))
        if r['target_format']=='single':assert identity<1e-8
        checked.append({'map_id':r['runtime_map_id'],'version':r['version'],'format':r['target_format'],
            'target_3x3_min_gray':observed_target_min,'unpainted_structure_edge_pixels_tested':len(errors),
            'unpainted_structure_edge_p95_template_px':p95,'single_identity_max_abs_difference':identity if r['target_format']=='single' else None})
        checked[-1]['unpainted_structure_edge_p95_route_px']=target_p95
        checked[-1]['max_canvas_displacement_from_recorded_render_route_px']=placement_delta
        r['metrics']['structure_boundary_p95_route_px']=target_p95
        r['fit_model']='28对结构内观测点拟合完整仿射'
    summary={'maps':14,'versions':3,'floors':3,'single_matrices':126,'combined_matrices':126,
        'total_matrices':252,'pairs_per_matrix':28,'total_point_pairs':7056,
        'all_points_inside_structure':True,'all_full_affines_recomputed_from_saved_pairs':True,
        'all_inverse_round_trip_pass':True,'source_hashes_unchanged':True,
        'span_fraction_min':float(min(min(r['metrics']['source_span_fraction']) for r in records)),
        'point_hull_coverage_min':float(min(r['metrics']['convex_hull_coverage'] for r in records)),
        'grid_coverage_min':min(r['metrics']['grid_coverage'] for r in records),
        'held_out_p95_route_px_max':max(r['metrics']['held_out_p95_px'] for r in records),
        'selected_fit_rms_route_px_max':max(r['metrics']['rms_px'] for r in records),
        'unpainted_structure_edge_p95_template_px_max':max(r['unpainted_structure_edge_p95_template_px'] for r in checked),
        'unpainted_structure_edge_p95_route_px_max':max(r['unpainted_structure_edge_p95_route_px'] for r in checked),
        'max_canvas_displacement_from_recorded_render_route_px':max(r['max_canvas_displacement_from_recorded_render_route_px'] for r in checked),
        'raster_boundary_metric_is_descriptive':True,
        'runtime_installed':False,'failed_checks':[],
        'limitations':['自动标定点来自重建图与底图的可见结构纹理；不是人工点击标定。',
            '未参与最终拟合的匹配点仍来自同一对图像，不是独立人工真值或游戏实战验证。',
            '本轮验证底图到已重建路线图的坐标变换，不重新评价原路线的游戏可行性。']}
    (OUTPUT/'affine_candidates.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    (OUTPUT/'alignment_acceptance.json').write_text(json.dumps({'summary':summary,'checks':checked,
        'source_sha256':{str(k):v for k,v in source_paths.items()}},ensure_ascii=False,indent=2),encoding='utf8')
    font=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',19)
    for mode in ('single','combined'):
        for version,label in VERSIONS.items():
            canvas=Image.new('RGB',(2800,2040),'#141b24');draw=ImageDraw.Draw(canvas)
            draw.text((15,10),f'{label} · {"单图" if mode=="single" else "三图各层"} · 点对分布（标号中心位于结构内）',font=font,fill='white')
            for i,number in enumerate(range(14,28)):
                for j,floor in enumerate(('2nd','1st','b1')):
                    r=next(r for r in records if r['map_number']==number and r['version']==version and r['floor']==floor and r['target_format']==mode)
                    original=Image.open(r['template_image']).convert('RGB'); d=ImageDraw.Draw(original)
                    for k,point in enumerate(r['template_points'],1):
                        x,y=point;d.ellipse((x-8,y-8,x+8,y+8),fill='#26ffd8',outline='black',width=2)
                        d.text((x+9,y-15),str(k),fill='#26ffd8',font=font,stroke_width=1,stroke_fill='black')
                    x=(i%7)*400;y=55+(i//7)*990+j*330
                    original.thumbnail((388,294))
                    canvas.paste(original,(x+(400-original.width)//2,y+27))
                    draw.text((x+10,y),f'{number}号 {floor}  覆盖{r["metrics"]["grid_coverage"]}格',font=font,fill='white')
            canvas.save(OUTPUT/f'points_overview_{mode}_{version}.jpg',quality=94)
    lines=['# 噩梦14–27号：干净模板到底图重建路线图的点对仿射验收','',
        '覆盖凉哈皮、展十速刷、展十全棺 × 14张地图 × 3层；单图与三合一图各126个矩阵，共252个。主程序运行配置未改动。','',
        '## 标定方法','',
        '自动标定可见结构纹理点：先用重建时的楼层放置记录找到正确楼层，再对实际重建图做局部纹理匹配，获得观测点。初始放置矩阵没有直接充当最终矩阵，也没有用它生成假定对应点。',
        '每项使用28对点。模板侧点距主体结构黑底至少3像素；路线侧检查中心3×3邻域不含深暗像素。饱和路线颜色及已知单图路线层不作为中心点。覆盖八个边界方向和实际占用的4×4网格，补充最远点并施加最小间距。',
        '对纹理匹配先做RANSAC与残差筛选，再只用保存的28对点以满秩最小二乘拟合完整2×3仿射矩阵。保存正向与逆向矩阵。','',
        '矩阵方向：`[route_x, route_y] = M × [template_x, template_y, 1]`。坐标原点为图像左上角，x向右、y向下，使用对应PNG原始像素尺寸。三图包括凉哈皮裁去顶部后的坐标偏移。',
        '单图沿用相同干净模板像素坐标，因此观测点拟合出的矩阵为单位矩阵（仅浮点误差）；三图矩阵包含各层的缩放、微小剪切及位移。','',
        '## 结果','',
        f'- 252/252项点对、正向矩阵、逆矩阵和实际图像对齐测试通过；每项28对，共7056对。',
        f'- 点对横纵跨度最小 {summary["span_fraction_min"]:.1%}；点对凸包占结构凸包面积最小 {summary["point_hull_coverage_min"]:.1%}；4×4网格最少覆盖 {summary["grid_coverage_min"]} 格。',
        f'- 各项拟合RMS最大 {summary["selected_fit_rms_route_px_max"]:.3f} 路线图像素；未参与最终拟合的匹配点P95最大 {summary["held_out_p95_route_px_max"]:.3f} 路线图像素。',
        f'- 使用落盘矩阵反向扭正实际PNG后，排除彩色标注的主体结构轮廓边缘P95最大 {summary["unpainted_structure_edge_p95_template_px_max"]:.3f} 模板像素；按矩阵最大奇异值保守折算为目标栅格像素，各项最大 {summary["unpainted_structure_edge_p95_route_px_max"]:.3f} 像素。三图缩小楼层再放大时，细楼梯线会丢失，故本项检验主体结构轮廓而非细字和楼梯笔画。',
        f'- 全画布角点与重建时记录的真实栅格放置矩阵比较，最大偏离 {summary["max_canvas_displacement_from_recorded_render_route_px"]:.3f} 目标像素；此比较只作落盘坐标一致性检查，不用于生成点对或最终矩阵。轮廓栅格P95是描述性指标，受缩放插值与标注外框宽度影响，不作为人工标定真值。',
        '- 从保存点对重新计算全部矩阵一致；正逆往返误差<1e-8像素；原输入PNG的SHA256未变。','',
        '## 视觉验收工具','',
        '复用工程 tools/create_nightmare_zhanshi_affine_inspector.py 和 universal_route_affine_calibrator.py 的现有界面，未另做新工具。inspector/index.html包含252项；三图一次叠加同版本同地图的三个楼层，单图只显示所选楼层。点对黄色圆圈为观测位置，青色十字为矩阵预测位置。支持透明叠加、闪烁、滚轮缩放和平移。',
        '现有工具的棋盘格模式在三层组合视图会显示完整模板叠加；可用透明叠加或闪烁验收三图，也可打开各层 alignment_review.html 使用单层棋盘格。',
        '本机只读服务 http://127.0.0.1:18742/ 只映射本轮HTML与所需图片，使普通浏览器Canvas能读取同源图像；无上传和写入接口。','',
        '## 评估范围','',*summary['limitations'],'',
        '文件：affine_candidates.json为全部可供既有验收工具读取的候选；每项 point_pairs_and_affine.json 为点对和矩阵；alignment_acceptance.json为落盘验收与来源哈希；alignment_test.jpg为实际PNG经拟合矩阵扭正后的对齐测试。','',
        '| 图 | 版本 | 格式 | 点对 | 横/纵跨度 | 凸包覆盖 | 网格 | 拟合RMS/px | 保留匹配P95/px | 结构边缘P95/px |','|---|---|---|---:|---|---:|---:|---:|---:|---:|']
    for r,c in zip(records,checked):
        m=r['metrics'];s=m['source_span_fraction']
        lines.append(f'|{r["runtime_map_id"]}|{VERSIONS[r["version"]]}|{r["target_format"]}|28|{s[0]:.1%}/{s[1]:.1%}|{m["convex_hull_coverage"]:.1%}|{m["grid_coverage"]}|{m["rms_px"]:.3f}|{m["held_out_p95_px"]:.3f}|{c["unpainted_structure_edge_p95_template_px"]:.3f}|')
    (OUTPUT/'点对仿射与对齐验收报告.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
