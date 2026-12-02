"""Summarize completed offline validation without modifying app files."""
import hashlib
import html
import json
from pathlib import Path
import statistics
import offline_phosphorosis_wide_region as ex


def main():
    root=ex.OUT.parent
    report=json.loads((ex.OUT/'report_extended.json').read_text(encoding='utf-8'))
    validation=json.loads((ex.OUT/'validation.json').read_text(encoding='utf-8'))
    rows=report['cases']+validation['extra_cases']
    source_hash=hashlib.sha256(Path(ex.__file__).read_bytes()).hexdigest()
    assert source_hash==validation['frozen_implementation_sha256']
    for file,digest in report['production_hashes'].items():
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest
    lookup={r['name']:r for r in rows}
    primary=lookup['230910_development']
    retention=primary['wide_interior_sample']['new']*100
    pose_error=max(abs(v) for c in validation['checks'] for v in c.get('error',[]))
    timings=[lookup[n]['adaptive']['elapsed_ms'] for n in ('230910_development','nightmare12_b1','nightmare12_b2')]
    readme=f'''# 磷光症宽灰区：离线验证结果

当前有效版本：`v6_keep_ui`。仅离线，不接入G，不改正式源码/共享配置/Scale/模型。用户明确要求底部14%继续屏蔽；`v5`曾尝试放开整条底部屏蔽，现已作废，不能用于接入。

## 已验证的结果

- 用户23:09:10样本：实际裁剪由{primary['old_bounds'][2]}×{primary['old_bounds'][3]}变为{primary['new_bounds'][2]}×{primary['new_bounds'][3]}。诊断选定的宽灰区内部17318像素，现行保留0%，新方案保留{retention:.2f}%。这是局部取样保留率，不是全图分割准确率。
- 三张主样本的选定清晰窄通道检查区均保留100%；选定背景检查区新误收率均为0%。检查框见各样本evaluation_regions.png，未输入算法。
- 已人工确认的噩梦12号-1/-2楼，在1440p、1080p、720p六组回放均保持12号与对应楼层，平移坐标最大分量误差{pose_error:.3f}px。
- 4张无地图游戏画面与2张合成纯背景/渐变均未产生可接受的地图匹配。无地图画面的语义掩膜仍可能包含实景纹理；不能据此声称已经完成可靠的“地图打开状态”检测。
- 初始入口只有少量结构的参考图仍无可接受候选；其宽灰区域可保留在裁剪中，但不因此强行确认地图。
- {len(rows)}次回放（15张真实源图、2张合成负例、6次缩放回放，包含同局相关帧），{validation['passed']}项条件通过，{validation['failed']}项失败；其中23项检查底部14%仍排除。不是23局独立实战，困难地图尚未专项验收。

## 方案实现

1. 使用已有图标排除、语义预处理的可靠窄通道内部提取颜色种子。原宽度规则只提供种子，不能直接否定宽灰区域。
2. 同帧学习Lab前景/背景颜色，剔除受背景污染的暗种子；对较暗区域辅助比较同帧色相/饱和度。候选由原始RGB重建，避免此前的未知区域判定先删掉有用像素。
3. 受颜色与种子/房间邻接约束的区域扩展，再用GrabCut细化。没有从模板补画，没有指定入口位置，没有YOLO参与。
4. 裁剪保留可靠结构与受约束的疑似区域；匹配中的疑似灰区权重64/255，可靠区域255/255。疑似轮廓不生成墙线，真实边缘约束只用于可靠结构。
5. 原静态UI屏蔽保持，尤其底部14%；末端再次约束所有语义类别，阻止语义填补将UI像素填回。

## 重要边界

- 用户23:09这局真实地图编号未确认。当前14/10/07候选可能很接近，720p首位也会变化；绝不将高匹配分数等同已确定地图，手动确认规则不变。
- 剩余模糊边界没有完整人工真值，不能宣称全部宽灰区都恢复正确。UI屏蔽区内的地图缺失按用户要求不作为错误。
- CPU4线程三个主要1440p样本的新增分割耗时约{min(timings)/1000:.2f}–{max(timings)/1000:.2f}秒，不包含原预处理、模板匹配或采集；这是未优化离线实现，不能作为实时性能交付。
- 初版v1将被污染的暗色种子当作前景，曾导致背景扩张，失败产物保留。v2–v4为迭代记录。v6是按用户最新UI约束选定的实验结果，尚未正式接入。

## 复现与产物

使用项目原Python环境，在项目根目录运行：

```powershell
& 'D:/IVH/.venv/Scripts/python.exe' tools/offline_phosphorosis_wide_region.py --suite extended
& 'D:/IVH/.venv/Scripts/python.exe' tools/validate_phosphorosis_gray_offline.py
& 'D:/IVH/.venv/Scripts/python.exe' tools/report_phosphorosis_gray_offline.py
```

`v6_keep_ui/report_extended.json`记录输入SHA、种子颜色、耗时、旧新候选及裁剪坐标；`validation.json`记录缩放回放、局部检查区和全部验证条件。各样本保存原尺寸裁剪、掩膜、强/弱证据、种子及对照图。

主实验代码SHA256：`{source_hash}`。报告内保存正式文件哈希，并在结束时核查未变。
'''
    (root/'README.md').write_text(readme,encoding='utf-8')
    links=[('侧门宽灰区', '230910_development'),('噩梦12：-1楼','nightmare12_b1'),('噩梦12：-2楼','nightmare12_b2')]
    body=''.join(f'<section><h2>{html.escape(title)}</h2><img src="v6_keep_ui/{name}/comparison.png"><p><a href="v6_keep_ui/{name}/new_cropped_roi.png">原尺寸裁剪</a> · <a href="v6_keep_ui/{name}/new_masked_roi.png">原尺寸掩膜</a> · <a href="v6_keep_ui/{name}/evaluation_regions.png">检查区域</a></p></section>' for title,name in links)
    index=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>磷光症宽灰区离线验证</title><style>body{{background:#101721;color:#e8edf3;font:17px/1.7 "Microsoft YaHei",sans-serif;margin:40px auto;max-width:1100px;padding:0 24px}}h1{{font-size:30px}}section{{margin:36px 0;padding:22px;background:#18222f;border-radius:14px}}img{{width:100%;height:auto}}a{{color:#80d5ed}}.note{{color:#a9bed0}}</style><h1>侧门宽灰区 · 离线验证</h1><p>底部14%继续屏蔽。当前结果未接入正式程序。</p><p>检查区保留率 {retention:.2f}% · {validation['passed']}项条件通过 · 真实程序文件哈希不变</p><p class="note">百分比只对应人工选定的内部检查区，不是全图准确率。新宽灰区作为低权重证据，不用于自动锁图。新增分割约{min(timings)/1000:.2f}–{max(timings)/1000:.2f}秒，仍需优化。</p>{body}<p><a href="README.md">完整说明</a> · <a href="v6_keep_ui/validation.json">验证记录</a></p></html>'''
    (root/'index.html').write_text(index,encoding='utf-8')
    (root/'CURRENT.json').write_text(json.dumps(dict(selected='v6_keep_ui',bottom_14_percent_excluded=True,production_enabled=False,
        discarded_variant='v5',discard_reason='User explicitly requires full bottom 14% UI exclusion',checks_passed=validation['passed'],checks_failed=validation['failed'],
        source_sha256=source_hash,primary_retention=retention,known_pose_max_component_error=pose_error,primary_added_segmentation_ms=timings),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(retention=retention,pose_error=pose_error,passed=validation['passed'],failed=validation['failed'],timings_ms=timings),ensure_ascii=False))


if __name__=='__main__':main()
