"""Copy verified route originals into template-numbered difficulty/author folders."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
from match_phosphorosis_route_files import BASE,OUT

rows=json.loads((OUT/'matches.json').read_text(encoding='utf-8'))
destination=BASE/'路线图'
plan=[]
seen=set()
for row in rows:
    best,runner=row['ranking'][:2]
    assert best['score']>=70 and best['score']-runner['score']>=40
    for floor in (2,3):
        ranked=sorted(row['ranking'],key=lambda c:next(f['inliers'] for f in c['floors'] if f['floor']==floor),reverse=True)
        assert ranked[0]['number']==best['number']
    source=Path(row['source'])
    target=destination/row['difficulty']/row['author']/(best['number']+source.suffix.lower())
    assert target not in seen
    seen.add(target)
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
        raise RuntimeError(f'Refusing to replace different existing file: {target}')
    plan.append((row,source,target,digest))

manifest=[]
for row,source,target,digest in plan:
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():shutil.copy2(source,target)
    assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
    best=row['ranking'][0]
    manifest.append(dict(难度=row['difficulty'],版本=row['author'],底图序号=best['number'],
        整理后文件=str(target.relative_to(destination)),原始文件=str(source),
        干净模板目录=str(Path(best['floors'][0]['template']).parent),
        几何匹配点数=best['score'],次选序号=row['ranking'][1]['number'],
        次选匹配点数=row['ranking'][1]['score'],SHA256=digest))
manifest.sort(key=lambda r:(r['难度'],r['版本'],r['底图序号']))
with (destination/'序号对应表.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(manifest[0]));writer.writeheader();writer.writerows(manifest)
(destination/'序号对应表.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')

auxiliary=[]
source_set={str(p) for _,p,_,_ in plan}
for author in ['凉哈皮','展十']:
    auxiliary.extend(str(p) for p in (BASE/f'{author}1108').rglob('*') if p.is_file() and str(p) not in source_set)
note='''路线图整理说明（2026-11-08）

文件名使用现有 default-with-background 干净模板目录的两位序号，例如 01.jpg。
目录结构：路线图 / 困难或噩梦 / 凉哈皮或展十 / 序号.jpg。
原始作者编号与干净底图编号不同；图内印刷的编号保留，文件名才是程序干净模板对应序号。

已核对并复制56张原始单图：
困难 / 凉哈皮：14张，01～05、07～15。
困难 / 展十：12张，01～05、07、08、10～13、15。当前来源缺少对应09、14的单张路线图。
噩梦 / 凉哈皮：15张，01～15。
噩梦 / 展十：15张，01～15。
困难06缺少现有干净模板，本次不虚构该编号的对应关系。

核对依据：每个候选分别比较负二、负三层几何结构，两层单独最佳结果一致，并复核可视化结构对照；不是按作者原编号直接重命名，也不是只看入口。
楼层换算：floor-4=-1层，floor-3=-2层，floor-2=-3层，floor-1=-4层。
完整保留原图尺寸、内容、水印和图内说明；只复制并重命名，未覆盖、移动或修改来源文件。
56个副本均通过SHA256逐文件校验。CSV/JSON记录每张图的来源、模板目录与校验值。

下列教学/总览资料不对应单一地图序号，保留在来源目录，未混入编号路线图：
'''+''.join('- '+p+'\n' for p in auxiliary)
(destination/'整理说明.txt').write_text(note,encoding='utf-8-sig')
print(json.dumps(dict(destination=str(destination),copied=len(plan),auxiliary=len(auxiliary)),ensure_ascii=False))
