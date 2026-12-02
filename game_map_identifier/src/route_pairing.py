"""Offline, colour-independent template discovery for user route sheets.

Pairing is a review stage, never an installation or implicit reconstruction.
No filename/author/colour assumptions and no requirement for all floors.
"""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .route_reconstruction import MODES, read_image, write_image, structure_mask, template_catalog

VERSION = 1
LIMITS = (350, 500, 800, 1400)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def floor_label(floor):
    return {'b1': '地下室', '1st': '1楼', '2nd': '2楼'}.get(floor, floor+'楼')


def features(image, limit):
    scale = min(1., limit / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.normalize(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), None, 0, 255, cv2.NORM_MINMAX)
    kp, des = cv2.SIFT_create(nfeatures=7000, contrastThreshold=.015, edgeThreshold=15).detectAndCompute(gray, None)
    return np.float32([k.pt for k in kp]).reshape(-1, 2)/scale, des


def fit_features(tp, td, rp, rd, bounds):
    if td is None or rd is None or min(len(td), len(rd)) < 12:
        return None
    # Exact nearest neighbours make equal-score candidates reproducible.
    pairs = cv2.BFMatcher().knnMatch(td, rd, k=2)
    good = sorted([a for pair in pairs if len(pair) == 2 for a, b in [pair]
                   if a.distance < .78*b.distance], key=lambda a: (a.distance, a.queryIdx, a.trainIdx))
    unique = {}
    for m in good:
        unique.setdefault(tuple(np.rint(rp[m.trainIdx]/2).astype(int)), m)
    good = list(unique.values())
    if len(good) < 12:
        return None
    src = np.float32([tp[m.queryIdx] for m in good])
    dst = np.float32([rp[m.trainIdx] for m in good])
    # Similarity fit resists repeated-room false positives and route text.
    matrix, valid = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
        ransacReprojThreshold=3., maxIters=6000, confidence=.999)
    if matrix is None:
        return None
    keep = valid.ravel().astype(bool)
    count = int(keep.sum())
    _, _, w, h = bounds
    spread = np.ptp(src[keep], axis=0)/np.maximum([w, h], 1)
    hull = cv2.contourArea(cv2.convexHull(src[keep]))/max(w*h, 1)
    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    error = np.linalg.norm(src[keep]@matrix[:, :2].T+matrix[:, 2]-dst[keep], axis=1)
    if count < 12 or spread.min() < .30 or hull < .07 or not .06 <= scale <= 15:
        return None
    return dict(inliers=count, matches=len(good), span_xy=spread.tolist(), hull_fraction=float(hull),
                median_error_px=float(np.median(error)), p95_error_px=float(np.percentile(error, 95)),
                template_to_source=matrix.tolist())


def rank_maps(floors):
    grouped = {}
    for row in floors:
        key = (row['mode'], row['map_id'])
        grouped.setdefault(key, []).append(row)
    candidates = []
    for (mode, number), entries in grouped.items():
        entries.sort(key=lambda r: (np.mean(np.asarray(r['source_polygon']), axis=0)[1], r['floor']))
        # Two matched floors must correspond to distinct image regions.
        conflict = False
        for i, a in enumerate(entries):
            pa = np.float32(a['source_polygon'])
            for b in entries[i+1:]:
                pb = np.float32(b['source_polygon'])
                inter, _ = cv2.intersectConvexConvex(pa, pb)
                if inter/max(min(cv2.contourArea(pa), cv2.contourArea(pb)), 1) > .45:
                    conflict = True
        score = sum(min(e['inliers'], 120) for e in entries)
        candidates.append(dict(candidate_id=mode+':'+number, mode=mode, map_id=number,
                               score=score, region_conflict=conflict, floors=entries))
    candidates.sort(key=lambda c: (-c['score'], c['mode'], c['map_id']))
    if not candidates:
        return candidates, 'unmatched'
    best = candidates[0]
    lead = len(candidates) == 1 or best['score'] >= candidates[1]['score']*1.35+4
    strong = max(f['inliers'] for f in best['floors']) >= 20
    return candidates, 'suggested' if lead and strong and not best['region_conflict'] else 'ambiguous'


def pair_route(root, source, *, mode=None, progress=lambda _: None):
    start = time.perf_counter()
    source = Path(source).resolve()
    route = read_image(source)
    rp, rd = features(route, 2800)
    modes = [mode] if mode else list(MODES)
    records = [(m, number, floor, path) for m in modes
               for (number, floor), path in sorted(template_catalog(Path(root), m).items())]
    accepted = []
    for index, (m, number, floor, path) in enumerate(records):
        progress(f'地图配对 {index}/{len(records)} · {MODES[m]} {number} / {floor_label(floor)}')
        if rd is None or len(rd) < 12:
            break
        clean = read_image(path)
        bounds = cv2.boundingRect(structure_mask(clean))
        best = None
        for limit in LIMITS:
            tp, td = features(clean, limit)
            fit = fit_features(tp, td, rp, rd, bounds)
            if fit and (best is None or (fit['inliers'], -fit['median_error_px']) >
                        (best['inliers'], -best['median_error_px'])):
                best = fit
        if best:
            x, y, w, h = bounds
            corners = np.float32([[x,y], [x+w,y], [x+w,y+h], [x,y+h]])
            mat = np.asarray(best['template_to_source'])
            polygon = corners@mat[:, :2].T+mat[:, 2]
            rh, rw = route.shape[:2]
            inter, _ = cv2.intersectConvexConvex(np.float32(polygon),
                np.float32([[0,0], [rw,0], [rw,rh], [0,rh]]))
            coverage = float(inter/max(cv2.contourArea(np.float32(polygon)), 1))
            if coverage < .75:
                continue
            accepted.append(dict(mode=m, map_id=number, floor=floor, template_file=str(path.resolve()),
                template_sha256=digest(path), source_polygon=polygon.tolist(), coverage=coverage, **best))
    completed=len(records) if rd is not None and len(rd)>=12 else 0
    progress(f'地图配对 {completed}/{len(records)} · 正在生成配对结果')
    candidates, status = rank_maps(accepted)
    return dict(schema_version=VERSION, status=status, source_file=str(source), source_sha256=digest(source),
                source_size=[route.shape[1], route.shape[0]], mode_filter=mode,
                templates_searched=completed, candidates=candidates,
                elapsed_seconds=time.perf_counter()-start, requires_confirmation=True)


def export_pairing(report, output):
    """Portable review: original, clean floor, aligned contour, and JSON contract."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    route = read_image(Path(report['source_file']))
    write_image(output/'source.png', route)
    rows = []
    for i, candidate in enumerate(report['candidates'][:5]):
        cards = []
        for j, floor in enumerate(candidate['floors']):
            clean = read_image(Path(floor['template_file']))
            prefix = f'candidate_{i+1}_floor_{j+1}'
            write_image(output/(prefix+'_clean.png'), clean)
            mat = np.float64(floor['template_to_source'])
            aligned = cv2.warpAffine(route, cv2.invertAffineTransform(mat), (clean.shape[1], clean.shape[0]))
            write_image(output/(prefix+'_source.png'), aligned)
            edges = cv2.Canny(clean, 30, 70)
            overlay = aligned.copy()
            overlay[edges > 0] = (160, 230, 185)
            write_image(output/(prefix+'_overlay.png'), overlay)
            floor['preview_prefix'] = prefix
            cards.append(f'<article><h3>{html.escape(floor_label(floor["floor"]))}</h3><div class="comparison">'+
                ''.join(f'<figure><img loading="lazy" src="{prefix}_{kind}.png"><figcaption>{label}</figcaption></figure>'
                    for kind, label in [('source','原图对应区域'),('clean','编号干净底图'),('overlay','绿色轮廓对齐参考')])+
                f'</div><p>{floor["inliers"]} 个结构匹配点 · 待人工核对</p></article>')
        rows.append(f'<section><h2>{html.escape(MODES[candidate["mode"]])} · {candidate["map_id"]}号</h2>'+
            f'<p>候选标识：<code>{candidate["candidate_id"]}</code></p>'+''.join(cards)+'</section>')
    title = {'suggested':'已找到建议配对', 'ambiguous':'候选接近，请手动核对', 'unmatched':'暂未找到可靠配对'}[report['status']]
    empty = '<p>可指定模式缩小范围、更换清晰原图，或在原导入工具中手动选择编号和楼层。</p>'
    page = ('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>地图配对预览</title><style>
*{box-sizing:border-box}body{background:#111715;color:#f0f3ed;font:15px/1.6 "Microsoft YaHei UI",sans-serif;margin:0;padding:32px}
header{max-width:1400px;margin:auto}h1{font-size:28px}h2{font-size:20px}h3{margin:0;color:#b6ddc8}p{color:#b3bdb4}main{display:grid;grid-template-columns:320px 1fr;gap:24px;max-width:1400px;margin:auto}
aside,section{background:#19211e;border:1px solid #34423a;border-radius:12px;padding:20px;margin-bottom:20px}aside{align-self:start;position:sticky;top:24px}img{max-width:100%;height:300px;object-fit:contain;background:#111715;border-radius:6px}aside img{height:auto;max-height:650px;width:100%}
article{border-top:1px solid #34423a;padding-top:18px;margin-top:18px}.comparison{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}figure{margin:10px 0 0}figcaption{font-size:12px;color:#b3bdb4}code{color:#b6ddc8}a{color:#b6ddc8}@media(max-width:850px){main{display:block}aside{position:static}.comparison{grid-template-columns:1fr}}
</style>'''+f'<header><h1>{title}</h1><p>查看原图与配对底图，确认编号和楼层后再重建。未出现的楼层不会自动补入。</p></header>'+
        '<main><aside><h2>导入原图</h2><a href="source.png"><img src="source.png" alt="完整原图"></a><p>原图完整保留 · 可点击放大</p></aside><div>'+(''.join(rows) or empty)+
        '<p>结构配对不代表路线提取已经合格；下一步仍需检查水印、细线和文字。</p></div></main></html>')
    (output/'index.html').write_text(page, encoding='utf-8')
    (output/'pairing.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return output/'pairing.json'


def confirmed_candidate(root, report_path, candidate_id):
    """Bind explicit selection to unchanged source and current canonical templates."""
    report = json.loads(Path(report_path).read_text(encoding='utf-8'))
    if report.get('schema_version') != VERSION:
        raise ValueError('配对报告版本不兼容。')
    if digest(report['source_file']) != report['source_sha256']:
        raise ValueError('原图已变化，请重新配对。')
    candidates = [c for c in report['candidates'] if c['candidate_id'] == candidate_id]
    if len(candidates) != 1 or not candidates[0]['floors']:
        raise ValueError('请选择报告中的有效候选。')
    candidate = candidates[0]
    if candidate['region_conflict']:
        raise ValueError('候选楼层区域重叠，请逐层手动选择，不能批量确认。')
    catalog = template_catalog(Path(root), candidate['mode'])
    floors = set()
    for row in candidate['floors']:
        key = (candidate['map_id'], row['floor'])
        if key not in catalog or row['floor'] in floors or digest(catalog[key]) != row['template_sha256']:
            raise ValueError('底图或楼层清单已变化，请重新配对。')
        floors.add(row['floor'])
    return report, candidate
