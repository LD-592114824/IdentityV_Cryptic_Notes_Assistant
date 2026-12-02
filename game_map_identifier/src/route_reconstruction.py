"""Offline user-route reconstruction; never mutates the application's assets.

Geometry registration and palette learning are deliberately independent. Colours
are learned from each image pair, not from an author's hard-coded HSV ranges.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import html
import json

import cv2
import numpy as np


MODES = {
    'misfortune-nightmare': '厄运之女 · 噩梦',
    'phosphorosis-difficulty': '磷光症 · 困难',
    'phosphorosis-nightmare': '磷光症 · 噩梦',
}


class RegistrationError(ValueError):
    pass


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'无法读取图像：{path}')
    if max(image.shape[:2]) > 16000 or image.shape[0] * image.shape[1] > 50_000_000:
        raise ValueError('图像过大，请先拆分路线图（最多 5000 万像素）。')
    return image


def write_image(path: Path, image: np.ndarray):
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f'无法编码：{path}')
    encoded.tofile(str(path))


def template_catalog(root: Path, mode: str) -> dict[tuple[str, str], Path]:
    if mode not in MODES:
        raise ValueError('不支持的模式')
    portable = root / 'templates' / 'catalog.json'
    if portable.is_file():
        records = json.loads(portable.read_text(encoding='utf-8'))
        if records.get('schema_version') != 1:
            raise ValueError('模板清单版本不兼容')
        result = {}
        for item in records['templates']:
            if item['mode'] != mode:
                continue
            path = (root / item['file']).resolve()
            if not path.is_relative_to((root/'templates').resolve()) or not path.is_file():
                raise ValueError('模板清单路径错误')
            key = (item['map_id'], item['floor'])
            if key in result:
                raise ValueError('模板清单含重复编号/楼层')
            result[key] = path
        return result
    if mode == 'misfortune-nightmare':
        directory = root.parent / 'game_map_localizer' / 'templates_nightmare_clean'
        configured=root/'config/config.json'
        if configured.is_file():
            settings=json.loads(configured.read_text(encoding='utf-8-sig'))
            value=settings.get('nightmare_clean_template_dir')
            if value:
                path=Path(value);directory=path if path.is_absolute() else root/path
        result = {}
        for path in sorted(directory.glob('nightmare_*_*.png')):
            _, number, floor = path.stem.split('_')
            if floor in ('b1', '1st', '2nd'):
                result[(number.zfill(2), floor)] = path
        return result
    from .phosphorosis_templates import load_catalog
    return {(f.map_id.zfill(2), str(f.game_floor)): f.path
            for f in load_catalog(root, mode.split('-')[1]).floors}


def structure_mask(image: np.ndarray) -> np.ndarray:
    border = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
    background = np.median(border, axis=0)
    return (np.max(np.abs(image.astype(np.float32) - background), axis=2) > 15).astype(np.uint8) * 255


def _features(image, limit=1800):
    ratio = min(1., limit / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    keypoints, descriptors = cv2.SIFT_create(nfeatures=10000, contrastThreshold=.012,
                                            edgeThreshold=15).detectAndCompute(gray, None)
    points = np.float32([p.pt for p in keypoints]).reshape(-1, 2) / ratio
    return points, descriptors


def register(template, route, point_pairs=None):
    """Return template -> original route affine and measured diagnostics.

    User points use {template: [[x,y],...], route: [[x,y],...]}; four or more
    distributed pairs are required so that accidental three-point fits cannot
    bypass the residual and coverage checks.
    """
    manual = point_pairs is not None
    if manual:
        src = np.asarray(point_pairs['template'], np.float32)
        dst = np.asarray(point_pairs['route'], np.float32)
        if src.ndim != 2 or src.shape[1] != 2 or dst.shape != src.shape or len(src) < 4:
            raise RegistrationError('至少需要 4 组分散的模板/路线图对应点。')
        if not np.isfinite(src).all() or not np.isfinite(dst).all():
            raise RegistrationError('对应点必须是有限坐标。')
        for points, image in ((src, template), (dst, route)):
            if (points < 0).any() or (points >= [image.shape[1], image.shape[0]]).any():
                raise RegistrationError('对应点超出图像范围。')
    else:
        tp, td = _features(template)
        # Multi-floor author sheets need enough pixels per floor, independently
        # of the single-template feature resolution.
        rp, rd = _features(route, limit=3200)
        if td is None or rd is None or min(len(td), len(rd)) < 8:
            raise RegistrationError('可用结构特征不足，请提供清晰原图或对应点。')
        pairs = cv2.BFMatcher().knnMatch(td, rd, k=2)
        good = sorted([p[0] for p in pairs if len(p) == 2 and p[0].distance < .78*p[1].distance],
                      key=lambda p: p.distance)
        unique = {}
        for match in good:
            unique.setdefault(tuple(np.rint(rp[match.trainIdx]/2).astype(int)), match)
        good = list(unique.values())
        src = np.float32([tp[m.queryIdx] for m in good]).reshape(-1, 2)
        dst = np.float32([rp[m.trainIdx] for m in good]).reshape(-1, 2)
    minimum = 4 if manual else 10
    if len(src) < minimum:
        raise RegistrationError(f'有效匹配点仅 {len(src)}，需要至少 {minimum} 个。')
    matrix, inliers = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC,
                    ransacReprojThreshold=3., maxIters=10000, confidence=.999)
    if matrix is None:
        raise RegistrationError('无法建立可靠的仿射关系。')
    keep = inliers.ravel().astype(bool)
    th, tw = template.shape[:2]
    foreground = structure_mask(template)
    _, _, fw, fh = cv2.boundingRect(foreground)
    spread = np.ptp(src[keep], axis=0) / np.maximum([fw, fh], 1)
    hull_area = cv2.contourArea(cv2.convexHull(src[keep])) / max(fw*fh, 1)
    singular = np.linalg.svd(matrix[:, :2], compute_uv=False)
    error = np.linalg.norm(src @ matrix[:, :2].T + matrix[:, 2] - dst, axis=1)
    det = np.linalg.det(matrix[:, :2])
    metrics = dict(method='manual_points' if manual else 'sift_affine_ransac',
        matches=len(src), inliers=int(keep.sum()), span_xy=spread.tolist(),
        hull_fraction=float(hull_area), median_error_px=float(np.median(error[keep])),
        p95_error_px=float(np.percentile(error[keep], 95)),
        scale_xy=singular.tolist(), mirrored=bool(det <= 0))
    if (keep.sum() < minimum or (manual and not keep.all()) or det <= 0 or
            singular.min() < .08 or singular.max() > 12 or singular.max()/singular.min() > 1.3 or
            spread.min() < .30 or hull_area < .06 or metrics['p95_error_px'] > 3.):
        raise RegistrationError('配准质量不足或结构变形过大；请核对编号/楼层，或使用分散对应点。' + str(metrics))
    return matrix, metrics


@dataclass
class Reconstruction:
    rebuilt: np.ndarray
    layer: np.ndarray
    aligned: np.ndarray
    mask: np.ndarray
    residual: np.ndarray
    matrix: np.ndarray
    metrics: dict


def reconstruct(template, route, *, point_pairs=None, threshold=22., margin=90,
                include_mask=None, exclude_mask=None) -> Reconstruction:
    """Learn base palette and transfer residual annotations in template pixels.

    Optional masks are in TEMPLATE coordinates: include forces pixels to be
    copied from aligned source; exclude removes pixels (takes precedence).
    """
    if not 6 <= threshold <= 80 or not 0 <= margin <= 300:
        raise ValueError('色差阈值须在 6–80，结构外保留距离须在 0–300 像素。')
    matrix, metrics = register(template, route, point_pairs)
    h, w = template.shape[:2]
    inverse = cv2.invertAffineTransform(matrix)
    aligned = cv2.warpAffine(route, inverse, (w, h), flags=cv2.INTER_LINEAR)
    valid = cv2.warpAffine(np.full(route.shape[:2], 255, np.uint8), inverse, (w, h),
                          flags=cv2.INTER_NEAREST) > 0
    support = cv2.dilate(structure_mask(template),
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin*2+1, margin*2+1))) > 0
    area = support & valid
    coverage = float(np.count_nonzero(area) / max(np.count_nonzero(support), 1))
    if coverage < .85:
        raise RegistrationError(f'路线图只覆盖模板区域的 {coverage:.1%}，请使用完整楼层图。')
    lab = cv2.cvtColor(template, cv2.COLOR_BGR2LAB).astype(np.float32)
    source_lab = cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Deterministic palette fit. Median per base cluster tolerates annotations
    # provided they occupy less than half that material's training samples.
    rng = np.random.default_rng(714)
    flat = lab.reshape(-1, 3)
    sample = flat[rng.choice(len(flat), min(40000, len(flat)), replace=False)]
    cv2.setRNGSeed(714)
    _, _, centers = cv2.kmeans(sample, 12, None,
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, .1), 1, cv2.KMEANS_PP_CENTERS)
    distance = np.full((h, w), np.inf, np.float32)
    labels = np.zeros((h, w), np.uint8)
    for index, center in enumerate(centers):
        d = np.sum((lab-center)**2, axis=2)
        take = d < distance
        labels[take] = index
        distance[take] = d[take]
    palette = []
    noise = np.full(12, threshold, np.float32)
    for index, center in enumerate(centers):
        mask = ((labels == index) & valid).astype(np.uint8)
        interior = cv2.erode(mask, np.ones((3, 3), np.uint8)).astype(bool)
        pixels = source_lab[interior if interior.sum() >= 40 else mask.astype(bool)]
        color = np.median(pixels, axis=0) if len(pixels) else center
        palette.append(color)
        if len(pixels) >= 40:
            residual = np.linalg.norm(pixels-color, axis=1)
            med = np.median(residual)
            noise[index] = max(threshold, min(45., med + 5*np.median(np.abs(residual-med))))
    # Tolerate wall-edge registration/interpolation error. A pixel
    # explained by any neighbouring expected base colour is not route ink.
    radius = max(2, min(10, int(np.ceil(metrics['p95_error_px']/min(metrics['scale_xy']))) + 1))
    residual = np.full((h, w), np.inf, np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius*2+1, radius*2+1))
    for index, color in enumerate(palette):
        nearby = cv2.dilate((labels == index).astype(np.uint8), kernel).astype(bool)
        delta = np.linalg.norm(source_lab-color, axis=2)
        residual[nearby] = np.minimum(residual[nearby], delta[nearby])
    threshold_map = noise[labels]
    seeds = (residual > threshold_map) & area
    fringe = ((residual > threshold_map*.55) & area).astype(np.uint8)
    count, components, stats, _ = cv2.connectedComponentsWithStats(fringe, 8)
    strong = np.bincount(components[seeds], minlength=count)
    keep = (strong >= 3) & (stats[:, cv2.CC_STAT_AREA] >= 4)
    keep[0] = False
    mask = keep[components] & area
    # Do not automatically erase long strokes: white/black route lines may sit
    # on walls. Remaining base-edge contamination is surfaced in the preview.
    alpha = np.clip((residual-threshold_map*.4)/(threshold_map*.6), 0, 1)
    alpha[~mask] = 0
    for supplied in (include_mask, exclude_mask):
        if supplied is not None and supplied.shape != (h, w):
            raise ValueError('修正掩膜尺寸必须与所选干净模板相同。')
    if include_mask is not None:
        alpha[(include_mask > 0) & valid] = 1
    if exclude_mask is not None:
        alpha[exclude_mask > 0] = 0
    alpha = np.rint(alpha*255).astype(np.uint8)
    weight = alpha.astype(np.float32)[..., None]/255
    rebuilt = np.rint(template*(1-weight) + aligned*weight).astype(np.uint8)
    layer = np.dstack((aligned.copy(), alpha))
    layer[alpha == 0, :3] = 0
    fraction = float(np.count_nonzero(alpha) / max(np.count_nonzero(area), 1))
    warnings = ['请核对路线连续性、文字、墙边残留和跨楼层连线；自动分离不能证明语义完整。']
    if fraction < .0005:
        warnings.append('几乎没有提取到标注，可能无路线、颜色过于接近底图或阈值过高。')
    if fraction > .25:
        warnings.append('差异区域较大，可能存在底图纹理、配色或配准问题，请勿直接使用。')
    metrics.update(coverage=coverage, edge_tolerance_px=radius, annotation_fraction=fraction,
                   annotation_pixels=int(np.count_nonzero(alpha)), threshold=threshold,
                   margin=margin, warnings=warnings, status='needs_visual_review')
    return Reconstruction(rebuilt, layer, aligned, alpha,
        np.clip(residual*3, 0, 255).astype(np.uint8), matrix, metrics)


def export_result(result, template, template_path: Path, route_path: Path, output: Path, identity: dict):
    """New output directory only. Inputs and application resources stay read-only."""
    output.mkdir(parents=True, exist_ok=False)
    for name, pixels in (('clean.png', template), ('rebuilt.png', result.rebuilt),
                         ('route_layer.png', result.layer), ('aligned_source.png', result.aligned),
                         ('annotation_mask.png', result.mask), ('residual.png', result.residual)):
        write_image(output/name, pixels)
    manifest = dict(schema_version=1, **identity, **result.metrics,
        template_file=str(template_path.resolve()), source_file=str(route_path.resolve()),
        template_sha256=hashlib.sha256(template_path.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(route_path.read_bytes()).hexdigest(),
        template_size=[template.shape[1], template.shape[0]],
        source_to_template=cv2.invertAffineTransform(result.matrix).tolist(),
        template_to_source=result.matrix.tolist(),
        template_to_rebuilt=[[1, 0, 0], [0, 1, 0]], rebuilt_to_template=[[1, 0, 0], [0, 1, 0]],
        geometry_note='重建图与干净模板逐像素同坐标。玩家色标无需额外偏移。')
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    warning = '<br>'.join(html.escape(s) for s in result.metrics['warnings'])
    cards = ''.join(f'<figure><figcaption>{label}</figcaption><img src="{name}.png"></figure>' for name,label in
        [('clean','干净底图'),('rebuilt','重建结果'),('aligned_source','配准后的原路线'),
         ('route_layer','透明标注层'),('annotation_mask','提取范围'),('residual','配色校正后的差异')])
    page = f'''<!doctype html><meta charset="utf-8"><title>自定义路线重建预览</title>
<style>body{{background:#101820;color:#e5eaf0;font:16px sans-serif;margin:24px}}main{{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}}figure{{margin:0;background:#202a35;padding:12px}}img{{width:100%;object-fit:contain}}figcaption{{margin-bottom:10px}}p{{line-height:1.8}}</style>
<h1>自定义路线重建 · 待视觉核对</h1><p>{html.escape(str(identity))}<br>{warning}</p>
<p>仅生成独立成果，未安装到游戏工具。对照原图核查后再使用。点击图像可查看原尺寸。</p><main>{cards}</main>
<script>document.querySelectorAll('img').forEach(i=>i.onclick=()=>window.open(i.src));</script>'''
    (output/'preview.html').write_text(page, encoding='utf-8')
    return manifest
