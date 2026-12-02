"""Headless, non-destructive editing in clean-template pixels.

Existing raster ink is erasable; newly drawn paths retain editable control points.
No Qt binding or automatic application to the route library is performed here.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import os
import shutil
import uuid

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .route_reconstruction import MODES, template_catalog, read_image, write_image
from .custom_routes import IDENTITY, asset, directory, fingerprint, library, _revision

HISTORY_LIMIT = 80
MAX_OPERATIONS = 2000
MAX_POINTS = 20000
EDITOR_FILES = ('editor_document.json', 'editor_base_layer.png')


@lru_cache(maxsize=48)
def _text_font(size):
    # Use the same Windows Chinese font as the application. Do not silently
    # fall back to OpenCV Hershey or a Latin-only font that loses Chinese text.
    path = Path(os.environ.get('SystemRoot', 'C:/Windows'))/'Fonts/msyh.ttc'
    try:return ImageFont.truetype(str(path), size)
    except OSError as exc:raise ValueError('缺少微软雅黑字体，无法绘制中文文本') from exc


@lru_cache(maxsize=256)
def _text_metrics(text, size):
    draw = ImageDraw.Draw(Image.new('L', (1, 1)))
    return draw.multiline_textbbox((0, 0), text, font=_text_font(size), spacing=round(size*.25))


def _rgba(path):
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 4:
        raise ValueError('路线图层必须是带透明通道的 PNG')
    return image


def _finite(value, low, high, label):
    number = float(value)
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(label+'超出范围')
    return number


def screen_to_template(point, *, zoom, pan=(0., 0.), origin=(0., 0.)):
    """All arguments use the same UI logical-pixel coordinate system."""
    zoom = _finite(zoom, .001, 1000, '缩放')
    values = np.asarray([point, pan, origin], float)
    if values.shape != (3, 2) or not np.isfinite(values).all():
        raise ValueError('视图坐标无效')
    return tuple((values[0]-values[1]-values[2])/zoom)


def _over(bottom, top):
    """Straight-alpha BGRA composition; never modifies inputs."""
    a = top[..., 3:4].astype(np.float32)/255
    b = bottom[..., 3:4].astype(np.float32)/255
    alpha = a+b*(1-a)
    rgb = (top[..., :3]*a+bottom[..., :3]*b*(1-a))/np.maximum(alpha, 1e-8)
    return np.concatenate((np.rint(rgb), np.rint(alpha*255)), axis=2).clip(0, 255).astype(np.uint8)


class RouteEditor:
    def __init__(self, root, mode, number, floor, *, base_layer=None, origin=None):
        if mode not in MODES:
            raise ValueError('不支持此模式编辑')
        self.root = Path(root); self.mode = mode
        self.number = str(int(number)).zfill(2); self.floor = str(floor)
        try:self.template_path = template_catalog(self.root, mode)[(self.number, self.floor)]
        except KeyError as exc:raise ValueError('当前地图楼层尚无干净模板，无法编辑') from exc
        self._template = read_image(self.template_path)
        self.template_sha256 = fingerprint(self.template_path)
        h, w = self._template.shape[:2]; self.size = (w, h)
        if base_layer is None:base_layer = np.zeros((h, w, 4), np.uint8)
        if base_layer.shape != (h, w, 4) or base_layer.dtype != np.uint8:
            raise ValueError('路线图层尺寸必须与干净模板一致')
        self._base = base_layer.copy()
        self._template.flags.writeable = False; self._base.flags.writeable = False
        self.origin = deepcopy(origin or {'kind': 'clean_template'})
        self._operations = []; self._undo = []; self._redo = []

    @property
    def operations(self):return deepcopy(self._operations)

    @property
    def can_undo(self):return bool(self._undo)

    @property
    def can_redo(self):return bool(self._redo)

    def _validate(self, op):
        op = deepcopy(op); kind = op.get('kind')
        if kind not in ('path', 'arrow', 'marker', 'erase', 'text'):
            raise ValueError('未知绘图工具')
        points = np.asarray(op.get('points'), float)
        if (points.ndim != 2 or points.shape[1] != 2 or not 1 <= len(points) <= MAX_POINTS
                or not np.isfinite(points).all()):raise ValueError('路线节点无效')
        if kind == 'arrow' and len(points) < 2:raise ValueError('箭头至少需要两个节点')
        if kind == 'marker' and len(points) != 1:raise ValueError('序号标记只需一个位置')
        if kind == 'text' and len(points) != 1:raise ValueError('文本只需一个左上角位置')
        if ((points < 0).any() or (points[:, 0] > self.size[0]-1).any()
                or (points[:, 1] > self.size[1]-1).any()):raise ValueError('路线节点超出底图范围')
        op['points'] = points.tolist(); op['width'] = _finite(op.get('width', 4), 1, 80, '线宽')
        op['opacity'] = _finite(op.get('opacity', 1), 0, 1, '不透明度')
        op['id'] = str(op.get('id') or uuid.uuid4().hex)
        if kind == 'erase':
            if op.get('target', 'all') not in ('base', 'drawn', 'all'):raise ValueError('擦除范围无效')
            op['target'] = op.get('target', 'all')
        else:
            color = op.get('color', '#F3D779')
            if not isinstance(color, str) or len(color) != 7 or color[0] != '#':raise ValueError('颜色须为 #RRGGBB')
            try:int(color[1:], 16)
            except ValueError as exc:raise ValueError('颜色须为 #RRGGBB') from exc
            op['color'] = color.upper()
        if kind == 'marker':
            value = op.get('label', 1)
            if isinstance(value, bool) or int(value) != float(value) or not 1 <= int(value) <= 99:
                raise ValueError('标记序号须为 1 至 99')
            op['label'] = int(value)
        if kind == 'text':
            text = op.get('text')
            if not isinstance(text, str):raise ValueError('请输入文本内容')
            text = text.replace('\r\n', '\n').replace('\r', '\n')
            if (not text.strip() or len(text) > 200 or len(text.split('\n')) > 8
                    or any(ord(c) < 32 and c != '\n' for c in text)):
                raise ValueError('文本须为 1 至 200 个字符，最多 8 行，不支持控制字符')
            size = round(_finite(op.get('font_size', 32), 8, 144, '字号'))
            left, top, right, bottom = _text_metrics(text, size)
            x, y = points[0]
            if x+right-left > self.size[0] or y+bottom-top > self.size[1]:
                raise ValueError('文本超出底图范围，请移动位置或减小字号')
            op.update(text=text, font_size=size)
        return op

    def _commit(self, operations):
        if len(operations) > MAX_OPERATIONS:raise ValueError('本层笔画过多，请拆分路线版本')
        self._undo.append(deepcopy(self._operations)); self._undo = self._undo[-HISTORY_LIMIT:]
        self._operations = operations; self._redo.clear()

    def add(self, kind, points, **style):
        op = self._validate(dict(style, kind=kind, points=points, id=uuid.uuid4().hex))
        self._commit(self._operations+[op]); return op['id']

    def update(self, object_id, **changes):
        if set(changes)-{'points', 'color', 'width', 'opacity', 'label', 'target', 'text', 'font_size'}:
            raise ValueError('只可修改节点、颜色、线宽、标记或文本属性')
        updated = deepcopy(self._operations)
        for index, op in enumerate(updated):
            if op['id'] == object_id:
                updated[index] = self._validate(dict(op, **changes)); self._commit(updated); return
        raise ValueError('笔画已不存在')

    def move(self, object_id, dx, dy):
        op = next((o for o in self._operations if o['id'] == object_id), None)
        if op is None:raise ValueError('笔画已不存在')
        self.update(object_id, points=(np.asarray(op['points'])+np.array([dx, dy])).tolist())

    def delete(self, object_id):
        updated = [o for o in self._operations if o['id'] != object_id]
        if len(updated) == len(self._operations):raise ValueError('笔画已不存在')
        self._commit(deepcopy(updated))

    def undo(self):
        if not self._undo:return False
        self._redo.append(self._operations); self._operations = self._undo.pop(); return True

    def redo(self):
        if not self._redo:return False
        self._undo.append(self._operations); self._operations = self._redo.pop(); return True

    def _mask(self, op, extra=0):
        w, h = self.size; mask = np.zeros((h, w), np.uint8)
        if op['kind'] == 'text':
            x, y = op['points'][0]
            left, top, right, bottom = _text_metrics(op['text'], op['font_size'])
            image = Image.fromarray(mask); draw = ImageDraw.Draw(image)
            draw.multiline_text((x-left, y-top), op['text'], font=_text_font(op['font_size']),
                                fill=255, spacing=round(op['font_size']*.25))
            return np.asarray(image).copy()
        pts = np.rint(op['points']).astype(np.int32)
        width = max(1, round(op['width']+2*extra))
        if op['kind'] == 'marker':
            cv2.circle(mask, tuple(pts[0]), max(8, width), 255, -1, cv2.LINE_AA)
        elif len(pts) == 1:
            cv2.circle(mask, tuple(pts[0]), max(1, width//2), 255, -1, cv2.LINE_AA)
        else:
            cv2.polylines(mask, [pts], False, 255, width, cv2.LINE_AA)
            if op['kind'] == 'arrow':
                # Pick the last distinct segment so a duplicate final point is harmless.
                end = pts[-1]; starts = [p for p in pts[:-1] if np.any(p != end)]
                if starts:
                    start = starts[-1]; length = float(np.linalg.norm(end-start))
                    cv2.arrowedLine(mask, tuple(start), tuple(end), 255, width, cv2.LINE_AA,
                                    tipLength=min(.8, max(10., width*3)/length))
        return mask

    def hit_test(self, point, *, tolerance=6):
        tolerance = _finite(tolerance, 0, 80, '选择容差')
        x, y = map(float, point)
        if not math.isfinite(x+y) or not (0 <= x < self.size[0] and 0 <= y < self.size[1]):return None
        for op in reversed(self._operations):
            if op['kind'] == 'text':
                px, py = op['points'][0]
                l, t, r, b = _text_metrics(op['text'], op['font_size'])
                if px-tolerance <= x <= px+r-l+tolerance and py-tolerance <= y <= py+b-t+tolerance:
                    return op['id']
                continue
            if op['kind'] != 'erase' and self._mask(op, tolerance)[int(y), int(x)]:return op['id']
        return None

    def render_layer(self, *, show_base=True, show_drawn=True):
        base = self._base.copy(); drawn = np.zeros_like(base)
        for op in self._operations:
            mask = self._mask(op)
            alpha = np.rint(mask.astype(float)*op['opacity']).astype(np.uint8)
            if op['kind'] == 'erase':
                for name, pixels in (('base', base), ('drawn', drawn)):
                    if op['target'] in (name, 'all'):
                        pixels[..., 3] = np.rint(pixels[..., 3]*(1-alpha.astype(float)/255)).astype(np.uint8)
                        pixels[pixels[..., 3] == 0, :3] = 0
                continue
            color = tuple(int(op['color'][i:i+2], 16) for i in (5, 3, 1))
            layer = np.zeros_like(base); layer[..., :3] = color; layer[..., 3] = alpha
            if op['kind'] == 'marker':
                center = np.rint(op['points'][0]).astype(int); label = str(op['label'])
                radius = max(8, round(op['width'])); scale = radius/19
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
                cv2.putText(layer, label, (int(center[0]-tw/2), int(center[1]+th/2)),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 25, 22, round(255*op['opacity'])), 1, cv2.LINE_AA)
            drawn = _over(drawn, layer)
        if not show_base:base.fill(0)
        if not show_drawn:drawn.fill(0)
        result = _over(base, drawn); result[result[..., 3] == 0, :3] = 0
        return result

    def render(self, **visibility):
        layer = self.render_layer(**visibility); weight = layer[..., 3:4].astype(float)/255
        return np.rint(self._template*(1-weight)+layer[..., :3]*weight).astype(np.uint8)

    def _payload(self, base_sha256):
        return dict(schema_version=1, mode=self.mode, map_id=self.number, floor=self.floor,
            template_sha256=self.template_sha256, template_size=list(self.size),
            template_to_image=IDENTITY, base_sha256=base_sha256, origin=self.origin,
            operations=self._operations, undo=self._undo, redo=self._redo)

    def _check_template(self):
        current = template_catalog(self.root, self.mode).get((self.number, self.floor))
        if current is None or fingerprint(current) != self.template_sha256:
            raise ValueError('底图已变化，请重新创建编辑副本')

    def export(self, output):
        """Write a new immutable review bundle, compatible with custom_routes APIs."""
        self._check_template(); output = Path(output).resolve()
        if output.exists():raise ValueError('导出目录已存在，请选择新目录')
        output.parent.mkdir(parents=True, exist_ok=True)
        staging = output.parent/('.editor_'+uuid.uuid4().hex); staging.mkdir()
        try:
            write_image(staging/'editor_base_layer.png', self._base)
            payload = self._payload(fingerprint(staging/'editor_base_layer.png'))
            (staging/'editor_document.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
            write_image(staging/'rebuilt.png', self.render())
            write_image(staging/'route_layer.png', self.render_layer())
            # Initial composition is preserved as provenance, separately from edits.
            a = self._base[..., 3:4].astype(float)/255
            write_image(staging/'source.png', np.rint(self._template*(1-a)+self._base[..., :3]*a).astype(np.uint8))
            manifest = dict(schema_version=1, mode=self.mode, map_id=self.number, floor=self.floor,
                status='needs_visual_review', template_sha256=self.template_sha256,
                source_sha256=fingerprint(staging/'source.png'), template_size=list(self.size),
                template_to_rebuilt=IDENTITY, source_to_template=IDENTITY,
                template_to_source=IDENTITY, rebuilt_to_template=IDENTITY,
                editor_files={name:fingerprint(staging/name) for name in EDITOR_FILES},
                geometry_note='手绘图层与干净模板同坐标，底图锁定。')
            (staging/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
            staging.rename(output)
        except Exception:
            # Only this fresh sibling staging directory is removed.
            if staging.exists() and staging.parent == output.parent:shutil.rmtree(staging)
            raise
        return dict(source=output/'source.png', job=dict(floor=self.floor,
            status='needs_visual_review', output=str(output)))

    def save_draft(self, folder):
        """Immutable snapshots plus an atomic pointer: no half-written draft."""
        folder = Path(folder).resolve(); folder.mkdir(parents=True, exist_ok=True)
        snapshot = folder/('snapshot_'+uuid.uuid4().hex)
        self.export(snapshot)
        temp = folder/('.current_'+uuid.uuid4().hex+'.tmp')
        try:
            temp.write_text(json.dumps({'snapshot':snapshot.name}), encoding='utf-8')
            os.replace(temp, folder/'current.json')
        except Exception:
            temp.unlink(missing_ok=True)
            if snapshot.parent == folder:shutil.rmtree(snapshot)
            raise
        return folder/'current.json'


def load_document(root, path):
    path = Path(path); data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema_version') != 1:raise ValueError('编辑草稿版本不兼容')
    base_path = path.parent/'editor_base_layer.png'
    if fingerprint(base_path) != data['base_sha256']:raise ValueError('编辑草稿图层已变化')
    editor = RouteEditor(root, data['mode'], data['map_id'], data['floor'],
                         base_layer=_rgba(base_path), origin=data.get('origin'))
    matrix = np.asarray(data.get('template_to_image'), float)
    if (editor.template_sha256 != data['template_sha256'] or list(editor.size) != data['template_size']
            or matrix.shape != (2, 3) or not np.array_equal(matrix, IDENTITY)):
        raise ValueError('草稿底图或坐标不一致，无法继续编辑')
    def validate_state(state):
        if not isinstance(state, list) or len(state) > MAX_OPERATIONS:raise ValueError('草稿笔画数据无效')
        result = [editor._validate(op) for op in state]
        if len({o['id'] for o in result}) != len(result):raise ValueError('草稿笔画编号重复')
        return result
    editor._operations = validate_state(data['operations'])
    for key in ('undo', 'redo'):
        states = data.get(key, [])
        if not isinstance(states, list) or len(states) > HISTORY_LIMIT:raise ValueError('草稿历史记录无效')
        setattr(editor, '_'+key, [validate_state(s) for s in states])
    return editor


def load_draft(root, folder):
    folder = Path(folder).resolve(); data = json.loads((folder/'current.json').read_text(encoding='utf-8'))
    snapshot = (folder/data['snapshot']).resolve()
    if snapshot.parent != folder or not snapshot.name.startswith('snapshot_'):
        raise ValueError('草稿路径无效')
    return load_document(root, snapshot/'editor_document.json')


def from_registered_image(root, mode, number, floor, image_path, template_to_image, *, origin=None):
    """Use a reviewed registration, never guess alignment from image dimensions.

    Registered rebuilt images share the template's palette. Their residual ink
    is retained as an erasable raster layer, including white/black strokes.
    Raw unregistered uploads must first go through route_reconstruction.
    """
    editor = RouteEditor(root, mode, number, floor, origin=origin or {'kind':'registered_route', 'file':str(image_path)})
    matrix = np.asarray(template_to_image, float)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:, :2])) < 1e-8:
        raise ValueError('路线图缺少有效的仿射关系')
    image = read_image(Path(image_path)); inverse = cv2.invertAffineTransform(matrix)
    native = cv2.warpAffine(image, inverse, editor.size, flags=cv2.INTER_LINEAR)
    coverage = cv2.warpAffine(np.full(image.shape[:2], 255, np.uint8), inverse, editor.size, flags=cv2.INTER_NEAREST)
    if np.any(coverage != 255):raise ValueError('现有路线图未覆盖当前完整底图')
    alpha = np.any(native != editor._template, axis=2).astype(np.uint8)*255
    editor._base = np.dstack((native, alpha)); editor._base.flags.writeable = False
    editor.origin.update(source_sha256=fingerprint(image_path), template_to_source=matrix.tolist())
    return editor


def from_custom_route(root, route_id, floor):
    data = library(root); record = next((r for r in data['routes'] if r['id'] == route_id), None)
    floor = str(floor)
    if not record or floor not in record['floors']:raise ValueError('该路线尚未保存此楼层')
    entry = record['floors'][floor]; image_path = asset(root, entry['image'])
    if fingerprint(image_path) != entry['image_sha256']:raise ValueError('已保存路线图已变化')
    if entry.get('editor_document'):
        path = asset(root, entry['editor_document'])
        if fingerprint(path) != entry['editor_document_sha256']:raise ValueError('编辑文档已变化')
        editor = load_document(root, path)
        if (editor.mode, editor.number, editor.floor) != (record['mode'], record['map_id'], floor):
            raise ValueError('编辑文档楼层与路线不一致')
    else:
        editor = from_registered_image(root, record['mode'], record['map_id'], floor,
                                       image_path, entry['template_to_image'])
    if editor.template_sha256 != entry['template_sha256']:raise ValueError('底图已变化，请重新重建路线')
    editor.origin.update(kind='custom_route', route_id=route_id, route_revision=_revision(record), name=record['name'])
    return editor


def from_builtin(root, mode, number, floor, source='clean_template'):
    """Resolve exact existing sheet affines for all currently supported modes."""
    editor = RouteEditor(root, mode, number, floor)
    if source == 'clean_template':return editor
    root = Path(root)
    if mode.startswith('phosphorosis-'):
        from .phosphorosis_templates import catalog_directory
        folder = catalog_directory(root, mode.split('-')[1])
        records = json.loads((folder/'routes.json').read_text(encoding='utf-8-sig'))
        try:entry = records[source][editor.number][editor.floor]
        except KeyError as exc:raise ValueError('本层尚无该作者路线，请选择干净底图') from exc
        image_path = (folder/entry['sheet']).resolve()
        if not image_path.is_relative_to(folder.resolve()):raise ValueError('路线文件路径无效')
        matrix = entry['template_to_sheet']; expected = entry.get('sheet_sha256')
    else:
        keys = {'lianghapi':('nightmare_lianghapi_route_affine_path','nightmare_lianghapi_route_map_affines.json'),
                'zhanshi_fast':('nightmare_zhanshi_fast_route_affine_path','nightmare_zhanshi_route_map_affines.json'),
                'zhanshi_full_coffin':('nightmare_zhanshi_full_coffin_route_affine_path','nightmare_zhanshi_full_coffin_route_map_affines.json')}
        if source not in keys:raise ValueError('未知作者路线版本')
        key, filename = keys[source]; config_path = root/'config/config.json'
        config = json.loads(config_path.read_text(encoding='utf-8-sig')) if config_path.exists() else {}
        registry = Path(config.get(key, 'config/'+filename)); registry = registry if registry.is_absolute() else root/registry
        records = json.loads(registry.read_text(encoding='utf-8-sig'))
        try:entry = records['maps'][f'nightmare_{editor.number}_{editor.floor}']
        except KeyError as exc:raise ValueError('本层尚无该作者路线，请选择干净底图') from exc
        image_path = Path(entry['route_image']); image_path = image_path if image_path.is_absolute() else root/image_path
        matrix = entry['matrix']; expected = entry.get('route_sha256')
    if entry.get('template_sha256') != editor.template_sha256:raise ValueError('作者路线与当前底图不一致')
    if expected and fingerprint(image_path) != expected:raise ValueError('作者路线文件已变化')
    return from_registered_image(root, mode, number, floor, image_path, matrix,
                                  origin={'kind':'builtin_route', 'source':source})
