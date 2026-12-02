"""User-owned route library. Native template geometry, independent display channels."""
from pathlib import Path
from functools import lru_cache
from functools import wraps
from copy import deepcopy
import threading
import hashlib
import json
import re
import shutil
import uuid

import cv2
import numpy as np

from .distribution import atomic_json
from .route_reconstruction import MODES, template_catalog, read_image

IDENTITY = [[1., 0., 0.], [0., 1., 0.]]
_library_lock = threading.RLock()


def _serialized(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with _library_lock:
            return function(*args, **kwargs)
    return wrapped


def _floor_order(mode):
    return ('2nd', '1st', 'b1') if mode == 'misfortune-nightmare' else ('-1', '-2', '-3', '-4')


def _ready_jobs(mode, jobs, reviewed):
    ready = [job for job in jobs if job.get('status') != 'failed']
    if not ready or any(str(j['floor']) not in reviewed for j in ready):
        raise ValueError('请先核对每个成功楼层')
    if any(j.get('status') == 'failed' and not j.get('skipped') for j in jobs):
        raise ValueError('请重试或明确跳过失败楼层')
    floors = [str(j['floor']) for j in ready]
    if len(set(floors)) != len(floors):
        raise ValueError('同一次导入不能重复提交同一楼层')
    if any(f not in _floor_order(mode) for f in floors):
        raise ValueError('楼层与当前模式不符')
    return ready


def _copy_floor(catalog, mode, number, source, job, dest, relative, original, *, root):
    """Validate and copy a result; every floor retains its own source provenance."""
    f = str(job['floor']); folder = Path(job['output'])
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    template = catalog[(number, f)]
    if manifest['template_sha256'] != fingerprint(template):
        raise ValueError('底图已变化，请重新重建')
    if manifest['source_sha256'] != fingerprint(source):
        raise ValueError('原图已变化，请重新导入')
    if manifest['mode'] != mode or manifest['map_id'] != number or str(manifest['floor']) != f:
        raise ValueError('楼层成果与当前选择不符')
    matrix = np.asarray(manifest['template_to_rebuilt'], float)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all() or not np.allclose(matrix, IDENTITY):
        raise ValueError('重建图不是模板原生坐标')
    image = read_image(folder/'rebuilt.png')
    size = list(image.shape[1::-1])
    if size != manifest['template_size'] or size != list(read_image(template).shape[1::-1]):
        raise ValueError('重建图尺寸有误')
    dest.mkdir()
    for filename in ('rebuilt.png', 'route_layer.png', 'manifest.json'):
        shutil.copy2(folder/filename, dest/filename)
    entry = dict(image=relative+'/rebuilt.png', template_sha256=manifest['template_sha256'],
                template_to_image=deepcopy(IDENTITY), image_size=size,
                image_sha256=fingerprint(dest/'rebuilt.png'), original=original,
                source_sha256=manifest['source_sha256'])
    if 'editor_files' in manifest:
        from .route_editor import EDITOR_FILES, load_document
        files = manifest['editor_files']
        if not isinstance(files, dict) or set(files) != set(EDITOR_FILES):
            raise ValueError('路线编辑文档清单无效')
        for filename in EDITOR_FILES:
            if fingerprint(folder/filename) != files[filename]:raise ValueError('路线编辑文档已变化')
        editor = load_document(root, folder/'editor_document.json')
        if (editor.mode, editor.number, editor.floor) != (mode, number, f) or not np.array_equal(editor.render(), image):
            raise ValueError('编辑文档与当前楼层预览不一致')
        for filename in EDITOR_FILES:shutil.copy2(folder/filename, dest/filename)
        entry.update(editor_document=relative+'/editor_document.json',
                     editor_document_sha256=files['editor_document.json'])
    return entry


def _revision(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _merge_plan(data, route_id, mode, number, floors):
    record = next((r for r in data['routes'] if r['id'] == route_id), None)
    if record is None:
        raise ValueError('路线已不存在，请刷新')
    if record['mode'] != mode or record['map_id'] != number:
        raise ValueError('只能补充到相同模式、难度和地图编号的路线')
    order = _floor_order(mode); incoming = [str(f) for f in floors]
    if not incoming or len(set(incoming)) != len(incoming) or any(f not in order for f in incoming):
        raise ValueError('导入楼层为空、重复或与当前模式不符')
    existing = set(record['floors']); incoming = set(incoming)
    return dict(route_id=route_id, name=record['name'], mode=mode, map_id=number,
                revision=_revision(record), existing=[f for f in order if f in existing],
                added=[f for f in order if f in incoming-existing],
                conflicts=[f for f in order if f in incoming & existing],
                preserved=[f for f in order if f in existing-incoming],
                missing=[f for f in order if f not in existing | incoming])


@_serialized
def plan_route_merge(root, route_id, mode, number, floors):
    """Read-only preview for the future add-floors UI; does not alter selections."""
    if mode not in MODES:
        raise ValueError('不支持此模式导入')
    return _merge_plan(library(root), route_id, mode, str(int(number)).zfill(2), floors)


@_serialized
def merge_route_floors(root, route_id, mode, number, source, jobs, reviewed, *,
                       expected_revision, decisions=None):
    """Append reviewed floors to one route. Conflicts require explicit keep/replace.

    Assets are immutable revisions under the same route ID, so old exports and
    in-flight readers stay valid. The atomic library write publishes all changes.
    Existing sheet/overlay selections are preserved, including inactive routes.
    """
    if mode not in MODES:
        raise ValueError('不支持此模式导入')
    number = str(int(number)).zfill(2)
    ready = _ready_jobs(mode, jobs, reviewed)
    data = library(root)
    plan = _merge_plan(data, route_id, mode, number, [j['floor'] for j in ready])
    if expected_revision != plan['revision']:
        raise ValueError('路线已发生变化，请刷新补充预览后重试')
    decisions = dict(decisions or {})
    if set(decisions) != set(plan['conflicts']) or any(v not in ('keep', 'replace') for v in decisions.values()):
        raise ValueError('请逐层选择保留已有路线或替换本层')
    record = next(r for r in data['routes'] if r['id'] == route_id)
    selected = [j for j in ready if decisions.get(str(j['floor'])) != 'keep']
    if not selected:
        return deepcopy(record)
    base = directory(root).resolve()
    route_dir = (base/route_id).resolve()
    if not route_dir.is_relative_to(base) or route_dir == base or not route_dir.is_dir():
        raise ValueError('路线目录缺失或路径无效')
    revision_id = uuid.uuid4().hex
    staging = base/('.staging_'+revision_id)
    destination = route_dir/('revision_'+revision_id)
    relative = destination.relative_to(base).as_posix()
    staging.mkdir(parents=True)
    published = False
    try:
        original = 'original'+Path(source).suffix
        shutil.copy2(source, staging/original)
        catalog = template_catalog(Path(root), mode)
        # Backfill source links for schema-1 routes without modifying old assets.
        for item in record['floors'].values():
            item.setdefault('original', record['original'])
        for job in selected:
            f = str(job['floor'])
            record['floors'][f] = _copy_floor(catalog, mode, number, source, job,
                staging/f, relative+'/'+f, relative+'/'+original, root=root)
        record['floors'] = {f: record['floors'][f] for f in _floor_order(mode) if f in record['floors']}
        staging.rename(destination)
        published = True
        atomic_json(base/'library.json', data)
    except Exception:
        # Both paths were created by this operation, beneath the verified library.
        if staging.exists():shutil.rmtree(staging)
        if published and destination.exists():shutil.rmtree(destination)
        raise
    return deepcopy(record)


def directory(root):
    return Path(root)/'user_routes'


def library(root):
    path=directory(root)/'library.json'
    if not path.exists():return dict(schema_version=1,routes=[],active={})
    return json.loads(path.read_text(encoding='utf-8'))


def asset(root, relative):
    base=directory(root).resolve();path=(base/relative).resolve()
    if not path.is_relative_to(base) or not path.is_file():raise ValueError('路线文件缺失或路径无效')
    return path


@lru_cache(maxsize=512)
def _hash(path, mtime, size):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(path):
    path=Path(path);stat=path.stat()
    return _hash(str(path.resolve()),stat.st_mtime_ns,stat.st_size)


@_serialized
def save_route(root, name, mode, number, source, jobs, reviewed, *, sheet=True, overlay=True):
    name=name.strip()
    if not name or len(name)>60:raise ValueError('路线名称须为1至60个字符')
    if mode not in MODES:raise ValueError('不支持此模式导入')
    number=str(int(number)).zfill(2)
    ready=_ready_jobs(mode,jobs,reviewed)
    data=library(root)
    if any(r['mode']==mode and r['map_id']==number and r['name']==name for r in data['routes']):
        raise ValueError('此地图已有同名路线，请换一个名称另存')
    catalog=template_catalog(Path(root),mode);route_id=uuid.uuid4().hex
    staging=directory(root)/('.staging_'+route_id);staging.mkdir(parents=True)
    record=dict(id=route_id,name=name,mode=mode,map_id=number,floors={})
    try:
        shutil.copy2(source,staging/('original'+Path(source).suffix))
        record['original']=route_id+'/original'+Path(source).suffix
        for j in ready:
            f=str(j['floor'])
            record['floors'][f]=_copy_floor(catalog,mode,number,source,j,staging/f,f'{route_id}/{f}',record['original'],root=root)
        staging.rename(directory(root)/route_id)
        data['routes'].append(record)
        selection=data['active'].setdefault(mode,{}).setdefault(number,{})
        for channel,on in [('sheet',sheet),('overlay',overlay)]:
            if on:selection[channel]=route_id
        atomic_json(directory(root)/'library.json',data)
    except Exception:
        # Only the newly-created private staging directory is eligible for cleanup.
        if staging.exists():shutil.rmtree(staging)
        raise
    return record


@_serialized
def manage(root, route_id, operation, **values):
    data=library(root);record=next((r for r in data['routes'] if r['id']==route_id),None)
    if record is None:raise ValueError('路线已不存在，请刷新')
    if operation=='rename':
        name=values['name'].strip()
        if not name or len(name)>60:raise ValueError('请输入1至60字符的名称')
        if any(r['id']!=route_id and r['mode']==record['mode'] and r['map_id']==record['map_id'] and r['name']==name for r in data['routes']):raise ValueError('已有同名路线')
        record['name']=name
    elif operation=='delete':
        data['routes'].remove(record)
        for mode in data['active'].values():
            for selection in mode.values():
                for key,value in list(selection.items()):
                    if value==route_id:del selection[key]
        # Retain assets in place for recovery; removed routes cannot be selected.
    elif operation=='apply':
        selected=data['active'].setdefault(record['mode'],{}).setdefault(record['map_id'],{})
        for channel in ('sheet','overlay'):
            if values.get(channel):selected[channel]=route_id
            elif selected.get(channel)==route_id:del selected[channel]
    else:raise ValueError('未知路线管理操作')
    atomic_json(directory(root)/'library.json',data)


@lru_cache(maxsize=8)
def _catalog(root,mode):return template_catalog(Path(root),mode)


def resolve(root, mode, number, floor, channel):
    """Return validated native image/identity; missing floors fall through to built-ins."""
    try:
        data=library(root);number=str(number).zfill(2);floor=str(floor)
        route_id=data['active'].get(mode,{}).get(number,{}).get(channel)
        if not route_id:return None
        record=next((r for r in data['routes'] if r['id']==route_id and r['mode']==mode and r['map_id']==number),None)
        item=record['floors'].get(floor) if record else None
        if not item:return None
        template=_catalog(str(Path(root).resolve()),mode)[(number,floor)]
        if fingerprint(template)!=item['template_sha256']:return None
        path=asset(root,item['image'])
        if item.get('image_sha256')!=fingerprint(path):return None
        if not np.allclose(item['template_to_image'],IDENTITY):return None
        return dict(path=path,matrix=IDENTITY,name=record['name'],size=item['image_size'])
    except (OSError,ValueError,KeyError,TypeError):return None


def legacy(root, map_id, channel):
    match=re.fullmatch(r'nightmare_(\d+)(?:_(b1|1st|2nd))?',map_id)
    return resolve(root,'misfortune-nightmare',match[1],match[2] or '1st',channel) if match else None


def apply_phosphorosis(root,catalog,candidate,sheet,overlay,paths=None):
    mode='phosphorosis-'+catalog.difficulty;number=candidate.template.map_id;current=candidate.template.game_floor
    custom_sheet=resolve(root,mode,number,current,'sheet');custom_overlay=resolve(root,mode,number,current,'overlay')
    if custom_sheet:sheet=read_image(custom_sheet['path'])
    if custom_overlay:
        image=read_image(custom_overlay['path'])
        deferred=getattr(overlay,'with_image',None)
        overlay=(deferred(image,candidate.matrix) if callable(deferred) else
                 cv2.warpAffine(image,candidate.matrix,(overlay.shape[1],overlay.shape[0])))
    if paths is not None:
        paths=dict(paths)
        for floor in paths:
            custom=resolve(root,mode,number,floor,'sheet')
            if custom:paths[floor]=custom['path']
    return sheet,overlay,paths,bool(custom_sheet)


def nightmare_sheet(gui,map_id,floor,current=None):
    """Keep native player coordinates and existing single/triple display policy."""
    from .gui import nightmare_three_cheatsheet_for_map,make_nightmare_three_floor_sheet
    if not map_id.startswith('nightmare_'):return None
    root=gui.project_config.root_dir;custom=legacy(root,map_id,'sheet')
    if not custom:return None
    current=read_image(custom['path']) if current is None else current
    if not nightmare_three_cheatsheet_for_map(gui.project_config.app,map_id):return current
    images=[]
    for suffix,label in [('b1','B1'),('1st','1F'),('2nd','2F')]:
        mid=re.sub(r'_(b1|1st|2nd)$','',map_id)+'_'+suffix
        if suffix==floor:image=current
        else:
            entry=legacy(root,mid,'sheet')
            if entry:image=read_image(entry['path'])
            else:
                record=gui._nightmare_route_affine_record(mid)
                image=None
                if record and gui.project_config.app.get('nightmare_route_map_version')!='clean_template':
                    path=Path(record['route_image']);path=path if path.is_absolute() else root/path
                    source=read_image(path);rect=record.get('single_floor_crop_rect')
                    if rect:
                        x,y,w,h=map(int,rect);image=source[y:y+h,x:x+w].copy()
                if image is None:image=read_image(gui._resolve_nightmare_clean_template_path(mid,suffix))
        images.append((label,image))
    return make_nightmare_three_floor_sheet(map_id,images)
