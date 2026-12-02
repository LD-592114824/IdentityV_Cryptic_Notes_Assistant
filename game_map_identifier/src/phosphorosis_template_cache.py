"""Lossless derived-template disk cache; no alternate segmentation algorithm."""
import hashlib
import json
from pathlib import Path
import uuid
import zipfile

import cv2
import numpy as np

CHANNELS=('image','corridor_mask','room_mask','map_mask','edge_mask','stair_mask','distance_transform')


def implementation_fingerprint(local_root):
    digest=hashlib.sha256(cv2.__version__.encode())
    for path in sorted((local_root/'src').glob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def template_cache_key(floor,cfg,implementation):
    stat=floor.path.stat()
    identity=dict(schema=1,path=str(floor.path.resolve()),source_hash=floor.sha256,
                  mtime_ns=stat.st_mtime_ns,size=stat.st_size,config=cfg,implementation=implementation)
    return hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()


def bundled_template_cache_key(floor, cfg, implementation):
    # Immutable release resources move with installation and user-workspace
    # junctions. Their manifest hash, not a developer's absolute path or mtime,
    # identifies the template. Effective config still invalidates derived data.
    identity = dict(schema=1, template=floor.key, source_hash=floor.sha256,
                    config=cfg, implementation=implementation)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def load_or_prepare(floor,cfg,module,cache_root,key):
    path=cache_root/(key+'.npz')
    try:
        with np.load(path,allow_pickle=False) as archive:
            if str(archive['key'].item()) != key:
                raise ValueError('template cache identity mismatch')
            arrays={name:archive[name] for name in CHANNELS}
            offset=tuple(int(v) for v in archive['crop_offset'])
        image=arrays['image']
        shape=image.shape[:2]
        if image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8 or min(shape)<1:
            raise ValueError('invalid cached image')
        if len(offset)!=2 or min(offset)<0 or offset[0]+shape[1]>floor.width or offset[1]+shape[0]>floor.height:
            raise ValueError('invalid cached crop')
        for name,mask in arrays.items():
            if name=='image':continue
            if mask.shape!=shape or mask.dtype!=(np.float32 if name=='distance_transform' else np.uint8):
                raise ValueError('invalid cached channel')
        prepared=module.ProcessedTemplate(map_id=floor.key,**arrays,crop_offset=offset,
            raw_path=str(floor.path),corridor_float=arrays['corridor_mask'].astype(np.float32)/255,
            room_float=arrays['room_mask'].astype(np.float32)/255)
        return prepared,'disk_hit'
    except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile):
        pass
    prepared=module.preprocess_template(floor.path,cfg,None)
    # Atomic replacement: interruption/cancellation cannot expose a half-written
    # archive. An unwritable cache must not prevent the ordinary CV path.
    temp=None
    status='built'
    try:
        cache_root.mkdir(parents=True,exist_ok=True)
        temp=cache_root/(key+'.'+uuid.uuid4().hex+'.tmp')
        with temp.open('wb') as stream:
            np.savez_compressed(stream,key=np.array(key),crop_offset=np.array(prepared.crop_offset),
                                **{name:getattr(prepared,name) for name in CHANNELS})
        temp.replace(path)
    except OSError:
        status='built_uncached'
    finally:
        if temp is not None and temp.exists():
            try:temp.unlink()
            except OSError:pass
    return prepared,status
