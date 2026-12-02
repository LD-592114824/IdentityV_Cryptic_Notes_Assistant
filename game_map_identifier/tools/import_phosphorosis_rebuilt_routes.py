"""Install reviewed author routes with explicit clean-template affine contracts.

Only display assets are written. Recognition templates/configuration are untouched.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.phosphorosis_templates import GAME_FLOORS, NATIVE_VARIANT, load_catalog,catalog_directory
from src.utils import imread_unicode,imwrite_unicode

SOURCE=Path('C:/Users/LD/Desktop/磷光症/重建路线图')
IDENTITY=[[1.,0.,0.],[0.,1.,0.]]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(*, native_only=False, selected_author=None):
    records=json.loads((SOURCE/'重建索引.json').read_text(encoding='utf-8-sig'))
    catalogs={d:load_catalog(ROOT,d,verify_hashes=True) for d in ('difficulty','nightmare')}
    packs={}
    for d in catalogs:
        manifest=catalog_directory(ROOT,d)/'routes.json'
        packs[d]=json.loads(manifest.read_bytes()) if manifest.exists() else {}
    count=annotated=sets=0
    for record in records:
        difficulty={'困难':'difficulty','噩梦':'nightmare'}[record['difficulty']]
        author={'凉哈皮':'lianghapi','展十':'zhanshi'}[record['author']]
        if selected_author is not None and author!=selected_author:
            continue
        mid=record['number']
        native=catalogs[difficulty].floor(mid,-1).path.parent.name==NATIVE_VARIANT
        if native_only and not native:
            continue
        assert sorted(f['game_floor'] for f in record['floors'])==sorted(GAME_FLOORS)
        sets+=1
        directory=catalog_directory(ROOT,difficulty)
        target=directory/'routes'/author/mid
        target.mkdir(parents=True,exist_ok=True)
        entries=packs[difficulty].setdefault(author,{}).setdefault(mid,{})
        for item in record['floors']:
            floor=catalogs[difficulty].floor(mid,item['game_floor'])
            assert item['template_sha256']==floor.sha256,(difficulty,mid,floor.game_floor)
            clean=imread_unicode(floor.path)
            source=Path(item['output'])
            sheet=imread_unicode(source)
            layer_path=Path(item['overlay'])
            layer=cv2.imdecode(np.fromfile(layer_path,np.uint8),cv2.IMREAD_UNCHANGED)
            assert sheet.shape==clean.shape==(floor.height,floor.width,3)
            assert layer.shape==(floor.height,floor.width,4)
            alpha=layer[:,:,3].astype(np.float32)/255.
            expected=np.rint(clean*(1-alpha[:,:,None])+layer[:,:,:3]*alpha[:,:,None]).astype(np.uint8)
            assert np.array_equal(expected,sheet)
            assert np.array_equal(sheet[alpha==0],clean[alpha==0])
            # Keep the entire clean geometry, including the large gray hall.
            # Add annotations outside the room walls; never use screenshot fog
            # filtering on this display asset.
            if native:
                raw=cv2.imdecode(np.fromfile(floor.path,np.uint8),cv2.IMREAD_UNCHANGED)
                assert raw.shape==(*clean.shape[:2],4)
                visible=(raw[:,:,:3].astype(np.uint16)*raw[:,:,3:]//255).astype(np.uint8)
                ghost=np.rint(visible*(1-alpha[:,:,None])+layer[:,:,:3]*alpha[:,:,None]).astype(np.uint8)
            else:
                delta=np.max(np.abs(clean.astype(np.int16)-clean[0,0].astype(np.int16)),axis=2)
                structure=((delta>12)&(clean.max(axis=2)>45)).astype(np.uint8)
                support=cv2.dilate(structure,np.ones((3,3),np.uint8))>0
                ghost=sheet.copy();ghost[~(support|(alpha>0))]=0
            stem=f'b{-floor.game_floor}'
            sheet_path=target/(stem+'.png')
            overlay_path=target/(stem+'_overlay.png')
            annotation_path=target/(stem+'_annotations.png')
            shutil.copy2(source,sheet_path)
            shutil.copy2(layer_path,annotation_path)
            imwrite_unicode(overlay_path,ghost)
            assert sha(sheet_path)==sha(source)
            entries[str(floor.game_floor)]={
                'template_sha256':floor.sha256,
                'sheet':sheet_path.relative_to(directory).as_posix(),
                'overlay':overlay_path.relative_to(directory).as_posix(),
                'annotations':annotation_path.relative_to(directory).as_posix(),
                'sheet_sha256':sha(sheet_path),'overlay_sha256':sha(overlay_path),
                'template_to_sheet':IDENTITY,'template_to_overlay':IDENTITY,
                'sheet_to_template':IDENTITY,'overlay_to_template':IDENTITY,
                'sheet_size':[floor.width,floor.height],'overlay_size':[floor.width,floor.height],
                'calibration_method':'reconstructed_on_unchanged_clean_template_canvas',
                'max_geometry_error_px':0.0,
                'source_route_sha256':record['source_sha256'],
                'template_to_original_author_sheet':item.get('template_to_source_route_matrix'),
                'annotation_pixels':item['annotation_pixels'],
            }
            count+=1
            annotated+=int(item['annotation_pixels']>0)
        print(f'{difficulty} {author} {mid}',flush=True)
    # Publish manifests only after every floor has passed pixel/hash validation.
    for difficulty,pack in packs.items():
        path=catalog_directory(ROOT,difficulty)/'routes.json'
        if path.exists():
            backup=ROOT/'backups/phosphorosis_routes_20261108'/f'{difficulty}_routes.json'
            backup.parent.mkdir(parents=True,exist_ok=True)
            if not backup.exists():shutil.copy2(path,backup)
        temporary=path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(pack,ensure_ascii=False,indent=2),encoding='utf-8')
        temporary.replace(path)
    print(json.dumps({'route_sets':sets,'registered_floors':count,'annotated_floors':annotated}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-only',action='store_true',help='Import only routes rebuilt on native transparent templates')
    parser.add_argument('--author',dest='selected_author',choices=('lianghapi','zhanshi'),
                        help='Import only the selected author’s route assets')
    main(**vars(parser.parse_args()))
