"""Install the reviewed November nightmare geometry in the development tree only.

Staging and backups are outside packaged assets. Source exports are never modified.
Run without --apply to stage/review; --apply promotes the staged manifest.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT.parent / 'game_map_localizer'
SOURCE = Path('C:/Users/LD/Desktop/厄运之女/噩梦重建成果')
sys.path[:0] = [str(ROOT), str(ROOT.parent)]
from src.utils import imread_unicode, imwrite_unicode
from game_map_localizer.src.template_preprocessor import preprocess_template
from game_map_localizer.src.utils import load_yaml

VERSIONS = {
    'lianghapi': ('nightmare_lianghapi_route_maps_dir', 'nightmare_lianghapi_route_map_affines.json'),
    'zhanshi': ('nightmare_zhanshi_fast_route_maps_dir', 'nightmare_zhanshi_route_map_affines.json'),
    'zhanshi_full_coffin': ('nightmare_zhanshi_full_coffin_route_maps_dir', 'nightmare_zhanshi_full_coffin_route_map_affines.json'),
}
FLOORS = ('b1', '1st', '2nd')


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p, data):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def points(matrix, values):
    a = np.asarray(values, dtype=float)
    return (np.c_[a, np.ones(len(a))] @ matrix.T).tolist()


def migrate_region(region, matrix):
    r = copy.deepcopy(region)
    r['center'] = points(matrix, [r['center']])[0]
    # Enclosing axis-aligned bounds preserve the entire old region under shear.
    r['width'], r['height'] = (np.abs(matrix[:, :2]) @ [r['width'], r['height']]).tolist()
    return r


def migrate_anchor(item, matrix):
    r = copy.deepcopy(item)
    if 'point' in r: r['point'] = points(matrix, [r['point']])[0]
    if 'radius' in r: r['radius'] *= float(np.linalg.svd(matrix[:, :2], compute_uv=False).max())
    if 'regions' in r: r['regions'] = [migrate_region(x, matrix) for x in r['regions']]
    return r


def stage(run):
    app = read(ROOT/'config/config.json')
    clean_root = Path(app['nightmare_clean_template_dir'])
    records = [r for r in read(SOURCE/'重建索引.json') if r['status'] == 'main']
    mapping = [r for r in read(SOURCE/'编号对应表.json') if r['status'] == 'main']
    assert len(records) == 84 and len(mapping) == 28
    manifest = []
    def target_file(target):
        target = Path(target).resolve()
        assert target.is_relative_to(ROOT) or target.is_relative_to(LOCAL)
        staged = run/'stage'/target.relative_to(ROOT.parent)
        staged.parent.mkdir(parents=True, exist_ok=True)
        manifest.append({'target': str(target), 'staged': str(staged),
                         'before_sha256': sha(target) if target.exists() else None})
        return staged
    def staged_json(target, data):
        write(target_file(target), data)
    inverses = {}
    sizes = {}
    now = datetime.now().astimezone().isoformat()
    summary = read(SOURCE/'Scale1490_ROI验证_20261108_211630/review_summary.json')
    missing = set(summary['missing_reference_roi_floor_ids'])
    baseline = read(ROOT/'config/nightmare_per_layout_semantic_cv_scales.json')
    confirmed = read(ROOT/'config/nightmare_confirmed_semantic_cv_scales.json')
    cache_cfg = load_yaml(LOCAL/'config.yaml')
    for record in mapping:
        for floor in record['floors']:
            mid = f"nightmare_{record['program_id']}_{floor['floor']}"
            f = next(x for r in records if r['program_id'] == record['program_id'] for x in r['floors'] if x['floor'] == floor['floor'])
            old = clean_root/(mid+'.png')
            assert sha(old) == f['old_template_sha256'], f'Old geometry changed: {mid}'
            assert sha(f['template']) == f['template_sha256']
            inverses[mid] = cv2.invertAffineTransform(np.asarray(floor['new_to_old'], dtype=float))
            sizes[mid] = f['size']
            staged = target_file(old); shutil.copy2(f['template'], staged)
            processed_root = run/'cache'
            preprocess_template(staged, cache_cfg, processed_root)
            for file in (processed_root/mid).iterdir():
                if file.name == 'meta.json':
                    meta = read(file); meta['raw_path'] = str(old)
                    meta['template_sha256'] = sha(staged)
                    meta['geometry_revision'] = 'nightmare_20261108'
                    write(file, meta)
                shutil.copy2(file, target_file(LOCAL/'templates_processed'/mid/file.name))
            provenance = dict(scale=1.490, source='user_approved_new_clean_templates_fixed149_20261108',
                template_sha256=sha(staged), source_client_size=[2560,1440], source_roi_size=[1474,1332],
                updated_at=now, knowledge_anchor_eligible=False, independent_calibration=False,
                roi_replay_coverage=mid not in missing,
                review_report=str(SOURCE/'Scale1490_ROI验证_20261108_211630/叠加验收.html'),
                review_note='用户授权全部新底图统一1.490；62/84楼层有离线ROI证据，未覆盖楼层不记作独立标定。')
            baseline['layouts'][mid] = provenance
            # Old resolutions refer to superseded geometry. Archive, do not reuse.
            confirmed['layouts'][mid] = {'1474x1332': dict(provenance, roi_size=[1474,1332], confirmed_at=now)}
        print('STAGED TEMPLATES', record['program_id'], flush=True)
    staged_json(ROOT/'config/nightmare_per_layout_semantic_cv_scales.json', baseline)
    staged_json(ROOT/'config/nightmare_confirmed_semantic_cv_scales.json', confirmed)

    for version, (key, filename) in VERSIONS.items():
        directory = f'assets/nightmare_route_maps_{version}_rebuilt_20261108'
        app[key] = directory
        if version == 'zhanshi': app['nightmare_zhanshi_route_maps_dir'] = directory
        data = dict(version=3, description='Reviewed November geometry; exact native floor-to-sheet placement.',
                    geometry_revision='nightmare_20261108', created_at=now, maps={})
        for r in [r for r in records if r['version'] == version]:
            number = int(r['program_id']); route_rel = f'{directory}/{number}.png'
            route_file = target_file(ROOT/route_rel); shutil.copy2(r['overview'], route_file)
            route = imread_unicode(route_file); overlay = np.zeros_like(route)
            route_hash = sha(route_file)
            for f in r['floors']:
                mid = f"nightmare_{number:02d}_{f['floor']}"
                matrix = np.asarray(f['new_to_combined'], float)
                np.testing.assert_array_equal(matrix[:,:2], np.eye(2))
                x,y = np.rint(matrix[:,2]).astype(int); w,h = f['size']
                image = imread_unicode(Path(f['output'])); base = imread_unicode(Path(f['template']))
                layer = cv2.imdecode(np.fromfile(f['layer'],dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                assert image.shape[:2] == (h,w)
                np.testing.assert_array_equal(route[y:y+h,x:x+w], image)
                # Remove only the exact uniform export background; retain every
                # structural pixel and every rebuilt annotation (no fog heuristic).
                visible = np.any(base != base[0,0], axis=2) | (layer[:,:,3] > 0)
                overlay[y:y+h,x:x+w][visible] = image[visible]
                native_rel = f'{directory}/native_single/{mid}.png'
                shutil.copy2(f['output'], target_file(ROOT/native_rel))
                pts = [[0,0],[w-1,0],[0,h-1],[w-1,h-1],[w/2,h/2]]
                data['maps'][mid] = dict(route_image=route_rel, overlay_image=f'{directory}/overlay/{number}.png',
                    template_image=str(clean_root/(mid+'.png')), template_sha256=f['template_sha256'],
                    route_sha256=route_hash, template_size=[w,h], route_size=list(route.shape[1::-1]),
                    matrix=matrix.tolist(), inverse_matrix=cv2.invertAffineTransform(matrix).tolist(),
                    template_points=pts, route_points=points(matrix,pts),
                    single_floor_image=native_rel, single_floor_crop_rect=[int(x),int(y),w,h],
                    overlay_floor_crop_rect=[int(x),int(y),w,h],
                    single_floor_matrix=[[1,0,0],[0,1,0]], native_single_image=native_rel,
                    native_single_matrix=[[1,0,0],[0,1,0]],
                    source='user_approved_native_rebuild_20261108', fit_model='exact_known_canvas_translation',
                    visual_review_approved=True, runtime_installed=True,
                    source_rebuild_index=str(SOURCE/'重建索引.json'),
                    reconstruction_registration_score=f['registration']['iou'])
            imwrite_unicode(target_file(ROOT/f'{directory}/overlay/{number}.png'), overlay)
            print('STAGED ROUTES', version, number, flush=True)
        assert len(data['maps']) == 84
        staged_json(ROOT/'config'/filename, data)

    # Migrate all runtime spatial restrictions from old template to new template.
    for filename, floor in [('nightmare_basement_tp_points.json','b1'),
                            ('nightmare_first_floor_front_door_entry_points.json','1st'),
                            ('nightmare_second_floor_side_door_entry_points.json','2nd')]:
        data = read(ROOT/'config'/filename)
        for mid, value in data['maps'].items():
            m = inverses[mid+'_'+floor]
            data['maps'][mid] = [migrate_anchor(v,m) for v in value] if isinstance(value,list) else migrate_anchor(value,m)
            if isinstance(data['maps'][mid], list):
                w,h = sizes[mid+'_'+floor]
                valid=[]
                for anchor in data['maps'][mid]:
                    x,y=anchor['point']
                    if 0 <= x < w and 0 <= y < h: valid.append(anchor)
                    else:
                        data.setdefault('inactive_anchors',[]).append(dict(map_id=mid,anchor=anchor,
                            reason='legacy_anchor_outside_template_canvas_after_geometry_migration'))
                assert valid, f'No valid entry anchor left: {mid}'
                data['maps'][mid] = valid
        data['geometry_revision'] = 'nightmare_20261108'
        staged_json(ROOT/'config'/filename, data)
    data = read(ROOT/'config/nightmare_floor_transition_links.json')
    for mid, groups in data['maps'].items():
        for links in groups.values():
            for link in links:
                for floor in FLOORS:
                    m = inverses[mid+'_'+floor]
                    if floor in link: link[floor] = points(m,[link[floor]])[0]
                    if floor in link.get('regions',{}): link['regions'][floor] = [migrate_region(r,m) for r in link['regions'][floor]]
                    if floor in link.get('radius',{}): link['radius'][floor] *= float(np.linalg.svd(m[:,:2],compute_uv=False).max())
    data['geometry_revision'] = 'nightmare_20261108'
    staged_json(ROOT/'config/nightmare_floor_transition_links.json', data)
    staged_json(ROOT/'config/config.json', app)
    for item in manifest: item['sha256'] = sha(item['staged'])
    assert len({r['target'] for r in manifest}) == len(manifest)
    write(run/'old_to_new.json', {k:v.tolist() for k,v in inverses.items()})
    write(run/'manifest.json', manifest)
    print('STAGE READY',run,len(manifest),flush=True)


def install(run):
    manifest = read(run/'manifest.json')
    for item in manifest:
        target = Path(item['target'])
        assert (sha(target) if target.exists() else None) == item['before_sha256'], str(target)
        assert sha(item['staged']) == item['sha256']
    for item in manifest:
        target = Path(item['target'])
        if target.exists():
            backup = run/'backup'/target.relative_to(ROOT.parent)
            backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(target,backup)
    changed=[]
    try:
        # Config is last in manifest, after all referenced resources exist.
        for item in manifest:
            target = Path(item['target']);target.parent.mkdir(parents=True,exist_ok=True)
            tmp = target.with_name(target.name+'.nightmare-install.tmp')
            shutil.copy2(item['staged'],tmp);tmp.replace(target);changed.append(item)
            assert sha(target)==item['sha256']
    except Exception:
        for item in reversed(changed):
            target=Path(item['target']);backup=run/'backup'/target.relative_to(ROOT.parent)
            if backup.exists():shutil.copy2(backup,target)
            else:target.unlink()
        raise
    write(run/'installed.json',dict(installed_at=datetime.now().isoformat(),files=len(manifest),
        maps=28,floors=84,route_variants=3,scale=1.490,user_distribution_modified=False))
    print('INSTALLED',run,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path);parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    run=args.run or Path('D:/IVH/offline_runs')/('nightmare_dev_install_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    if not args.run:
        run.mkdir(parents=True)
        (ROOT/'reports/misfortune_new_templates_20261108/install_run_path.txt').write_text(str(run),encoding='utf-8')
        stage(run)
    if args.apply:install(run)
