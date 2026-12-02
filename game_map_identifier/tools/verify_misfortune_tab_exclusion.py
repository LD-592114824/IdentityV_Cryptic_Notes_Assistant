"""Replay supplied full frames through capture and packaged preprocessing."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.audit_misfortune_floor_runtime import replay
from src.misfortune_floor import apply_misfortune_floor_ignore
from src.shared_cv_options import apply_runtime_options
from src.utils import imread_unicode, imwrite_unicode


def main():
    bundle = Path('D:/IVH/软件发布/第五人格摸金助手_2.0.0_正式发布/application')
    out = ROOT / 'reports/misfortune_tab_fix_20261108'
    out.mkdir(parents=True, exist_ok=True)
    app = json.loads((bundle/'config/config.json').read_text(encoding='utf-8-sig'))
    base = yaml.safe_load((bundle/'game_map_localizer/config.yaml').read_text(encoding='utf-8-sig'))
    apply_runtime_options(base, app)
    sources = {
        'nightmare': 'codex-clipboard-f623e861-407c-4632-864a-7129364cda8b.png',
        'difficulty': 'codex-clipboard-0f98f4c8-094e-42cc-8d03-b2046dda0aa0.png',
    }
    report = []
    for profile, name in sources.items():
        image = imread_unicode(Path('C:/Users/LD/AppData/Local/Temp')/name)
        for size in ((2560,1440),(1920,1080),(1280,720),(2560,1600),(3440,1440)):
            case = out / f'{profile}_{size[0]}x{size[1]}'
            case.mkdir(exist_ok=True)
            capture = replay(image, app, profile, size, (-120,75))
            roi = capture.pop('roi')
            imwrite_unicode(case/'input_roi.png', roi)
            cfg = copy.deepcopy(base)
            cfg['map_roi'] = [0,0,roi.shape[1],roi.shape[0]]
            apply_misfortune_floor_ignore(cfg, app, profile)
            (case/'config.json').write_text(json.dumps(cfg), encoding='utf-8')
            subprocess.run([sys.executable, str(ROOT/'tools/replay_packaged_misfortune_crop.py'),
                '--bundle', str(bundle), '--config', str(case/'config.json'),
                '--image', str(case/'input_roi.png'), '--output', str(case/'after')],
                check=True, capture_output=True)
            data = json.loads((case/'after/crop.json').read_text(encoding='utf-8'))
            x,y,w,h = data['temporal_canvas_bbox']
            # No tab can enter the final observation, including the unselected digits.
            leftmost_tab = min(v[0] for v in capture['details']['tab_boxes'].values())
            assert x+w < leftmost_tab, (profile,size,data)
            assert capture['floor'] == ('2nd' if profile=='nightmare' else '1st')
            assert cfg['static_ignore_rois'][:2] == base['static_ignore_rois'][:2]
            item = dict(profile=profile,size=size,floor=capture['floor'],
                        crop_bbox=data['temporal_canvas_bbox'],tab_excluded=True)
            if size == (2560,1440):
                before_cfg = copy.deepcopy(base)
                before_cfg['map_roi'] = cfg['map_roi']
                (case/'before_config.json').write_text(json.dumps(before_cfg), encoding='utf-8')
                subprocess.run([sys.executable,str(ROOT/'tools/replay_packaged_misfortune_crop.py'),
                    '--bundle',str(bundle),'--config',str(case/'before_config.json'),
                    '--image',str(case/'input_roi.png'),'--output',str(case/'before')],
                    check=True,capture_output=True)
                b = json.loads((case/'before/crop.json').read_text(encoding='utf-8'))
                bx,by,bw,bh = b['temporal_canvas_bbox']
                item['before_bbox'] = b['temporal_canvas_bbox']
                item['preserved_map_masks'] = {}
                for kind in ('corridor_mask','room_mask','map_mask','edge_mask'):
                    old = np.zeros(roi.shape[:2],np.uint8)
                    old[by:by+bh,bx:bx+bw] = imread_unicode(case/f'before/{kind}.png')[:,:,0]
                    new = imread_unicode(case/f'after/{kind}.png')[:,:,0]
                    equal = np.array_equal(old[y:y+h,x:x+w],new)
                    item['preserved_map_masks'][kind] = bool(equal)
                    old_crop = old[y:y+h,x:x+w]
                    removed = int(np.count_nonzero((old_crop>0)&(new==0)))
                    added = int(np.count_nonzero((old_crop==0)&(new>0)))
                    item.setdefault('map_mask_changes',{})[kind] = dict(removed=removed,added=added)
                    # Removing the false UI component can enable the existing
                    # one-component player-glyph cleanup. Verify the structure
                    # is retained; report those changes rather than hide them.
                    if profile == 'nightmare':
                        assert equal,(profile,kind)
                    elif kind == 'corridor_mask':
                        assert removed/max(1,np.count_nonzero(old_crop)) < 0.01
                item['teammate_cleanup_before'] = b.get('teammate_ignore_review')
                item['teammate_cleanup_after'] = data.get('teammate_ignore_review')
            report.append(item)
            print(json.dumps(item),flush=True)
    (out/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
