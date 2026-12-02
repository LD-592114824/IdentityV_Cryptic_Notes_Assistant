"""Export actual packaged worker observation immediately before matching."""
import argparse
import importlib.abc
import importlib.util
import json
import marshal
from pathlib import Path
import sys
import types

import cv2
import numpy as np
from PyInstaller.archive.readers import CArchiveReader


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    root = a.bundle / 'game_map_localizer'
    arc = CArchiveReader(str(root / 'GameMapLocalizer.exe'))
    pyz = arc.open_embedded_archive('PYZ.pyz')

    class PackagedSource(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == 'src' or fullname.startswith('src.'):
                if fullname in pyz.toc:
                    return importlib.util.spec_from_loader(fullname, self, is_package=bool(pyz.toc[fullname][0]))
        def create_module(self, spec):
            return None
        def exec_module(self, module):
            name = module.__name__
            module.__file__ = str(root / (name.replace('.', '/') + '.py'))
            if name == 'src':
                module.__path__ = [str(root / 'src')]
            exec(pyz.extract(name), module.__dict__)

    sys.meta_path.insert(0, PackagedSource())
    mod = types.ModuleType('packaged_localize_frame')
    mod.__file__ = str(root / 'localize_frame.py')
    mod.__package__ = ''
    sys.modules[mod.__name__] = mod
    exec(marshal.loads(arc.extract('localize_frame')), mod.__dict__)
    cfg = json.loads(a.config.read_text(encoding='utf-8'))
    cfg['processed_template_dir'] = str(root / 'templates_processed')
    cfg['output_dir'] = str(a.output)
    cfg['save_debug_images'] = cfg['save_full_debug_images'] = False
    cfg['per_layout_scale_path'] = ''
    a.output.mkdir(parents=True, exist_ok=True)

    class Captured(Exception):
        pass

    def save(name, image):
        cv2.imencode('.png', image)[1].tofile(str(a.output / (name + '.png')))

    def capture(**kwargs):
        state = sys._getframe(1).f_locals
        roi = state['roi']
        x, y, w, h = state['obs_bbox']
        save('final_roi', roi[y:y+h, x:x+w])
        save('semantic_precrop', roi)
        for name in ('map_mask', 'corridor_mask', 'room_mask', 'edge_mask', 'ignore_mask'):
            value = getattr(state['match_segmentation'], name)
            if value is not None:
                save(name, value)
        data = {key: list(state[key]) for key in (
            'roi_pre_crop_bbox', 'obs_bbox', 'temporal_canvas_bbox', 'source_roi_size')}
        data['sparse_corridor_review'] = state.get('sparse_corridor_review')
        data['teammate_ignore_review'] = state.get('teammate_ignore_review')
        (a.output / 'crop.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(data, ensure_ascii=False))
        raise Captured()

    mod._temporal_alignment_candidate = capture
    try:
        # Template choice cannot affect screenshot preprocessing; stop before matching.
        mod.localize_image(str(a.config), str(a.image), 'nightmare_23_2nd',
                           config_data=cfg, write_result=False, emit_console=False)
    except Captured:
        pass


if __name__ == '__main__':
    main()
