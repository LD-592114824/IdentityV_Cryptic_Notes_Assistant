"""Replay the untouched pre-integration misfortune entry in an isolated process.

The identifier's `src` package is deliberately never imported in this process.
Artifacts are compared against the new adapter by test_phosphorosis_shared_cv.
"""
from pathlib import Path
import importlib.util
import json
import sys
import cv2
import numpy as np
import yaml

root = Path(__file__).resolve().parents[1]
local = root.parent/'game_map_localizer'
sys.path.insert(0,str(local))
backup = root/'backups/phosphorosis_shared_cv_20261106'

def load(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

old = load('baseline_localize',backup/'localize_frame.py')
templates = load('src.baseline_templates',backup/'template_preprocessor.py')
options = load('baseline_options',root/'src/shared_cv_options.py')
cfg = yaml.safe_load((local/'config.yaml').read_text(encoding='utf-8-sig'))
app = json.loads((root/'config/config.json').read_text(encoding='utf-8-sig'))
options.apply_runtime_options(cfg,app)
output = root/'reports/phosphorosis_shared_cv_20261106/baseline'
output.mkdir(parents=True,exist_ok=True)
cfg.update(map_roi=None,per_layout_scale_path='',fixed_scale=1.49,
           temporal_alignment_enabled=False,save_debug_images=False,
           player_detector={'backend':'hsv'})
records = []
for name, source_floor in [('nightmare12_b1',4),('nightmare12_b2',3),('wide_entry_b1',4)]:
    case = output/name
    case.mkdir(exist_ok=True)
    template_path = root/f'assets/modes/phosphorosis/nightmare/templates/12/default-with-background/floor-{source_floor}.png'
    template = templates.preprocess_template(template_path,cfg,case/'templates')
    cfg['processed_template_dir'] = str(case/'templates')
    image = cv2.imdecode(np.fromfile(root/f'tests/fixtures/phosphorosis_observations/{name}.png',np.uint8),1)
    # Replay's UI exclusion must match the actual controller. Geometry and
    # confirmed label come from its saved floor reader, loaded without `src`.
    # The calling test writes the exact controller-excluded input, avoiding
    # importing both unrelated projects named `src` into the same interpreter.
    input_path = output/(name+'_input.png')
    if not input_path.is_file():
        raise RuntimeError(f'Missing prepared test input: {input_path}')
    image = cv2.imdecode(np.fromfile(input_path,np.uint8),1)
    x,y,w,h = 0,0,0,0
    image[y:y+h,x:x+w] = 0
    captures = []
    original = old._run_scale_search
    def capture(**kwargs):
        captures.append(kwargs['observation'])
        return original(**kwargs)
    old._run_scale_search = capture
    result = old.localize_image('config.yaml','',f'floor-{source_floor}',
        config_data=cfg,image_data=image,write_result=False,emit_console=False)
    old._run_scale_search = original
    seg = captures[-1]
    for channel in ('room_mask','corridor_mask','edge_mask','map_mask','ignore_mask'):
        cv2.imencode('.png',getattr(seg,channel))[1].tofile(case/(channel+'.png'))
    (case/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    records.append({'case':name,'best_position':result['best_position'],
        'scale':result['best_scale'],'bounds':result['observation_bbox']})
print(json.dumps(records,ensure_ascii=False))
