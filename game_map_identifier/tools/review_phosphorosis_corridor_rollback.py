"""Export the actual game-view matcher masks, with a diagnostic-only overlay."""
from pathlib import Path
import sys
import json
import hashlib

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.phosphorosis_joint import JointMatcher
from src.phosphorosis_floor import read_floor_tabs
from src.utils import imread_unicode, imwrite_unicode
from src import phosphorosis_preprocess as prep


def main():
    output = ROOT / 'reports/phosphorosis_corridor_color_rollback_20261105/actual_masks'
    output.mkdir(parents=True, exist_ok=True)
    engine = JointMatcher(ROOT, 'nightmare')
    records = []
    original_reject = prep.reject_corridor_fog
    captured = {}

    def observe_reject(image, corridor, room, scale):
        captured['before'] = corridor.copy()
        return original_reject(image, corridor, room, scale)

    prep.reject_corridor_fog = observe_reject
    try:
        for floor, label in ((-2, '图1 · 噩梦12 · -2楼'), (-1, '图2 · 噩梦12 · -1楼')):
            source = ROOT / f'tests/fixtures/phosphorosis_observations/nightmare12_b{-floor}.png'
            roi = imread_unicode(source)
            reading = read_floor_tabs(roi)
            fx, fy, fw, fh = reading.excluded_rect
            roi[fy:fy+fh, fx:fx+fw] = 0
            result = engine.match(roi, floor_hint=reading.game_floor, canvas_scale=1., game_view=True)
            observation = engine.last_preprocess
            x, y, w, h = observation.bounds
            crop = roi[y:y+h, x:x+w].copy()
            kept = observation.room | observation.corridor
            masked = crop.copy()
            masked[kept == 0] = 0
            rx, ry, rw, rh = observation.details['reference_crop']
            before = captured['before'][y-ry:y-ry+h, x-rx:x-rx+w]
            assert before.shape == observation.corridor.shape
            removed = (before > 0) & (observation.corridor == 0)
            overlay = crop.copy()
            overlay[removed] = (overlay[removed] * .4 + np.array([170, 65, 255]) * .6).astype(np.uint8)
            contours, _ = cv2.findContours(observation.corridor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, (85, 235, 95), 1)
            prefix = f'nightmare12_b{-floor}'
            for name, image in (('cropped_roi', crop), ('masked_roi', masked),
                                ('corridor_mask', observation.corridor), ('room_mask', observation.room),
                                ('corridor_before_wall_filter', before), ('corridor_review', overlay)):
                imwrite_unicode(output / f'{prefix}_{name}.png', image)
            # Review panels are resized only for display; all artifacts above are native pixels.
            panel_width, header = 600, 105
            panel_height = round(h * panel_width / w)
            sheet = Image.new('RGB', (panel_width * 3, panel_height + header + 55), '#111923')
            draw = ImageDraw.Draw(sheet)
            font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 24)
            small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 19)
            draw.text((20, 12), f'{label}   |   实际匹配裁剪 {w}×{h}', font=font, fill='#eef3fa')
            for i, (title, image) in enumerate((('原图：实际裁剪', crop), ('实际掩膜：房间＋走廊', masked), ('走廊检查：绿线保留，粉色为去雾剔除', overlay))):
                draw.text((i * panel_width + 16, 62), title, font=small, fill='#b8c8d8')
                tile = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).resize((panel_width, panel_height), Image.Resampling.LANCZOS)
                sheet.paste(tile, (i * panel_width, header))
            draw.text((20, header+panel_height+14), '真实 game_view=True 输出；粉色是被过滤的候选，不代表全部都是走廊。原尺寸文件单独保存。', font=small, fill='#b8c8d8')
            sheet.save(output / f'{prefix}_comparison.png')
            best = result.candidates[0]
            records.append(dict(floor=floor, source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                bounds_roi=list(observation.bounds), bounds_screen=[x+830,y+41,w,h],
                                details=observation.details, corridor_pixels=int(cv2.countNonZero(observation.corridor)),
                                removed_in_final_crop=int(removed.sum()), best_map=best.template.map_id, score=best.score))
    finally:
        prep.reject_corridor_fog = original_reject
    (output / 'manifest.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(records, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
