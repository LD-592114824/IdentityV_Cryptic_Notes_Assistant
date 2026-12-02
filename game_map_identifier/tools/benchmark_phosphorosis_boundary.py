"""Paired replay of search-only border repair; no application config writes."""
from pathlib import Path
import hashlib
import json
import random
import sys
import time
from contextlib import nullcontext
from statistics import mean, median
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.phosphorosis_joint import JointMatcher, JointSession, render_candidate
from src.utils import imread_unicode, imwrite_unicode


def main():
    out = ROOT/'reports/phosphorosis_boundary_fix_20261107'
    out.mkdir(parents=True, exist_ok=True)
    engine = JointMatcher(ROOT, 'difficulty')
    module = engine.shared.localizer
    cases = []
    for directory in sorted((ROOT/'assets/debug/semantic_cv_location/phosphorosis').glob('20261107_2113*')):
        metadata = json.loads((directory/'result.json').read_text(encoding='utf-8'))
        image = imread_unicode(directory/'input_roi.png')
        x, y, w, h = metadata['floor_detection']['excluded_rect']
        image[y:y+h, x:x+w] = 0
        cases.append((directory, metadata, image))
    assert len(cases) == 3

    def run(case, mode, verify=False):
        directory, metadata, image = case
        # Restores exactly the pre-fix 8-pixel border with the same corrected
        # clean templates, preprocessing, matcher and explicit search window.
        context = patch.object(module, '_anchor_search_border_padding',
            side_effect=lambda *args: args[-1]) if mode == 'before' else nullcontext()
        start = time.perf_counter()
        with context:
            observation = engine.match(image, floor_hint=-1, game_view=True,
                                       canvas_scale=metadata['canvas_scale'])
        match_ms = (time.perf_counter()-start)*1000
        best = observation.candidates[0]
        hud, overlay = render_candidate(best, image.shape)
        total_ms = (time.perf_counter()-start)*1000
        details = engine.last_details
        reports = details['shared_results']
        row = dict(sample=directory.name, mode=mode, match_ms=match_ms, match_and_render_ms=total_ms,
                   ncc_ms=details['entrance_anchor']['detector_ms'],
                   cv_ms=sum(p['timings'].get('coarse_match_ms', 0) for p in reports.values()))
        if not verify:
            return row
        assert len(reports) == 14
        assert abs(best.scale-1/1.490) < 1e-7
        assert not details['entrance_anchor']['fallback']
        for channel, filename in [('room', 'room_mask'), ('corridor', 'corridor_mask'), ('edges', 'edge_mask')]:
            saved = cv2.imdecode(np.fromfile(directory/(filename+'.png'), np.uint8), 0)
            assert np.array_equal(saved, getattr(engine.last_preprocess, channel))
        assert list(engine.last_preprocess.bounds) == metadata['preprocess']['match_bounds']
        for candidate in observation.candidates:
            report = reports[candidate.template.key]
            window = details['entrance_anchor']['windows'][candidate.template.key]
            assert window['radius_px'] == 48
            assert max(abs(report['best_position'][i]-window['predicted_top_left'][i]) for i in range(2)) <= 48.5
            assert not report['match_diagnostics']['pre_match_window_fallback_performed']
        session = JointSession()
        assert session.accept(session.generation, observation)
        assert session.locked_map is None
        if mode == 'after':
            assert [c.template.map_id for c in observation.candidates[:2]] == ['10', '14']
            assert observation.candidates[0].score == observation.candidates[1].score
            assert session.confirm('14') and session.locked_map == '14'
            session.reset()
            assert session.locked_map is None
        point = engine.shared.entrance_anchors.template_point(best.template)
        error = np.array(point)*best.scale + [best.tx, best.ty] - details['entrance_anchor']['roi_entrance']
        row.update(score=best.score, pose=[best.scale, best.tx, best.ty],
                   ranking=[(c.template.map_id, c.score) for c in observation.candidates],
                   entrance_error_xy=error.tolist(), masks_and_crop_unchanged=True,
                   manual_lock_verified=True,
                   boundaries={key: dict(padding=p['anchor_search_boundary'],
                        actual_windows=p['match_diagnostics'].get('translation_search_window'),
                        predicted=details['entrance_anchor']['windows'][key]) for key, p in reports.items()})
        if mode == 'after':
            for key, p in reports.items():
                bounds = p['match_diagnostics']['translation_search_window']
                # All 97x97 integer placements of the original +/-48 domain
                # are available, including positions outside template crops.
                assert len(bounds) == 1 and bounds[0][2]-bounds[0][0] == 96 and bounds[0][3]-bounds[0][1] == 96
        if '211337' in directory.name:
            blend = image.copy()
            active = np.any(overlay != 0, axis=2)
            blend[active] = cv2.addWeighted(image, .5, overlay, .5, 0)[active]
            imwrite_unicode(out/(mode+'_alignment.png'), blend)
            x, y, w, h = engine.last_preprocess.bounds
            imwrite_unicode(out/(mode+'_detail.png'), blend[y:y+h, x:x+w])
            imwrite_unicode(out/(mode+'_overlay.png'), overlay)
        return row

    # Prime disk, padded-template and rendering caches equally for both paths.
    for _ in range(2):
        for case in cases:
            for mode in ('before', 'after'):
                run(case, mode)
    rows = []
    rng = random.Random(20261107)
    for repetition in range(10):
        order = list(cases)
        rng.shuffle(order)
        for case in order:
            for mode in (('before', 'after') if repetition % 2 == 0 else ('after', 'before')):
                rows.append(run(case, mode))
    verification = [run(case, mode, True) for case in cases for mode in ('before', 'after')]
    summary = {}
    for mode in ('before', 'after'):
        subset = [r for r in rows if r['mode'] == mode]
        summary[mode] = {k: dict(mean=mean(r[k] for r in subset), median=median(r[k] for r in subset),
                                p95=float(np.percentile([r[k] for r in subset], 95)))
                         for k in ('match_ms', 'match_and_render_ms', 'cv_ms', 'ncc_ms')}
    data = dict(description='Same 3 real ROIs, 10 alternating paired warm replays each; excludes input delays, player detection and disk saving',
                summary=summary, rows=rows, verification=verification)
    (out/'benchmark.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
