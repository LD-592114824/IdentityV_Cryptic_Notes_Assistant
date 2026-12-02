"""Offline-only candidate concurrency replay. No application imports this experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import permutations
import importlib
import json
from pathlib import Path
import platform
from statistics import mean
from threading import Lock
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from benchmark_phosphorosis_prepared_frame import pixels
from profile_phosphorosis_unconfirmed import ROOT, JointMatcher, read_floor_tabs, imread_unicode
from src.phosphorosis_joint import render_candidate


def active_ms(intervals):
    end = 0
    seconds = 0
    for start, stop in sorted(intervals):
        seconds += stop - max(end, start) if stop > end else 0
        end = max(end, stop)
    return seconds * 1000


def trial(engine, roi, workers, pool):
    shared = engine.shared
    localizer = shared.localizer
    masks_module = importlib.import_module(localizer.__package__ + '.src.masked_matcher')
    locate = localizer.localize_image
    search = localizer._run_scale_search
    prepare_masks = masks_module._prepare_observation_masks
    # Only the CV calls run concurrently. The mutable observation cache and
    # the localizer's pre/post-processing remain on a serialized lane.
    lane, mask_lock = Lock(), Lock()
    spans, observations, futures = [], {}, {}
    searches = []
    def scaled_masks(*args, **kwargs):
        with mask_lock:
            return prepare_masks(*args, **kwargs)

    def timed_search(**kw):
        cfg = kw['cfg']
        assert cfg['translation_search_window']['radius_px'] == 48
        assert cfg['fixed_scale'] == 1.490 and not cfg['temporal_alignment_enabled']
        assert not cfg['pre_match_window_fallback_enabled'] and not cfg['low_resolution_coarse_result_fallback_enabled']
        key = kw['template'].map_id
        observations[key] = kw['observation']
        if workers > 1:
            lane.release()
        start = perf_counter()
        try:
            return search(**kw)
        finally:
            stop = perf_counter()
            if workers > 1:
                lane.acquire()
            spans.append((start, stop))
            searches.append(key)

    def run_candidate(key, kw):
        with lane:
            return locate('config.yaml', '', key, **kw)

    def batch(config_path, image_path, key, **request):
        if not futures:
            for floor in engine.catalog.floors:
                if floor.game_floor != -1:
                    continue
                target = shared.entrance_anchors.template_point(floor)
                assert target is not None, floor.key
                anchor = dict(request['translation_anchor'], template_point=target)
                kw = dict(request, template_data=shared.template(floor), translation_anchor=anchor)
                futures[floor.key] = pool.submit(run_candidate, floor.key, kw)
        # Production code receives results in catalog order and uses its
        # normal score/map-id tie break, independent of completion order.
        return futures[key].result()

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(localizer, '_run_scale_search', timed_search))
        if workers > 1:
            hooks.enter_context(patch.object(masks_module, '_prepare_observation_masks', scaled_masks))
            hooks.enter_context(patch.object(localizer, 'localize_image', batch))
        start = perf_counter()
        result = engine.match(roi, floor_hint=-1, game_view=True)
        total = (perf_counter() - start) * 1000
    details = engine.last_details
    reports = details['shared_results']
    assert len(reports) == (14 if engine.catalog.difficulty == 'difficulty' else 15)
    assert len(spans) == len(reports) and set(searches) == set(reports)
    assert details['entrance_anchor']['used'] and not details['entrance_anchor']['fallback']
    assert details['preprocess_cache'] == dict(misses=1, hits=len(reports)-1)
    assert len({id(v) for v in observations.values()}) == 1
    return result, next(iter(observations.values())), dict(workers=workers, match_ms=total,
        cv_wall_ms=active_ms(spans), cv_elapsed_sum_ms=sum((b-a)*1000 for a,b in spans),
        off_order=searches != list(reports))


def verify(engine, result, seg, roi, expected, verify_display):
    details = engine.last_details
    assert (result.frame_hash, result.reason, result.warning) == (expected['hash'], expected['reason'], expected['warning'])
    assert [c.template.key for c in result.candidates] == [r['key'] for r in expected['ranked']]
    for candidate, record in zip(result.candidates, expected['ranked']):
        assert candidate.score == record['score']
        assert [candidate.scale, candidate.tx, candidate.ty] == record['transform']
        assert candidate.support_pixels == record['support']
        if verify_display:
            sheet, overlay = render_candidate(candidate, roi.shape)
            # This historical baseline predates the removal of the viewport box.
            assert np.array_equal(sheet, imread_unicode(candidate.template.path))
            assert pixels(overlay) == record['display'][1]
    assert details['entrance_anchor']['windows'] == expected['windows']
    reports = details['shared_results']
    assert reports.keys() == expected['matches'].keys()
    masks = {k: pixels(v) for k, v in vars(seg).items() if isinstance(v, np.ndarray)}
    for k, rec in expected['matches'].items():
        actual = {field:reports[k][field] for field in rec}
        assert json.loads(json.dumps(actual)) == rec, k
        assert [reports[k]['observation_bbox'], masks] == expected['masks'][k], k
        md = reports[k]['match_diagnostics']
        assert not md.get('pre_match_window_fallback_performed') and not md.get('low_resolution_coarse_result_fallback_performed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--passes', type=int, default=3)
    parser.add_argument('--output', type=Path, default=ROOT/'reports/phosphorosis_parallel_cv_20261106/replay.json')
    args = parser.parse_args()
    assert args.passes >= 1
    app = json.loads((ROOT/'config/config.json').read_text(encoding='utf-8-sig'))
    history = json.loads((ROOT/'reports/phosphorosis_strict_anchor_20261106/historical_audit.json').read_text(encoding='utf8'))
    baseline = json.loads((ROOT/'reports/phosphorosis_prepared_frame_20261106/after.json').read_text(encoding='utf8'))['facts']
    frames = [f for f in history if 'details' in f]
    assert len(frames)==len(baseline)==23
    engine = {d:JointMatcher(ROOT,d,app=app) for d in ('difficulty','nightmare')}
    rois = {}
    for f in frames:
        roi = imread_unicode(Path(f['path']))
        reading = read_floor_tabs(roi)
        assert reading.game_floor == -1
        x,y,w,h = reading.excluded_rect
        roi[y:y+h,x:x+w] = 0
        rois[f['name']] = roi
    rows = []
    orders = list(permutations((1,2,4)))
    with ThreadPoolExecutor(2) as two, ThreadPoolExecutor(4) as four:
        pools = {1:None, 2:two, 4:four}
        for d, eng in engine.items():
            sample = next(f for f in frames if f['difficulty']==d)
            for n in pools:
                trial(eng, rois[sample['name']], n, pools[n])
        for lap in range(args.passes):
            for i, f in enumerate(frames if lap % 2 == 0 else reversed(frames)):
                name, d = f['name'], f['difficulty']
                facts = baseline[name]
                top = facts['ranked']
                tie = len(top)>1 and top[0]['score']==top[1]['score']
                for n in orders[(i+lap*2)%len(orders)]:
                    result, seg, row = trial(engine[d], rois[name], n, pools[n])
                    verify(engine[d], result, seg, rois[name], facts, lap == 0)
                    rows.append(dict(row, name=name, difficulty=d, tie=tie, lap=lap))
            print('pass', lap+1, 'all exact', flush=True)
    summary = {}
    for d in ('overall','difficulty','nightmare','ties'):
        for n in (1,2,4):
            selected=[r for r in rows if r['workers']==n and (d in ('overall',r['difficulty']) or d=='ties' and r['tie'])]
            summary[d,n]=dict(n=len(selected), cv_ms=mean(r['cv_wall_ms'] for r in selected),
                match_ms=mean(r['match_ms'] for r in selected),p95_ms=float(np.percentile([r['match_ms'] for r in selected],95)),
                out_of_order=sum(r['off_order'] for r in selected))
    summary={f'{d}/{n}':v for (d,n),v in summary.items()}
    report=dict(opencv_threads=cv2.getNumThreads(),opencv_version=cv2.__version__,python=platform.python_version(),
                passes=args.passes, frames=len(frames), parity=True, summary=summary, rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()

