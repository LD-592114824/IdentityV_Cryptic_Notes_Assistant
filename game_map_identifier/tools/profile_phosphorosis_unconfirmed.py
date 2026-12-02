"""Time exclusive stages from an in-memory game ROI through the worker's outputs."""
from collections import Counter
from contextlib import ExitStack
import importlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import runtime_diagnostics
from src.phosphorosis_diagnostics import ObservationTrace
from src.phosphorosis_floor import read_floor_tabs
from src.phosphorosis_joint import JointMatcher, render_candidate
from src.utils import imread_unicode


def now_ms():
    return time.perf_counter() * 1000


def measure(engines, frame, roi, app, trace_root, cold):
    difficulty = frame['difficulty']
    stages = Counter()
    started = now_ms()
    reading = read_floor_tabs(roi)
    assert reading.game_floor == -1
    x,y,w,h = reading.excluded_rect
    match_roi = roi.copy()
    match_roi[y:y+h,x:x+w] = 0
    stages['floor_and_roi'] = now_ms() - started

    def timed(group, fn):
        def run(*args, **kwargs):
            begin = now_ms()
            try:
                return fn(*args, **kwargs)
            finally:
                stages[group] += now_ms() - begin
        return run

    trace = timed('diagnostics', ObservationTrace)(trace_root,
        app['semantic_cv_development_roi_capture_enabled'],roi,difficulty=difficulty,
        generation=1,locked_map=None,floor=-1,canvas_scale=1.0,screen_roi=[830,41,1474,1332],
        floor_detection=reading.details)
    if cold:
        engines[difficulty] = timed('engine_init', JointMatcher)(ROOT,difficulty,app=app)
    engine = engines[difficulty]
    shared = engine.shared
    cache_type = importlib.import_module(shared.localizer.__package__+'.src.observation_cache').ObservationCache
    localize = shared.localizer.localize_image

    def measured_localize(*args, **kwargs):
        callback = kwargs['observation_callback']
        def checkpoint(*values):
            callback(*values)
            stages['preparation_including_cache'] += now_ms() - begin
        kwargs['observation_callback'] = checkpoint
        begin = now_ms()
        return localize(*args, **kwargs)

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(shared.localizer,'localize_image',measured_localize))
        for obj,method,group in [(cache_type,'fingerprint','cache_hash'),(cache_type,'get','cache_copy'),
                (cache_type,'put','cache_copy'),(shared,'template','templates'),
                (shared.entrance_anchors,'template_point','templates')]:
            wrapper = timed(group,getattr(obj,method))
            hooks.enter_context(patch.object(obj,method,staticmethod(wrapper) if method=='fingerprint' else wrapper))
        begin_match = now_ms()
        result = engine.match(match_roi,floor_hint=-1,game_view=True)
        match_ms = now_ms() - begin_match
    details = engine.last_details
    assert details['entrance_anchor']['used'] and not details['entrance_anchor']['fallback']
    assert all(win['radius_px']==48 for win in details['entrance_anchor']['windows'].values())
    if result.candidates and not result.reason:
        _,overlay = timed('render',render_candidate)(result.candidates[0],roi.shape)
        overlay[y:y+h,x:x+w] = 0
    timed('diagnostics',trace.finish)(engine,result)
    total = now_ms() - started

    stages['entrance_detector'] = details['entrance_anchor']['detector_ms']
    stages['cv_search'] = sum(r['timings']['temporal_search_total_ms'] for r in details['shared_results'].values())
    stages['preparation'] = stages.pop('preparation_including_cache') - stages['cache_hash'] - stages['cache_copy']
    match_components = ('entrance_detector','cv_search','preparation','cache_hash','cache_copy','templates')
    stages['other_match'] = match_ms - sum(stages[k] for k in match_components)
    stages['other_worker'] = total - sum(stages.values())
    assert min(stages.values()) >= -0.01
    return dict(name=frame['name'], difficulty=difficulty,cold=cold,total_ms=total,
                match_ms=match_ms,stages_ms=dict(stages),maps=len(details['shared_results']),
                cache=details['preprocess_cache'],preview=bool(result.candidates))


def average(rows):
    keys = sorted({key for row in rows for key in row['stages_ms']})
    return dict(n=len(rows),total_ms=statistics.mean(row['total_ms'] for row in rows),
                stages_ms={key:statistics.mean(row['stages_ms'].get(key,0) for row in rows) for key in keys})


def main():
    source = ROOT/'reports/phosphorosis_strict_anchor_20261106/historical_audit.json'
    frames = [f for f in json.loads(source.read_text(encoding='utf-8')) if 'details' in f]
    app = json.loads((ROOT/'config/config.json').read_text(encoding='utf-8-sig'))
    out = ROOT/'reports/phosphorosis_ncc_stage_profile_20261106'
    out.mkdir(exist_ok=True)
    engines = {}
    rows = []
    # Exercise actual synchronous image/JSON writes on the project drive.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        scratch = Path(tmp).resolve()
        assert scratch.parent == out.resolve()
        with (scratch/'events.jsonl').open('w',encoding='utf-8') as stream, patch.object(runtime_diagnostics,'_EVENT_STREAM',stream):
            for order in (frames,list(reversed(frames))):
                for frame in order:
                    roi = imread_unicode(Path(frame['path']))
                    if frame['difficulty'] not in engines:
                        rows.append(measure(engines,frame,roi,app,scratch,True))
                    rows.append(measure(engines,frame,roi,app,scratch,False))
    warm = [row for row in rows if not row['cold']]
    report = dict(scope='In-memory ROI to worker result ready, including developer diagnostics. Excludes live capture, map-opening wait and presentation.',
        radius=48,diagnostics_enabled=app['semantic_cv_development_roi_capture_enabled'],
        cold=[r for r in rows if r['cold']],warm=average(warm),
        by_difficulty={d:average([r for r in warm if r['difficulty']==d]) for d in engines},rows=rows)
    (out/'profile.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report['warm'],indent=2),flush=True)


if __name__=='__main__':
    main()
