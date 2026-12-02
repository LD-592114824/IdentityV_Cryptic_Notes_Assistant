"""Paired warm replays of the same entrance detection and local matching pipeline."""
import json
import math
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import phosphorosis_shared_cv as shared
from src.phosphorosis_floor import read_floor_tabs
from src.phosphorosis_joint import JointMatcher
from src.utils import imread_unicode


def measure(engine, image, radius):
    with patch.object(shared, 'ENTRANCE_SEARCH_RADIUS_PX', radius):
        start = time.perf_counter()
        observation = engine.match(image, floor_hint=-1, game_view=True)
        elapsed = (time.perf_counter() - start) * 1000
    details = engine.last_details
    anchor = details['entrance_anchor']
    reports = details['shared_results']
    assert anchor['used'] and not anchor['fallback']
    assert len(anchor['windows']) == len(reports) == (14 if engine.catalog.floors[0].difficulty == 'difficulty' else 15)
    assert all(window['radius_px'] == radius for window in anchor['windows'].values())
    return dict(elapsed_ms=elapsed, yolo_ms=anchor['detector_ms'],
                cv_ms=sum(report['timings']['temporal_search_total_ms'] for report in reports.values()),
                candidates=[dict(map=c.template.map_id, score=c.score, tx=c.tx, ty=c.ty) for c in observation.candidates],
                warning=observation.warning, reason=observation.reason)


def summarize(records):
    timing = {}
    comparisons = []
    for radius in (48,20):
        timing[radius] = {metric:statistics.mean(
            statistics.mean(run[metric] for run in frame['runs'][radius]) for frame in records
        ) for metric in ('elapsed_ms','cv_ms','yolo_ms')}
    for frame in records:
        before,after = (frame['runs'][radius][0]['candidates'] for radius in (48,20))
        best_before = before[0] if before else None
        best_after = after[0] if after else None
        same_map = best_before and best_after and best_before['map']==best_after['map']
        comparisons.append(dict(name=frame['name'], before=best_before, after=best_after,
            candidates_before=len(before),candidates_after=len(after),
            placement_delta_roi_px=math.hypot(best_before['tx']-best_after['tx'],
                best_before['ty']-best_after['ty']) if same_map else None))
    return dict(mean_ms=timing, comparisons=comparisons)


def main():
    source = ROOT/'reports/phosphorosis_strict_anchor_20261106/historical_audit.json'
    output = ROOT/'reports/phosphorosis_anchor_radius_20261106'
    output.mkdir(exist_ok=True)
    engines = {}
    records = []
    for frame in json.loads(source.read_text(encoding='utf-8')):
        if 'details' not in frame:
            continue
        difficulty = frame['difficulty']
        image = imread_unicode(Path(frame['path']))
        tabs = read_floor_tabs(image)
        assert tabs.game_floor == -1
        x,y,w,h = tabs.excluded_rect
        image[y:y+h,x:x+w] = 0
        if difficulty not in engines:
            engine = engines[difficulty] = JointMatcher(ROOT, difficulty)
            for radius in (48,20):
                measure(engine,image,radius)
        engine = engines[difficulty]
        order = [48,20] if len(records)%2==0 else [20,48]
        runs = {radius:[] for radius in order}
        for radius in order + order[::-1]:
            runs[radius].append(measure(engine,image,radius))
        records.append(dict(name=frame['name'], difficulty=difficulty, runs=runs))
        (output/'paired_replays.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
        print(len(records),frame['name'],{radius:round(statistics.mean(r['elapsed_ms'] for r in tests)) for radius,tests in runs.items()},flush=True)
    (output/'summary.json').write_text(json.dumps(summarize(records),ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
