"""Compare the archived and current CV matcher on identical warmed-up ROI frames."""
import importlib.util
import json
import statistics
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from profile_phosphorosis_unconfirmed import ROOT, measure, runtime_diagnostics
from compare_phosphorosis_frame_fingerprints import witness
from src.phosphorosis_joint import JointMatcher
from src.utils import imread_unicode


def load_before(localizer, out):
    name = localizer.__package__ + '.src._before_cv_window_work'
    spec = importlib.util.spec_from_file_location(name, out/'masked_matcher_before.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.match_single_frame


def summarize(rows):
    return {policy:{metric:statistics.mean(row[metric] if metric in row else row['stages_ms'][metric]
        for row in rows if row['policy']==policy) for metric in
        ('total_ms','cv_search','peak_search_ms','empty_windows','reused_masks')} for policy in ('before','after')}


def main():
    out = ROOT/'reports/phosphorosis_cv_window_work_20261106'
    source = ROOT/'reports/phosphorosis_strict_anchor_20261106/historical_audit.json'
    frames = [f for f in json.loads(source.read_text(encoding='utf-8')) if 'details' in f]
    app = json.loads((ROOT/'config/config.json').read_text(encoding='utf-8-sig'))
    engines = {}
    methods = {}
    rows = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        scratch = Path(tmp).resolve()
        assert scratch.parent == out.resolve()
        with (scratch/'events.jsonl').open('w',encoding='utf-8') as stream, patch.object(runtime_diagnostics,'_EVENT_STREAM',stream):
            for i,frame in enumerate(frames):
                image = imread_unicode(Path(frame['path']))
                difficulty = frame['difficulty']
                if difficulty not in engines:
                    engine = engines[difficulty] = JointMatcher(ROOT,difficulty,app=app)
                    localizer = engine.shared.localizer
                    if not methods:
                        methods = dict(before=load_before(localizer,out),after=localizer.match_single_frame)
                    for matcher in methods.values():
                        with patch.object(localizer,'match_single_frame',matcher):
                            measure(engines,frame,image,app,scratch,False)
                engine = engines[difficulty]
                reference = None
                order = ['before','after'] if i%2==0 else ['after','before']
                for policy in order + order[::-1]:
                    results = []
                    original = engine.match
                    def collect(*args,**kwargs):
                        result = original(*args,**kwargs)
                        results.append(result)
                        return result
                    with patch.object(engine.shared.localizer,'match_single_frame',methods[policy]),patch.object(engine,'match',collect):
                        row = measure(engines,frame,image,app,scratch,False)
                    current = witness(engine,results[0],image.shape)
                    if reference is None:
                        reference = current
                    else:
                        assert reference == current, (frame['name'],policy)
                    diagnostics = [item['match_diagnostics'] for item in engine.last_details['shared_results'].values()]
                    row.update(policy=policy, empty_windows=sum(d.get('translation_empty_scales_skipped',0) for d in diagnostics),
                        reused_masks=sum(d.get('translation_observation_masks_reused',False) for d in diagnostics),
                        peak_search_ms=sum(d.get('pre_match_match_template_ms',0) for d in diagnostics))
                    rows.append(row)
                print(i+1,frame['name'],'exact',flush=True)
    report = dict(radius=48,frames=len(frames),warm_replays_per_method=len(rows)//2,exact_parity=True,
        summary=summarize(rows),by_difficulty={d:summarize([v for v in rows if v['difficulty']==d]) for d in engines},rows=rows)
    (out/'final_comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(report['summary'],report['by_difficulty'],flush=True)


if __name__=='__main__':
    main()
