"""Paired replay of per-template versus per-observation ROI fingerprinting."""
from contextlib import ExitStack
import hashlib
import importlib
import json
from pathlib import Path
import statistics
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from profile_phosphorosis_unconfirmed import ROOT, measure, now_ms
from src import phosphorosis_shared_cv, runtime_diagnostics
from src.phosphorosis_joint import JointMatcher, render_candidate
from src.utils import imread_unicode


def witness(engine, result, shape):
    observation = engine.last_preprocess
    masks = [observation.room, observation.corridor, observation.edges]
    images = render_candidate(result.candidates[0],shape) if result.candidates else ()
    return dict(frame_hash=result.frame_hash, reason=result.reason, warning=result.warning,
        candidates=[(c.template.key,c.score,c.scale,c.tx,c.ty,c.support_pixels) for c in result.candidates],
        bounds=observation.bounds,
        pixel_hashes=[hashlib.sha256(image.tobytes()).hexdigest() for image in [*masks,*images]],
        maps={k:{field:r[field] for field in ('best_position','best_scale','confidence',
             'top_k_candidates','debug_candidates','observation_bbox')}
             for k,r in engine.last_details['shared_results'].items()})


def run(engines, source, roi, app, scratch, policy):
    engine = engines[source['difficulty']]
    cache_type = importlib.import_module(engine.shared.localizer.__package__+'.src.observation_cache').ObservationCache
    localizer = engine.shared.localizer
    locate = localizer.localize_image
    fingerprint = cache_type.fingerprint
    match = engine.match
    counts = dict(roi_sha=0, per_template_hash=0)
    keys = []
    results = []
    sha_ms = 0

    def count_sha(data):
        nonlocal sha_ms
        start = now_ms()
        sha = hashlib.sha256(data)
        sha_ms += now_ms()-start
        counts['roi_sha'] += 1
        return sha

    def count_fingerprint(*args):
        counts['per_template_hash'] += 1
        return fingerprint(*args)

    def dispatch(*args, **kwargs):
        keys.append(kwargs['observation_frame_key'])
        if policy=='before':
            # Exercise the original content+config fingerprint inside localize_image.
            kwargs.pop('observation_frame_key')
        return locate(*args,**kwargs)

    def collect(*args, **kwargs):
        result = match(*args,**kwargs)
        results.append(result)
        return result

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(phosphorosis_shared_cv,'hashlib',SimpleNamespace(sha256=count_sha)))
        hooks.enter_context(patch.object(cache_type,'fingerprint',staticmethod(count_fingerprint)))
        hooks.enter_context(patch.object(localizer,'localize_image',dispatch))
        hooks.enter_context(patch.object(engine,'match',collect))
        row = measure(engines,source,roi,app,scratch,cold=False)
    assert counts['roi_sha']==1 and all(k is keys[0] for k in keys)
    assert counts['per_template_hash']==(row['maps'] if policy=='before' else 0)
    assert row['cache']==dict(hits=row['maps']-1,misses=1)
    row.update(policy=policy,counts=counts,roi_sha_ms=sha_ms)
    return row,witness(engine,results[0],roi.shape)


def main():
    app = json.loads((ROOT/'config/config.json').read_text(encoding='utf-8-sig'))
    source = ROOT/'reports/phosphorosis_strict_anchor_20261106/historical_audit.json'
    frames = [f for f in json.loads(source.read_text(encoding='utf-8')) if 'details' in f]
    out = ROOT/'reports/phosphorosis_frame_fingerprint_20261106'
    out.mkdir(exist_ok=True)
    rows = []
    engines = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        scratch = Path(tmp).resolve()
        assert scratch.parent==out.resolve()
        with (scratch/'events.jsonl').open('w',encoding='utf-8') as stream, patch.object(runtime_diagnostics,'_EVENT_STREAM',stream):
            for i,frame in enumerate(frames):
                roi = imread_unicode(Path(frame['path']))
                if frame['difficulty'] not in engines:
                    measure(engines,frame,roi,app,scratch,cold=True)
                order = ['before','after'] if i%2==0 else ['after','before']
                reference = None
                for policy in order + order[::-1]:
                    row,output = run(engines,frame,roi,app,scratch,policy)
                    if reference is None:
                        reference = output
                    else:
                        assert output==reference, (frame['name'],policy,'candidate or image difference')
                    rows.append(row)
                print(i+1,frame['name'],'exact',flush=True)
    summary = {}
    for policy in ('before','after'):
        subset = [row for row in rows if row['policy']==policy]
        summary[policy] = dict(replays=len(subset),
            total_ms=statistics.mean(row['total_ms'] for row in subset),
            match_ms=statistics.mean(row['match_ms'] for row in subset),
            roi_sha_ms=statistics.mean(row['roi_sha_ms'] for row in subset),
            per_template_hash_ms=statistics.mean(row['stages_ms'].get('cache_hash',0) for row in subset),
            per_template_hash_calls=sum(row['counts']['per_template_hash'] for row in subset))
    report = dict(radius=48,frames=len(frames),map_comparisons_per_pass=sum(
        14 if f['difficulty']=='difficulty' else 15 for f in frames),exact_parity=True,summary=summary,rows=rows)
    (out/'paired_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
