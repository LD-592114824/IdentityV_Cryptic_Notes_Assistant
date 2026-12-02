"""Compare the same 23 archived G observations across two development revisions."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import tempfile
from unittest.mock import patch

import numpy as np

from profile_phosphorosis_unconfirmed import ROOT, measure, runtime_diagnostics
from src.phosphorosis_joint import JointMatcher, render_candidate
from src.utils import imread_unicode


def pixels(image):
    return [list(image.shape), image.dtype.str, hashlib.sha256(image.tobytes()).hexdigest()]


def check_frame(frame, roi, engines, app, scratch):
    engine = engines[frame['difficulty']]
    localize = engine.shared.localizer.localize_image
    masks = {}
    match = engine.match
    results = []

    def record(*args, **kwargs):
        callback = kwargs['observation_callback']

        def observe(seg, bounds):
            masks[args[2]] = [list(bounds), {k: pixels(v) for k, v in vars(seg).items()
                                             if isinstance(v, np.ndarray)}]
            callback(seg, bounds)

        return localize(*args, **{**kwargs, 'observation_callback': observe})

    def collect(*args, **kwargs):
        result = match(*args, **kwargs)
        results.append(result)
        return result

    # Pixel hashing and rendering each alternate candidate run outside timed trials.
    with patch.object(engine.shared.localizer, 'localize_image', record), patch.object(engine, 'match', collect):
        measure(engines, frame, roi, app, scratch, False)
    result = results[0]
    reports = engine.last_details['shared_results']
    candidates = []
    for c in result.candidates:
        candidates.append(dict(key=c.template.key, score=c.score, transform=[c.scale, c.tx, c.ty],
                               support=c.support_pixels, display=[pixels(v) for v in render_candidate(c, roi.shape)]))
    return dict(hash=result.frame_hash, reason=result.reason, warning=result.warning, ranked=candidates,
                masks=masks, windows=engine.last_details['entrance_anchor']['windows'],
                matches={k: {field: v[field] for field in ('confidence', 'best_position', 'best_scale',
                         'observation_bbox', 'top_k_candidates', 'debug_candidates')} for k, v in reports.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args()
    source = ROOT/'reports/phosphorosis_strict_anchor_20261106/historical_audit.json'
    frames = [f for f in json.loads(source.read_text(encoding='utf8')) if 'details' in f]
    app = json.loads((ROOT/'config/config.json').read_text(encoding='utf-8-sig'))
    images = {f['name']: imread_unicode(Path(f['path'])) for f in frames}
    engines = {}
    rows = []
    facts = {}
    with tempfile.TemporaryDirectory(dir=ROOT/'reports') as tmp:
        scratch = Path(tmp)
        with (scratch/'events.jsonl').open('w', encoding='utf8') as stream, patch.object(runtime_diagnostics, '_EVENT_STREAM', stream):
            for f in frames:
                if f['difficulty'] not in engines:
                    engines[f['difficulty']] = JointMatcher(ROOT, f['difficulty'], app=app)
                    measure(engines, f, images[f['name']], app, scratch, False)
            for order in (frames, list(reversed(frames))):
                for f in order:
                    rows.append(measure(engines, f, images[f['name']], app, scratch, False))
            for f in frames:
                facts[f['name']] = check_frame(f, images[f['name']], engines, app, scratch)
    summary = {}
    for d in ('overall', *engines):
        group = [row for row in rows if d == 'overall' or row['difficulty'] == d]
        summary[d] = {k: mean(row[k] for row in group) for k in ('total_ms', 'match_ms')}
        summary[d]['render_ms'] = mean(row['stages_ms'].get('render', 0) for row in group)
    report = dict(summary=summary, rows=rows, facts=facts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False), encoding='utf8')
    if args.baseline:
        before = json.loads(args.baseline.read_text(encoding='utf8'))['facts']
        assert before.keys() == facts.keys()
        # Compare serialized records on both sides (matches can contain tuples).
        for name, value in json.loads(args.output.read_text(encoding='utf8'))['facts'].items():
            for key in value:
                assert value[key] == before[name][key], (name, key)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
