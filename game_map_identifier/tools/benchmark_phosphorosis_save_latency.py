"""Replay the capture worker through publication of the overlay and HUD state."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
import tempfile
import time
from unittest.mock import patch

from threading import Event
from profile_phosphorosis_unconfirmed import ROOT, JointMatcher, read_floor_tabs, runtime_diagnostics
from src.phosphorosis_runtime import JointController
from src.phosphorosis_diagnostics import ObservationTrace
from src.utils import imread_unicode

sys.path.insert(0, str(ROOT/'tests'))
from test_phosphorosis_joint import backend


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--before', type=Path)
    parser.add_argument('--qt', action='store_true', help='Time through an offscreen Qt HUD repaint.')
    parser.add_argument('--sync-save', action='store_true', help='A/B control: write exactly the same sample before publication.')
    args = parser.parse_args()
    history = ROOT/'reports/phosphorosis_strict_anchor_20261106/historical_audit.json'
    frames = [f for f in json.loads(history.read_text(encoding='utf8')) if 'details' in f]
    rois = {f['name']: imread_unicode(Path(f['path'])) for f in frames}
    app = json.loads((ROOT/'config/config.json').read_text(encoding='utf-8-sig'))
    rows, evidence = [], {}
    hud = None
    if args.qt:
        from PySide6.QtWidgets import QApplication
        from src.presentation.qt.hud_window import HUDHost
        qt = QApplication.instance() or QApplication(['benchmark', '-platform', 'offscreen'])
        hud = HUDHost(None)
    class SynchronousTrace(ObservationTrace):
        def snapshot(self, *values, **kwargs):
            super().snapshot(*values, **kwargs)
            super().save()
        def save(self):
            pass
    with tempfile.TemporaryDirectory(dir=ROOT/'reports') as tmp:
        b = backend()
        b.project_config.app.update(app)
        b.project_config.root_dir = Path(tmp)
        joint = JointController(b)
        if hud is not None:
            b._presentation_state_hook = lambda: hud.set_state(b.cheatsheet.state)
            def receipt(observation_id):
                hud.paint_visible()
                joint.hud_displayed(observation_id)
            b._phosphorosis_display_receipt = receipt
        b._replay_alignment_game_view = True
        with (Path(tmp)/'events.jsonl').open('w', encoding='utf8') as log, patch.object(runtime_diagnostics, '_EVENT_STREAM', log), patch(
                'src.phosphorosis_diagnostics.ObservationTrace', SynchronousTrace if args.sync_save else ObservationTrace):
            for d in ('difficulty','nightmare'):
                f = next(f for f in frames if f['difficulty']==d)
                engine = JointMatcher(ROOT, d, app=app)
                joint._engines[d] = engine
                roi = rois[f['name']].copy()
                x,y,w,h = read_floor_tabs(roi).excluded_rect
                roi[y:y+h,x:x+w] = 0
                engine.match(roi, floor_hint=-1, game_view=True)
            generations = {}
            for order in (frames, reversed(frames)):
                for f in order:
                    d = f['difficulty']
                    image = rois[f['name']]
                    joint.cancel()
                    joint.difficulty = d
                    joint.catalog = joint._engines[d].catalog
                    joint.map_open = joint.busy = True
                    joint.floor_reading = read_floor_tabs(image)
                    joint.screen_roi = (830,41,image.shape[1],image.shape[0])
                    joint._cancel = Event()
                    gen = joint.session.generation
                    generations[gen] = f['name']
                    before_revision = b.cheatsheet.state.revision
                    start = time.perf_counter()
                    joint._start_worker(gen, image, joint._cancel)
                    deadline = start + 30
                    while joint.busy:
                        time.sleep(.025)
                        joint.drain()
                        assert time.perf_counter() < deadline
                    elapsed = (time.perf_counter() - start) * 1000
                    assert b.cheatsheet.state.revision > before_revision
                    if joint.session.best:
                        assert b.overlay_images
                    rows.append(dict(frame=f['name'], difficulty=d, display_ms=elapsed,
                                     preview=bool(joint.session.best)))
                    b.overlay_images.clear()
                    b.scheduled.clear()
            joint.close()
            files = list((Path(tmp)/'assets/debug/semantic_cv_location/phosphorosis').iterdir())
            assert len(files)==len(generations)
            for folder in files:
                meta = json.loads((folder/'result.json').read_text(encoding='utf8'))
                capture = json.loads((folder/'capture.json').read_text(encoding='utf8'))
                gen = meta['generation']
                assert capture['generation']==gen and gen not in evidence
                assert digest(rois[generations[gen]].tobytes())==digest(imread_unicode(folder/'input_roi.png').tobytes())
                evidence[gen] = dict(frame=generations[gen], candidates=meta['candidates'],
                    reason=meta['reason'], warning=meta['warning'], difficulty=meta['difficulty'],
                    png={p.name:digest(p.read_bytes()) for p in folder.glob('*.png')})
    summary = {}
    for key in ('overall', 'difficulty', 'nightmare','preview'):
        values=[r['display_ms'] for r in rows if key in ('overall',r['difficulty']) or key=='preview' and r['preview']]
        summary[key] = mean(values)
    if hud is not None:
        hud.close()
    report=dict(summary=summary, rows=rows, evidence=evidence, qt=args.qt, sync_save=args.sync_save)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False),encoding='utf8')
    if args.before:
        baseline=json.loads(args.before.read_text(encoding='utf8'))
        actual=json.loads(args.output.read_text(encoding='utf8'))
        assert actual['evidence']==baseline['evidence']
    print(summary,flush=True)


if __name__=='__main__':
    main()
