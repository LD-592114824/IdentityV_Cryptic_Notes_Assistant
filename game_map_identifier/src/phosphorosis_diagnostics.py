"""Private per-observation diagnostic snapshots; only save() touches the disk."""
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import time
from uuid import uuid4

from .runtime_diagnostics import diagnostic_event
from .utils import imwrite_unicode


class ObservationTrace:
    def __init__(self, root, enabled, roi, **metadata):
        self.started = time.perf_counter()
        self.metadata = deepcopy(metadata)
        captured_at = datetime.now()
        self.metadata['captured_at'] = captured_at.isoformat(timespec='microseconds')
        observation_id = uuid4().hex
        self.metadata['observation_id'] = observation_id
        self.directory = None
        self.roi = None
        self.bounds = None
        self.masks = {}
        if enabled:
            stamp = captured_at.strftime('%Y%m%d_%H%M%S_%f')
            self.directory = Path(root)/'assets/debug/semantic_cv_location/phosphorosis'/(
                f'{stamp}_{metadata["difficulty"]}_{observation_id}')
            self.roi = roi.copy()

    def snapshot(self, engine=None, result=None, error=None):
        # Called by the matcher before it can start another G or change maps.
        if self.directory is None:
            self.payload = {}
            return
        self.payload = {**self.metadata, 'total_ms': (time.perf_counter()-self.started)*1000,
                        'error': error, 'reason': result.reason if result else None,
                        'warning': result.warning if result else None,
                        'matching_ms': result.elapsed_ms if result else None,
                        'preprocess': deepcopy(getattr(engine, 'last_details', {})),
                        'candidates': [dict(map_id=c.template.map_id, floor=c.template.game_floor,
                                            score=c.score, rendering_scale=c.scale, tx=c.tx, ty=c.ty)
                                       for c in result.candidates] if result else []}
        observation = getattr(engine, 'last_preprocess', None)
        if self.directory is not None and observation is not None:
            self.bounds = tuple(observation.bounds)
            for name, field in (('room', 'room'), ('corridor', 'corridor'), ('edge', 'edges'),
                                ('strong_corridor', 'strong_corridor'), ('weak_corridor', 'weak_corridor')):
                mask = getattr(observation, field, None)
                if mask is not None:
                    self.masks[name] = mask.copy()

    def _write(self):
        # Readers see the final directory only after all PNGs and both JSONs exist.
        pending = self.directory.parent.parent/'.phosphorosis_pending'/self.directory.name
        pending.mkdir(parents=True, exist_ok=True)
        self.directory.parent.mkdir(parents=True, exist_ok=True)

        def png(name, image):
            if not imwrite_unicode(pending/(name+'.png'), image):
                raise OSError(f'PNG encoding failed: {name}')

        png('input_roi', self.roi)
        if self.bounds is not None:
            x, y, w, h = self.bounds
            cropped = self.roi[y:y+h, x:x+w]
            masked = cropped.copy()
            masked[(self.masks['room'] | self.masks['corridor']) == 0] = 0
            png('cropped_roi', cropped)
            png('masked_roi', masked)
            for name, mask in self.masks.items():
                png(name+'_mask', mask)
        for name, data in (('capture', self.metadata), ('result', self.payload)):
            (pending/(name+'.json')).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
        pending.rename(self.directory)

    def save(self):
        if self.directory is None:
            return
        diagnostic_event('phosphorosis_observation_started', **self.metadata)
        if self.directory is not None:
            for attempt in range(2):
                try:
                    self._write()
                    break
                except OSError as exc:
                    if attempt == 1:
                        diagnostic_event('phosphorosis_diagnostic_save_failed', path=str(self.directory),
                                         **self.metadata, error=str(exc))
                except Exception as exc:
                    diagnostic_event('phosphorosis_diagnostic_save_failed', path=str(self.directory),
                                     **self.metadata, error=str(exc))
                    break
        diagnostic_event('phosphorosis_observation_finished', path=str(self.directory) if self.directory else None,
                         **self.payload)

    def finish(self, engine=None, result=None, error=None):
        """Synchronous entry point for standalone offline replay tools."""
        self.snapshot(engine, result, error)
        self.save()
