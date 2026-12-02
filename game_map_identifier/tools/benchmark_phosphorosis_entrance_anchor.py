"""End-to-end real ROI replay; includes CPU tiled YOLO and fallback cost."""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib.util
import json
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.phosphorosis_joint import JointMatcher
from src.phosphorosis_floor import read_floor_tabs
from src.utils import imread_unicode

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    out=ROOT/'reports/phosphorosis_strict_anchor_20261106/performance'
    out.mkdir(parents=True,exist_ok=True)
    app=json.loads((ROOT/'config/config.json').read_text(encoding='utf-8-sig'))
    engines={label:JointMatcher(ROOT,'nightmare',app={**app,'phosphorosis_entrance_anchor_enabled':enabled})
             for label,enabled in [('global',False),('entrance',True)]}
    # Read-only offline baseline. Production no longer has a global-search
    # switch for unconfirmed game frames; never compare strict mode to itself.
    spec=importlib.util.spec_from_file_location('src._offline_global_baseline',
        ROOT/'backups/phosphorosis_strict_anchor_20261106/phosphorosis_shared_cv.py')
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    engines['global'].shared=module.SharedCVMatcher(ROOT,{**app,'phosphorosis_entrance_anchor_enabled':False})
    rows=[]
    for name,floor in [('nightmare12_b1',-1),('nightmare12_b2',-2),('wide_entry_b1',-1),('entrance_unknown_b1',-1)]:
        image=imread_unicode(ROOT/f'tests/fixtures/phosphorosis_observations/{name}.png')
        x,y,w,h=read_floor_tabs(image).excluded_rect
        image[y:y+h,x:x+w]=0
        for run in range(args.repeats+1):
            # Alternate order to avoid always granting one path the warm CPU.
            for label in (list(engines) if run%2==0 else list(reversed(engines))):
                engine=engines[label];started=time.perf_counter()
                result=engine.match(image,floor_hint=floor,game_view=True)
                elapsed=(time.perf_counter()-started)*1000
                obs=engine.last_preprocess
                row=dict(case=name,path=label,run=run,elapsed_ms=elapsed,reason=result.reason,
                    poses=[(c.template.key,c.score,c.scale,c.tx,c.ty) for c in result.candidates],
                    bounds=list(obs.bounds) if obs else None,mask_hashes={k:hashlib.sha256(getattr(obs,k).tobytes()).hexdigest()
                        for k in ('room','corridor','edges')} if obs else {}, details=copy.deepcopy(engine.last_details))
                rows.append(row)
                print(json.dumps(dict(case=name,path=label,run=run,ms=round(elapsed),
                    best=row['poses'][:1],reason=result.reason,anchor={k:v for k,v in row['details']['entrance_anchor'].items()
                    if k not in ('windows','detections')}),ensure_ascii=False),flush=True)
        (out/'replay.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    summary={name:{label:statistics.median(r['elapsed_ms'] for r in rows
        if r['case']==name and r['path']==label and r['run']>0) for label in engines}
        for name in sorted({r['case'] for r in rows})}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
