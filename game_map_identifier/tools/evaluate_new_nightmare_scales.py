"""Offline batch assessment of the November clean-template export; no writes to runtime."""
from pathlib import Path
from types import SimpleNamespace
import sys,json,contextlib,io,time,csv
from datetime import datetime
import numpy as np

SKILL=Path('C:/Users/LD/.codex/skills/nightmare-scale-inference/scripts')
sys.path.insert(0,str(SKILL))
import scale_workflow as sw

ROOT=Path(__file__).resolve().parents[1]
DEST=Path('C:/Users/LD/Desktop/厄运之女/噩梦重建成果')
LIB=Path('D:/IVH/knowledge_bases/nightmare_scale/library.json')

def main():
    run=Path('D:/IVH/offline_runs')/('nightmare_scale_inference_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    run.mkdir(parents=True)
    mapping=sw.load(DEST/'编号对应表.json');lib=sw.load(LIB)
    ctx=sw.context(ROOT);sw.check_library(lib,ctx)
    hashes={str(p):sw.digest(p) for p in [ctx['base'],ctx['confirmed'],LIB]}
    entries={e['map_id']:e for e in lib['entries']}
    rows=[]
    (ROOT/'reports/misfortune_new_templates_20261108/scale_run_path.txt').write_text(str(run),encoding='utf-8')
    for record in mapping:
        status=record['status'];number=record['program_id']
        if status=='unmatched_historical':
            floors=[dict(source=str(Path(record['output'])/f'floor-{i}.png'),floor=f) for i,f in enumerate(('b1','1st','2nd'),1)]
            key='unmatched_20260924_23';placeholder='99'
        else:
            floors=record['floors'];key=number if status=='main' else number+'_'+record['date'];placeholder=number
        for f in floors:
            mid=f"nightmare_{placeholder}_{f['floor']}";out=run/key/f['floor']
            source=Path(record['output'])/Path(f['source']).name
            args=SimpleNamespace(project_root=ROOT,localizer_root=None,library=LIB,map_id=mid,
                template=source,output_dir=out,corridor_width=None,roi=None,pairs=None)
            start=time.perf_counter()
            try:
                with contextlib.redirect_stdout(io.StringIO()):sw.predict(args)
                pred=sw.load(out/'prediction.json')
                row=dict(key=key,program_id=number,floor=f['floor'],source_status=status,
                    template=str(source),prediction_dir=str(out),prediction=pred)
                if status=='unmatched_historical':
                    row['note']='99 is only a tool invocation placeholder, not a program-number assignment.'
                # Read the same-map old scale ONLY AFTER prediction, as a separate
                # registration-based comparison, never to select the room candidate.
                entry=entries.get(mid)
                if entry and 'new_to_old' in f:
                    assert sw.digest(f['old'])==entry['template_sha256']
                    a=np.asarray(f['new_to_old'])[:,:2];singular=np.linalg.svd(a,compute_uv=False)
                    ratio=float(np.mean(singular));transfer=entry['scale']/ratio
                    row['registration_crosscheck']=dict(old_scale=entry['scale'],new_to_old_ratio=ratio,
                        transferred_scale=transfer,axis_scales=(entry['scale']/singular).tolist(),
                        anisotropy=float(singular.max()/singular.min()-1),iou=f['quality']['iou'],
                        reference_eligible=entry['eligible_for_matching'],reference_issues=entry['issues'],
                        old_scale_provenance=entry['record'],independent_game_roi_validation=False,
                        relative_difference=abs(transfer/pred['scale_roi_to_template']-1) if pred['scale_roi_to_template'] else None)
                rows.append(row)
                print(key,f['floor'],pred['scale_roi_to_template'],pred['status'],round(time.perf_counter()-start,2),flush=True)
            except Exception as exc:
                rows.append(dict(key=key,program_id=number,floor=f['floor'],source_status=status,error=repr(exc)))
                print('ERROR',key,f['floor'],repr(exc),flush=True)
            sw.write(run/'batch_results.json',rows)
    assert hashes=={p:sw.digest(p) for p in hashes}
    sw.write(run/'input_hashes.json',hashes)
    print('RUN',run,flush=True)

if __name__=='__main__':main()
