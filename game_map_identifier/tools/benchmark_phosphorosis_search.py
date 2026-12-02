"""Same-input whole-catalog speed and result parity benchmark (no live input)."""
from pathlib import Path
import argparse
import hashlib
import json
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.phosphorosis_joint import JointMatcher
from src.phosphorosis_floor import read_floor_tabs
from src.utils import imread_unicode

parser=argparse.ArgumentParser()
parser.add_argument('label')
parser.add_argument('--disable-reuse',action='store_true')
parser.add_argument('--repeats',type=int,default=3)
args=parser.parse_args()
app=json.loads((ROOT/'config/config.json').read_text(encoding='utf-8-sig'))
app['phosphorosis_reuse_observation']=not args.disable_reuse
engine=JointMatcher(ROOT,'nightmare',app=app)
counts={'segment_map':0,'build_edge_only_icon_ignore_mask':0,'fast_player_marker_ignore_mask':0}
for name in counts:
    fn=getattr(engine.shared.localizer,name)
    def wrap(*a,_fn=fn,_name=name,**kw):
        counts[_name]+=1
        return _fn(*a,**kw)
    setattr(engine.shared.localizer,name,wrap)
rows=[]
for name,floor in [('nightmare12_b1',-1),('nightmare12_b2',-2)]:
    image=imread_unicode(ROOT/f'tests/fixtures/phosphorosis_observations/{name}.png')
    x,y,w,h=read_floor_tabs(image).excluded_rect
    image[y:y+h,x:x+w]=0
    for run in range(args.repeats+1):
        for k in counts:counts[k]=0
        started=time.perf_counter()
        result=engine.match(image,floor_hint=floor,game_view=True)
        elapsed=(time.perf_counter()-started)*1000
        details=engine.last_details
        reports=details.get('shared_results',{})
        timings={k:sum(v['timings'].get(k,0) for v in reports.values())
                 for k in ('segmentation_ms','icon_ignore_masks_ms','edge_icon_local_expansion_ms',
                           'lightweight_roi_pre_crop_ms','sparse_room_corridor_ms','scale_search_ms',
                           'parallel_preprocess_wall_ms')}
        snapshot={k:{f:v.get(f) for f in ('best_position','best_scale','confidence','top_k_candidates','observation_bbox')}
                  for k,v in reports.items()}
        obs=engine.last_preprocess
        row=dict(case=name,run=run,cold=run==0,elapsed_ms=elapsed,reason=result.reason,
                 candidate_ids=[c.template.map_id for c in result.candidates],
                 poses=[(c.template.key,c.score,c.scale,c.tx,c.ty) for c in result.candidates],
                 results=snapshot,call_counts=dict(counts),timings_sum_ms=timings,
                 mask_hashes={k:hashlib.sha256(getattr(obs,k).tobytes()).hexdigest() for k in ('room','corridor','edges')},
                 bounds=list(obs.bounds))
        rows.append(row)
        print(json.dumps({k:row[k] for k in ('case','run','elapsed_ms','call_counts','timings_sum_ms')}),flush=True)
out=ROOT/'reports/phosphorosis_search_speed_20261106'
out.mkdir(parents=True,exist_ok=True)
(out/(args.label+'.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({name:statistics.median(r['elapsed_ms'] for r in rows if r['case']==name and not r['cold'])
                  for name in {r['case'] for r in rows}}),flush=True)
