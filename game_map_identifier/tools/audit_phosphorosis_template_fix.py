"""Replay the three reported difficulty ROIs; optional search-border experiment."""
from pathlib import Path
import argparse,json,importlib,sys
from unittest.mock import patch
import cv2,numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.phosphorosis_joint import JointMatcher,render_candidate
from src.utils import imread_unicode,imwrite_unicode
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--border-padding', type=int, help='Offline override only; does not write application config')
args=parser.parse_args()
prefix='' if args.border_padding is None else f'offline_padding{args.border_padding}_'
r=ROOT;o=r/'reports/phosphorosis_template_fix_20261107';o.mkdir(exist_ok=True)
e=JointMatcher(r,'difficulty')
if args.border_padding is not None:e.shared.config['candidate_border_padding']=args.border_padding
mm=importlib.import_module(e.shared.localizer.__package__+'.src.masked_matcher');fn=mm._candidate_seed_response;records={}
def capture(t,obs,s,**kw):
 result=fn(t,obs,s,**kw)
 if t.map_id.endswith('/10/b1'):records.update(responses=result[1],template=t,obs=obs,scale=s,windows=kw['response_windows'])
 return result
rows=[]
for d in sorted((r/'assets/debug/semantic_cv_location/phosphorosis').glob('20261107_2113*')):
 meta=json.loads((d/'result.json').read_text(encoding='utf8'));im=imread_unicode(d/'input_roi.png');x,y,w,h=meta['floor_detection']['excluded_rect'];im[y:y+h,x:x+w]=0
 with patch.object(mm,'_candidate_seed_response',capture): result=e.match(im,floor_hint=-1,canvas_scale=meta['canvas_scale'],game_view=True)
 b=result.candidates[0];rp=e.last_details['selected_localization'];pad=rp.get('anchor_search_boundary',{}).get('effective_padding_px',e.shared.config['candidate_border_padding']);best=rp['best_position'];win=e.last_details['entrance_anchor']['windows'][b.template.key];pred=win['predicted_top_left'];response=records['responses']
 def scores(point):
  x,y=round(point[0])+pad,round(point[1])+pad
  if not any(x0<=x<=x1 and y0<=y<=y1 for x0,y0,x1,y1 in records['windows']):return None
  return {k:mm._score_at_response(response[k],x,y) for k in ('room','corridor','edge')}
 row=dict(sample=d.name,best=b.template.map_id,ranking=[(c.template.map_id,c.score) for c in result.candidates],pose=[b.scale,b.tx,b.ty],best_position=best,anchor_position=pred,scores_at_best=scores(best),scores_at_anchor=scores(pred),radius=win['radius_px'],no_fallback=not e.last_details['entrance_anchor']['fallback'],roi_masks_equal={k:np.array_equal(getattr(e.last_preprocess,k),cv2.imdecode(np.fromfile(d/(f+'.png'),np.uint8),0)) for k,f in [('room','room_mask'),('corridor','corridor_mask'),('edges','edge_mask')]},crop=list(e.last_preprocess.bounds),original_crop=meta['preprocess']['match_bounds'])
 if d.name.startswith('20261107_211337'):
  overlay=render_candidate(b,im.shape)[1];active=np.any(overlay!=0,axis=2);blend=im.copy();blend[active]=cv2.addWeighted(im,.5,overlay,.5,0)[active];imwrite_unicode(o/(prefix+'aligned_roi.png'),blend);imwrite_unicode(o/(prefix+'overlay.png'),overlay)
  # Display exactly the returned physical-ROI pose, no extra refinement.
  tx,ty=b.prepared.crop_offset;temp=b.prepared.edge_mask
  tm=b.matrix.copy();tm[:,2]+=np.array([tx,ty])*b.scale
  warped=cv2.warpAffine(temp,tm,(im.shape[1],im.shape[0]),flags=cv2.INTER_NEAREST)
  game=np.zeros(im.shape[:2],np.uint8);xx,yy,ww,hh=e.last_preprocess.bounds;game[yy:yy+hh,xx:xx+ww]=e.last_preprocess.edges
  color=(im*.4).astype('uint8');color[warped>0]=(220,80,220);color[game>0]=(255,255,0)
  imwrite_unicode(o/(prefix+'edge_detail.png'),color[yy:yy+hh,xx:xx+ww]);imwrite_unicode(o/(prefix+'alignment_detail.png'),blend[yy:yy+hh,xx:xx+ww])
  # Raw reference crop near the matching visible room.
  ref=imread_unicode(b.template.path);imwrite_unicode(o/'template10.png',ref)
 assert all(row['roi_masks_equal'].values()) and row['crop']==row['original_crop']
 assert row['radius']==48 and row['no_fallback'] and abs(b.scale-1/1.49)<1e-7
 rows.append(row);print(json.dumps(row),flush=True)
(o/(prefix+'replay.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
