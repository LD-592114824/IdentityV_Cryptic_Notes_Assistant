"""Replay reviewed ROI through installed caches, real overlay and marker rendering."""
from pathlib import Path
from types import SimpleNamespace
import sys,json,copy
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT.parent)]
from src.config import load_project_config
from src.gui import GameMapIdentifierGUI
from src.recognition_profiles import NIGHTMARE_PROFILE
from src.ui_adapter.settings_adapter import SettingsAdapter
from src.utils import imread_unicode,imwrite_unicode
from game_map_localizer.localize_frame import localize_image
from game_map_localizer.src.template_preprocessor import load_processed_template
from tools.install_nightmare_20261108 import read,write,sha

LOCAL=ROOT.parent/'game_map_localizer'
OLD=Path('D:/IVH/offline_runs/nightmare_fixed149_roi_20261108_211630')
RUN=Path((ROOT/'reports/misfortune_new_templates_20261108/install_run_path.txt').read_text(encoding='utf-8'))
OUT=RUN/'verification';OUT.mkdir(exist_ok=True)
project=load_project_config(root_dir=ROOT)

def harness():
    h=object.__new__(GameMapIdentifierGUI);h.tk=SimpleNamespace();h.project_config=copy.deepcopy(project);h.recognition_profile=NIGHTMARE_PROFILE
    for name in ('image','route_crop','affine','piecewise_route'):setattr(h,'_semantic_cv_'+name+'_cache',{})
    h._active_route_overlay_request_id=1;h._cancelled_route_overlay_request_id=0;h._side_door_structure_confirmed=False
    h._reset_route_overlay_for_route_version_change=lambda:None;h._render_main_window_controls=lambda:None;h.status_var=SimpleNamespace(set=lambda value:None)
    h.project_config.app['semantic_cv_save_overlay_debug_image']=False
    shown=[];h.route_overlay=SimpleNamespace(show_image=lambda im,roi,**kw:shown.append((im.copy(),roi)),hide=lambda:None)
    adapter=SettingsAdapter(h);adapter._persist=lambda changes:h.project_config.app.update(changes)
    return h,adapter,shown

def main():
    manifest=read(RUN/'manifest.json')
    assert all(sha(r['target'])==r['sha256'] for r in manifest)
    rows=read(OLD/'results.json')
    chosen=[r for r in rows if r['map_id']=='nightmare_10_1st' or
            (r['map_id'] in ('nightmare_01_b1','nightmare_16_b1','nightmare_17_b1','nightmare_05_b1') and r['rank']==1)]
    results=[];visual=[]
    for r in chosen:
        mid=r['map_id'];sample=Path(r['sample']);cfg=read(sample/'config_runtime.json')
        cfg.update(fixed_scale=1.490,per_layout_scale_path='',adaptive_scale_refine_enabled=False,
            adaptive_scale_wide_fallback_enabled=False,temporal_alignment_enabled=False,pre_match_search_windows_enabled=False,
            enable_particle_filter=False,save_debug_images=False,save_full_debug_images=False,output_dir=str(OUT),output_dir_direct=True,
            processed_template_dir=str(LOCAL/'templates_processed'),map_roi=None,top_k=8,candidate_pool_size=48,candidate_border_padding=256)
        for k in list(cfg):
            if k.startswith(('allowed_player','roi_to_template_affine')):cfg.pop(k,None)
        target=(mid in ('nightmare_01_b1','nightmare_10_1st') and r['rank'] in (0,1))
        roi=imread_unicode(sample/'input_roi.png');h,adapter,shown=harness();h._last_alignment_map_screen_roi=(0,0,roi.shape[1],roi.shape[0])
        phases=[]
        def progress(result):
            # The persistent worker transports callbacks as JSON; emulate that
            # boundary so tuples become the lists expected by the GUI.
            result=json.loads(json.dumps(result))
            phases.append(result.get('result_phase'))
            if target and result.get('result_phase')=='aligned':
                assert h._show_semantic_cv_route_overlay(map_id=mid,result_data=result,
                    processed_dir=LOCAL/'templates_processed',output_path=OUT/'unused.png')
        result=localize_image(str(LOCAL/'config.yaml'),str(sample/'input_roi.png'),mid,config_data=cfg,
            image_data=roi,template_data=load_processed_template(LOCAL/'templates_processed',mid),
            progress_callback=progress,write_result=False,emit_console=False,detect_players=target)
        result=json.loads(json.dumps(result))
        before=r['result']
        for key in ('best_position','observation_bbox','best_scale'):
            np.testing.assert_allclose(result[key],before[key],atol=1e-6,rtol=0)
        np.testing.assert_allclose([x['score'] for x in result['top_k_candidates']],
                                  [x['score'] for x in before['top_k_candidates']],atol=1e-6,rtol=0)
        record=dict(map_id=mid,sample=str(sample),best_scale=result['best_scale'],position=result['best_position'],
            position_and_scores_unchanged=True,players=result['players'],phases=phases)
        write(OUT/f'{mid}_{r["rank"]}_result.json',result);results.append(record)
        if target:
            assert 'aligned' in phases and shown
            timing=result['timings'];assert timing['player_detection_started_after_alignment_ms']>=timing['alignment_before_player_detection_ms']
            panels=[]
            for version,variant in [('lianghapi','fast'),('zhanshi','fast'),('zhanshi','full_coffin')]:
                adapter.save_route(dict(nightmare_route_map_version=version,nightmare_zhanshi_route_variant=variant))
                assert h._show_semantic_cv_route_overlay(map_id=mid,result_data=result,processed_dir=LOCAL/'templates_processed',output_path=OUT/'unused.png')
                image,box=shown[-1];x,y,w,ht=box;full=np.zeros_like(roi)
                full[y:y+ht,x:x+w]=cv2.cvtColor(image,cv2.COLOR_RGB2BGR)
                blend=roi.copy();mask=full.max(axis=2)>16
                blend[mask]=cv2.addWeighted(roi,.55,full,.45,0)[mask]
                sheet,title=h._render_semantic_cv_route_map(map_id=mid,floor_suffix=mid.rsplit('_',1)[1],
                    result_data=result,processed_dir=LOCAL/'templates_processed',filtered_players={},output_path=None)
                rendered_players=h._semantic_cv_players(result)
                assert rendered_players, 'Expected real player detection for visual check'
                for pid,p,color in rendered_players:
                    m=np.asarray(h._nightmare_route_affine_record(mid)['matrix'])
                    q=h._map_clean_template_point_to_route(p,map_id=mid,locate_size=tuple(h._nightmare_route_affine_record(mid)['template_size']),route_size=sheet.shape[1::-1])
                    np.testing.assert_allclose(q,np.r_[p,1]@m.T,atol=.001,rtol=0)
                entry=h._nightmare_route_affine_record(mid);x,y,w,ht=entry['single_floor_crop_rect']
                cropped=sheet[y:y+ht,x:x+w]
                name=f'{mid}_{r["rank"]}_{version}_{variant}'
                imwrite_unicode(OUT/(name+'_overlay.png'),blend)
                imwrite_unicode(OUT/(name+'_players.png'),cropped)
                panels.append((version+' '+variant,blend,cropped))
            board=Image.new('RGB',(1800,1240),'#17212d');draw=ImageDraw.Draw(board)
            font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
            draw.text((15,10),mid+' · 开发端实际虚像与小抄玩家色标 · Scale 1.490',font=font,fill='white')
            for j,(label,blend,crop) in enumerate(panels):
                draw.text((600*j+12,55),label,font=font,fill='#b8dacc')
                for y,img in [(90,blend),(680,crop)]:
                    pic=Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB));pic.thumbnail((590,545));board.paste(pic,(600*j+(600-pic.width)//2,y))
            filename=f'{mid}_{r["rank"]}_versions.jpg';board.save(OUT/filename,quality=94);visual.append(filename)
        print('VERIFIED',mid,r['rank'],len(result['players']),flush=True)
    write(OUT/'runtime_replay.json',results)
    (OUT/'验收.html').write_text('<meta charset="utf-8"><title>开发端新底图接入验收</title><style>body{background:#17212d;color:white;font:16px Microsoft YaHei;margin:25px}img{max-width:100%}</style><h1>开发端新底图接入验收</h1><p>上排为实际虚像渲染与原ROI混合，下排为实际小抄玩家色标。三列依次为凉哈皮、展十速刷、展十全棺。玩家检测在 aligned 虚像提交后执行。用户端未修改。</p>'+''.join(f'<img src="{n}">' for n in visual),encoding='utf-8')
    print('VERIFICATION COMPLETE',OUT,flush=True)

if __name__=='__main__':main()
