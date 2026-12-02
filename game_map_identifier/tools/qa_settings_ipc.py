"""Real backend/process regression with isolated config and Scale files.

Confirmation uses a controlled MatchSummary and the installed template images;
this checks callback wiring, not CNN accuracy or game capture.
"""
from __future__ import annotations
from dataclasses import replace
import json
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def client(connection):
    state=hud=None
    def wait(predicate,timeout=15):
        nonlocal state,hud
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if connection.poll(.05):
                kind,payload=connection.recv()
                if kind=='state':state=payload
                if kind=='hud_state':hud=payload
                if predicate(kind,payload):return payload
        raise TimeoutError('IPC response timed out')
    def request(number,action,payload):
        connection.send(('settings_request',(number,action,payload)))
        result=wait(lambda kind,p:kind=='settings_result' and p['request_id']==number)
        assert result['ok'],result
        return result['data']
    try:
        wait(lambda kind,p:kind=='hud_state' and p.visible and len(p.actions)>=2)
        result=request(1,'snapshot',{'profile':'nightmare'})
        hotkeys=result['settings']['hotkeys'];hotkeys['recognize']='key:65:A'
        result=request(2,'hotkeys',{'profile':'nightmare','hotkeys':hotkeys})
        assert result['settings']['hotkeys']['recognize']=='key:65:A'
        result=request(3,'map_key',{'profile':'nightmare','binding':'key:77:M'})
        assert result['settings']['map_binding']=='key:77:M'
        result=request(4,'route',{'profile':'nightmare','changes':{'nightmare_route_map_version':'lianghapi'}})
        assert result['settings']['route']['nightmare_route_map_version']=='lianghapi'
        result=request(5,'save_scale',{'profile':'nightmare','identity':None,'map_id':'nightmare_01_b1','resolution':'1106x999','scale':'1.21'})
        identity=result['selected'];assert result['settings']['records'][0]['scale']==1.21
        request(6,'delete_scale',{'profile':'nightmare','identity':identity})
        nightmare=request(9,'scale_catalog',{'profile':'nightmare'})['scale_catalog']
        difficulty=request(10,'scale_catalog',{'profile':'difficulty'})['scale_catalog']
        assert all(x['value'].startswith('nightmare_') for x in nightmare['layouts'])
        assert all(x['value'].startswith('map_') for x in difficulty['layouts'])
        assert len(nightmare['clients'])==4
        preview=request(11,'scale_preview',{'profile':'nightmare','map_id':'nightmare_07_2nd','floor':'b1'})['scale_preview']
        assert preview['selected_map_id']=='nightmare_07_2nd' and preview['floor']=='b1'
        assert preview['floor_count']==3 and preview['image'].size>0
        created=request(12,'save_client_scale',{'profile':'nightmare','map_id':'nightmare_07_2nd','client_resolution':'2048x1152','scale':'1.31'})
        identity=created['selected'];assert tuple(identity)==('confirmed','nightmare_07_2nd','1179x1065')
        updated=request(13,'save_scale',{'profile':'nightmare','identity':identity,'map_id':'nightmare_07_2nd','resolution':'1179x1065','scale':'1.42'})
        assert any(r['map_id']=='nightmare_07_2nd' and r['scale']==1.42 for r in updated['settings']['records'])
        request(14,'delete_scale',{'profile':'nightmare','identity':identity})
        baseline=request(15,'save_client_scale',{'profile':'difficulty','map_id':'map_07_2nd','client_resolution':'2560x1440','scale':'1.1'})
        assert tuple(baseline['selected'])==('baseline','map_07_2nd','2560x1440')
        request(16,'delete_scale',{'profile':'difficulty','identity':baseline['selected']})
        # Consume queued HUD updates before issuing a revision-guarded action.
        request(7,'snapshot',{'profile':'nightmare'})
        connection.send(('hud_action',(hud.revision,'0')))
        wait(lambda kind,p:kind=='state' and p.structure_confirmation_state=='confirmed')
        assert state.can_locate
        wait(lambda kind,p:kind=='hud_state' and p.image is not None and not p.actions)
        connection.send(('toggle_pause',()))
        wait(lambda kind,p:kind=='state' and p.paused)
        connection.send(('toggle_pause',()))
        wait(lambda kind,p:kind=='state' and not p.paused)
        connection.send(('recognize',()))
        wait(lambda kind,p:kind=='state' and p.app_status=='failed')
        wait(lambda kind,p:kind=='hud_state' and 'QA capture failure' in p.message)
        connection.send(('settings_focus',(True,)))
        request(8,'snapshot',{'profile':'nightmare'})
        connection.send(('settings_focus',(False,)))
        print('PASS: real IPC settings / Scale client-selection CRUD / clean floor preview / HUD / pause / failure',flush=True)
    finally:
        connection.send(('shutdown',()))
        connection.close()


def main():
    import src.gui as gui
    from src.capture import CaptureError
    from src.config import load_project_config
    from src.preprocess import preprocess_config_from_dict
    from src.map_database import MapDatabase,create_orb_from_config
    from src.sample_database import ScreenshotSampleDatabase
    from src.ui_adapter.bridge import run_backend_bridge
    from src.windows import enable_physical_pixel_coordinates
    enable_physical_pixel_coordinates()
    with tempfile.TemporaryDirectory(prefix='map-qt-settings-qa-') as folder:
        temp=Path(folder);cfg=load_project_config();app=dict(cfg.app)
        for key in ('semantic_cv_per_layout_scale_path','semantic_cv_confirmed_scale_path','nightmare_semantic_cv_per_layout_scale_path','nightmare_semantic_cv_confirmed_scale_path'):
            app[key]=str(temp/(key+'.json'))
        config_path=temp/'config.json';config_path.write_text(json.dumps(app),encoding='utf-8');cfg=replace(cfg,app_config_path=config_path,app=app)
        pre=preprocess_config_from_dict(app.get('preprocess'));db=MapDatabase(cfg.maps,pre,create_orb_from_config(app)).load(strict=False)
        b=gui.GameMapIdentifierGUI(cfg,pre,db,ScreenshotSampleDatabase(cfg.root_dir,cfg.maps,pre),presentation_mode='qt')
        b._schedule_route_overlay_warmup=lambda:None
        b._global_hotkey_event_gate=lambda:False
        def capture_failure(*args,**kwargs):raise CaptureError('QA capture failure')
        gui.capture_scaled_cnn_recognition_roi=capture_failure
        b.last_summary=SimpleNamespace(best=SimpleNamespace(map_id='nightmare_01',map_name='QA fixture',cnn_score=.95,final_score=.95))
        b._recognition_confirm_pending=True;b._show_map_confirmation(b.last_summary)
        context=mp.get_context('spawn');left,right=context.Pipe();process=context.Process(target=client,args=(right,));process.start();right.close()
        run_backend_bridge(b,left);b.mainloop();left.close();process.join(5)
        if process.is_alive():process.terminate();process.join();raise RuntimeError('QA client did not exit')
        assert process.exitcode==0
        persisted=json.loads(config_path.read_text(encoding='utf-8'));assert persisted['hotkeys']['recognize']=='key:65:A'
        assert persisted['game_map_toggle_button']=='key:77:M'
        assert persisted['nightmare_route_map_version']=='lianghapi'
        print('PASS: persisted isolated configuration; installed config untouched')


if __name__=='__main__':main()
