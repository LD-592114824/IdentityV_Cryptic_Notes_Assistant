import copy
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src import route_pairing as p
from src.route_reconstruction import write_image
from tools import user_route_import as cli


def row(number='09', floor='-2', count=40, y=0):
    return dict(mode='phosphorosis-nightmare', map_id=number, floor=floor, inliers=count,
        source_polygon=[[0,y],[200,y],[200,y+200],[0,y+200]])


def test_partial_floors_and_deterministic_tie():
    a = row(); b = row(floor='-3',y=210)
    ranked, status = p.rank_maps([b,a])
    assert status == 'suggested'
    assert [r['floor'] for r in ranked[0]['floors']] == ['-2','-3']
    ranked, status = p.rank_maps([row('14'),row('10')])
    assert status == 'ambiguous'
    assert [r['map_id'] for r in ranked] == ['10','14']


def test_weak_absent_and_overlapping_evidence():
    assert p.rank_maps([]) == ([], 'unmatched')
    assert p.rank_maps([row(count=13)])[1] == 'ambiguous'
    ranked, status = p.rank_maps([row(), row(floor='-3',y=10)])
    assert status == 'ambiguous' and ranked[0]['region_conflict']


def test_spatial_evidence_rejects_one_repeated_room():
    rng=np.random.default_rng(4)
    points=rng.uniform(0,400,(50,2)).astype(np.float32)
    descriptors=rng.uniform(0,100,(50,128)).astype(np.float32)
    dest=points*.6+[33,220]
    fit=p.fit_features(points, descriptors, dest.astype(np.float32), descriptors, (0,0,400,400))
    assert fit['inliers'] == 50
    assert np.max(np.abs(np.asarray(fit['template_to_source'])-[[.6,0,33],[0,.6,220]])) < 1e-3
    assert p.fit_features(points*.05,descriptors,dest.astype(np.float32),descriptors,(0,0,400,400)) is None


@pytest.fixture
def report(tmp_path, monkeypatch):
    source=tmp_path/'source.png';clean=tmp_path/'clean.png'
    im=np.zeros((100,100,3),np.uint8);write_image(source,im);write_image(clean,im)
    entry=row();entry.update(template_file=str(clean),template_sha256=p.digest(clean))
    candidate=dict(candidate_id='phosphorosis-nightmare:09',mode='phosphorosis-nightmare',map_id='09',
        region_conflict=False,floors=[entry])
    data=dict(schema_version=1,source_file=str(source),source_sha256=p.digest(source),candidates=[candidate])
    path=tmp_path/'pairing.json';path.write_text(json.dumps(data),encoding='utf-8')
    monkeypatch.setattr(p,'template_catalog',lambda *a:{('09','-2'):clean})
    return path,data,source,clean


def test_confirmation_binds_source_and_template(report,tmp_path):
    path,data,source,clean=report
    assert p.confirmed_candidate(tmp_path,path,'phosphorosis-nightmare:09')[1]['map_id']=='09'
    with pytest.raises(ValueError,match='有效候选'):
        p.confirmed_candidate(tmp_path,path,'phosphorosis-nightmare:10')
    source.write_bytes(b'changed')
    with pytest.raises(ValueError,match='原图已变化'):
        p.confirmed_candidate(tmp_path,path,'phosphorosis-nightmare:09')


def test_changed_template_and_overlapping_floors_rejected(report,tmp_path):
    path,data,source,clean=report
    clean.write_bytes(b'changed')
    with pytest.raises(ValueError,match='底图或楼层'):
        p.confirmed_candidate(tmp_path,path,'phosphorosis-nightmare:09')
    data['candidates'][0]['region_conflict']=True
    path.write_text(json.dumps(data),encoding='utf-8')
    with pytest.raises(ValueError,match='重叠'):
        p.confirmed_candidate(tmp_path,path,'phosphorosis-nightmare:09')


def test_blank_input_no_guess_and_portable_preview(tmp_path):
    source=tmp_path/'blank.png';write_image(source,np.zeros((100,100,3),np.uint8))
    (tmp_path/'templates').mkdir()
    (tmp_path/'templates/catalog.json').write_text('{"schema_version":1,"templates":[]}',encoding='utf-8')
    report=p.pair_route(tmp_path,source)
    assert report['status']=='unmatched' and report['candidates']==[]
    p.export_pairing(report,tmp_path/'preview')
    assert (tmp_path/'preview/source.png').is_file()
    assert '暂未找到可靠配对' in (tmp_path/'preview/index.html').read_text(encoding='utf-8')


def test_confirmed_import_only_visits_detected_floor(report,tmp_path,monkeypatch):
    path,data,source,clean=report
    monkeypatch.setattr(cli,'ROOT',tmp_path)
    monkeypatch.setattr(cli,'template_catalog',lambda *a:{('09','-1'):clean,('09','-2'):clean,('09','-3'):clean})
    visited=[]
    monkeypatch.setattr(cli,'reconstruct',lambda *a,**kw:object())
    def export(*args):
        visited.append(args[-1]['floor'])
        return dict(status='needs_visual_review',inliers=40,annotation_pixels=100)
    monkeypatch.setattr(cli,'export_result',export)
    args=cli.parser().parse_args(['--pairing',str(path),'--confirm-pairing','phosphorosis-nightmare:09','--output',str(tmp_path/'out')])
    assert len(cli.run(args,lambda _:None))==1
    assert visited==['-2']


def test_conflicting_manual_input_rejected(report,tmp_path):
    args=cli.parser().parse_args(['--pairing',str(report[0]),'--confirm-pairing','phosphorosis-nightmare:09',
        '--map','10','--output',str(tmp_path/'out')])
    with pytest.raises(ValueError,match='避免混用'):
        cli.run(args)
