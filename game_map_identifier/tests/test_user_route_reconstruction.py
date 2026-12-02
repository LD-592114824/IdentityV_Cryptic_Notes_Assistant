from pathlib import Path
import cv2
import numpy as np
import pytest

from src.route_reconstruction import (RegistrationError, register, reconstruct,
                                      template_catalog, export_result, write_image)


def base_image():
    im = np.full((420, 520, 3), (45, 34, 25), np.uint8)
    rng = np.random.default_rng(42)
    for _ in range(38):
        x, y = rng.integers([30, 30], [430, 330])
        w, h = rng.integers(18, 65, 2)
        color = [(86, 78, 66), (64, 72, 90), (102, 94, 82)][int(rng.integers(3))]
        cv2.rectangle(im, (x,y), (x+w,y+h), color, -1)
        cv2.rectangle(im, (x,y), (x+w,y+h), (110,111,113), 1)
    return im


def identity_points():
    points = [[25,25],[490,25],[490,390],[25,390],[250,200]]
    return dict(template=points, route=points)


@pytest.mark.parametrize('color', [(40,40,235),(205,70,185),(220,210,40),
                                  (245,245,245),(8,8,8),(150,150,150)])
def test_arbitrary_ink_and_base_integrity(color):
    template = base_image()
    route = template.copy()
    mask = np.zeros(template.shape[:2], np.uint8)
    points = np.array([[70,90],[200,90],[200,220],[380,220],[380,315]], np.int32)
    cv2.polylines(mask, [points], False, 255, 6)
    route[mask > 0] = color
    result = reconstruct(template, route, point_pairs=identity_points())
    inner = cv2.erode(mask, np.ones((3,3),np.uint8)) > 0
    assert np.mean(result.mask[inner] > 128) > .97
    assert np.mean(result.mask[mask == 0] > 0) < .003
    assert np.array_equal(result.rebuilt[result.mask == 0], template[result.mask == 0])
    assert np.array_equal(result.rebuilt[inner], route[inner])


def test_recoloured_background_not_transferred_as_routes():
    template = base_image()
    route = np.clip(template.astype(np.float32)*[.85,1.07,1.12]+[8,5,10],0,255).astype(np.uint8)
    cv2.line(route,(80,160),(420,160),(230,40,170),6)
    result = reconstruct(template, route, point_pairs=identity_points())
    assert np.mean(result.mask[158:162,90:410]>128) > .98
    assert np.count_nonzero(result.mask) < 5000


def test_affine_registration_and_export_coordinate_contract(tmp_path):
    template = base_image()
    matrix = np.array([[1.1, .025, 25],[-.025, 1.1, 36]],np.float64)
    annotated = template.copy()
    cv2.line(annotated,(90,180),(420,180),(20,230,220),5)
    route = cv2.warpAffine(annotated,matrix,(650,530),borderValue=(45,34,25))
    found, metrics = register(template,route)
    corners = np.float32([[20,20],[490,20],[20,390],[490,390]])
    error = np.linalg.norm(corners@found[:,:2].T+found[:,2]-(corners@matrix[:,:2].T+matrix[:,2]),axis=1)
    assert max(error)<1.5
    result = reconstruct(template,route)
    clean, source = tmp_path/'clean.png', tmp_path/'source.png'
    write_image(clean,template);write_image(source,route)
    manifest = export_result(result,template,clean,source,tmp_path/'out',{'mode':'test'})
    assert manifest['template_to_rebuilt'] == [[1,0,0],[0,1,0]]
    assert manifest['status'] == 'needs_visual_review'
    assert np.array_equal(result.rebuilt[result.mask==0],template[result.mask==0])
    with pytest.raises(FileExistsError):
        export_result(result,template,clean,source,tmp_path/'out',{})


def test_unrelated_and_degenerate_images_are_rejected():
    with pytest.raises(RegistrationError):
        register(base_image(),np.full((420,520,3),100,np.uint8))
    with pytest.raises(RegistrationError):
        register(base_image(),base_image(),dict(template=[[10,10],[20,10],[20,20],[10,20]],
                                               route=[[10,10],[20,10],[20,20],[10,20]]))
    points = identity_points(); points['route'] = [[-1,0]]*5
    with pytest.raises(RegistrationError):
        register(base_image(),base_image(),points)


def test_mask_override_precedence_and_size():
    template=base_image(); route=template.copy()
    route[100:110,100:200]=(12,20,30)
    include=np.zeros(template.shape[:2],np.uint8);include[100:110,100:200]=255
    exclude=include.copy();exclude[:,150:]=0
    result=reconstruct(template,route,point_pairs=identity_points(),include_mask=include,exclude_mask=exclude)
    assert np.all(result.mask[100:110,100:150]==0)
    assert np.all(result.mask[100:110,150:200]==255)
    with pytest.raises(ValueError,match='尺寸'):
        reconstruct(template,route,point_pairs=identity_points(),include_mask=np.zeros((5,5),np.uint8))


def test_current_catalog_scope_and_negative_floor_mapping():
    root=Path(__file__).resolve().parents[1]
    old=template_catalog(root,'misfortune-nightmare')
    assert len(old)==84
    assert set(f for _,f in old)=={'b1','1st','2nd'}
    for difficulty, expected in [('difficulty',56),('nightmare',60)]:
        catalog=template_catalog(root,'phosphorosis-'+difficulty)
        assert len(catalog)==expected
        assert all(p.name==f'floor-{5+int(f)}.png' for (_,f),p in catalog.items())
    assert not any(m=='06' for m,_ in template_catalog(root,'phosphorosis-difficulty'))
    with pytest.raises(ValueError):
        template_catalog(root,'misfortune-difficulty')
