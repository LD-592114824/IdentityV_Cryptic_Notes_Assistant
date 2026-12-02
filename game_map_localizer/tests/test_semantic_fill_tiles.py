import cv2
import numpy as np
import pytest

from src.color_segmenter import _semantic_marker_fill_regions, _fill_semantic_marker_holes


@pytest.mark.parametrize('radius', [1, 3, 20, 40])
@pytest.mark.parametrize('shape', [(93, 157), (512, 771), (1332, 1474)])
def test_tiled_closing_is_pixel_identical_including_edges_and_tile_seams(radius, shape):
    rng = np.random.default_rng(52)
    h, w = shape
    semantic = np.zeros(shape, np.uint8)
    for _ in range(22):
        x, y = int(rng.integers(w)), int(rng.integers(h))
        cv2.rectangle(semantic, (x-40, y-45), (x+70, y+65), 255, -1)
    markers = np.zeros(shape, np.uint8)
    for x, y in ((0,0), (w-1,h-1), (127,128), (256,256), (w//2,h//2)):
        cv2.rectangle(markers, (x-12, y-8), (x+15, y+10), 255, -1)
    cleaned = cv2.bitwise_and(semantic, cv2.bitwise_not(markers))
    original = cleaned.copy()
    bbox = cv2.boundingRect(markers)
    regions = _semantic_marker_fill_regions(markers, radius, bbox)
    full = _fill_semantic_marker_holes(cleaned, markers, radius=radius, marker_bbox=bbox)
    tiled = _fill_semantic_marker_holes(cleaned, markers, radius=radius, marker_bbox=bbox, regions=regions)
    assert np.array_equal(full, tiled)
    assert np.array_equal(cleaned, original)
    assert not np.any((tiled != cleaned) & (markers == 0))
    coverage = np.zeros(shape, np.uint8)
    for x,y,rw,rh in regions:
        coverage[y:y+rh,x:x+rw] = 255
    assert not np.any((markers > 0) & (coverage == 0))


def test_sparse_regions_split_but_empty_dense_and_single_marker_do_not_expand_work():
    mask = np.zeros((900,1200),np.uint8)
    assert _semantic_marker_fill_regions(mask,20,(0,0,0,0)) == ()
    mask[40:55,40:55] = 255
    box=cv2.boundingRect(mask)
    assert _semantic_marker_fill_regions(mask,20,box) == (box,)
    mask[800:815,1100:1115] = 255
    regions = _semantic_marker_fill_regions(mask,20,cv2.boundingRect(mask))
    assert len(regions) > 1
    assert sum(w*h for _,_,w,h in regions) < mask.size * .01
    mask[:] = 255
    box=cv2.boundingRect(mask)
    assert _semantic_marker_fill_regions(mask,20,box) == (box,)
