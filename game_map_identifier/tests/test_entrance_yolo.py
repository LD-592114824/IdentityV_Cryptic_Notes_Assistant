"""Coordinate/merge contracts, independent of model training quality."""
import numpy as np
import pytest

from src.entrance_yolo import EntranceDetector, image_tiles, clipped_at_tile_seam


class FakeNet:
    def __init__(self, outputs):
        self.outputs=iter(outputs)
    def setInput(self, blob):
        assert blob.shape==(1,3,640,640)
    def forward(self):
        return np.float32(next(self.outputs)).reshape(1,5,1)


def detector(outputs, tiled=False):
    d=EntranceDetector.__new__(EntranceDetector)
    d.net=FakeNet(outputs);d.tiled=tiled;d.confidence=.5;d.last_elapsed_ms=0.
    return d


def test_nonsquare_roi_letterbox_is_removed_from_output():
    d=detector([[320,320,20,20,.9]])
    found=d.detect(np.zeros((320,640,3),np.uint8))
    assert found[0].bbox==pytest.approx((310,150,330,170))
    assert found[0].center==pytest.approx((320,160))


def test_overlapping_tiles_merge_in_original_coordinates():
    d=detector([[500,320,20,20,.9],[140,320,20,20,.85]],tiled=True)
    found=d.detect(np.zeros((640,1000,3),np.uint8))
    assert len(found)==1
    assert found[0].center==pytest.approx((500,320))


@pytest.mark.parametrize('floor',[-2,-3,-4])
def test_nonentrance_floors_never_invoke_network(floor):
    d=detector([])
    assert d.detect(np.zeros((200,200,3),np.uint8),game_floor=floor)==[]


def test_partial_size_tiles_cover_entire_capture():
    image=np.zeros((1332,1474,3),np.uint8);coverage=np.zeros(image.shape[:2],np.uint8)
    for tile,x,y in image_tiles(image):coverage[y:y+tile.shape[0],x:x+tile.shape[1]]=1
    assert coverage.all()


def test_artificial_tile_seam_fragments_are_rejected_but_capture_edges_are_preserved():
    assert clipped_at_tile_seam((0,50,15,70),360,0,(640,640),(640,1000))
    assert not clipped_at_tile_seam((0,50,15,70),0,0,(640,640),(640,1000))
    assert not clipped_at_tile_seam((100,50,125,75),360,0,(640,640),(640,1000))
