"""Optional one-class ONNX entrance detector; independent from map identification.

Uses existing OpenCV, with no Torch/Ultralytics dependency in the application.
Retained for offline comparisons with the production NCC detector.
"""
from pathlib import Path
import time

import cv2
import numpy as np


from .entrance_detection import EntranceDetection


def tile_origins(length, size=640, overlap=128):
    if length <= size:
        return [0]
    return sorted(set([*range(0,length-size+1,size-overlap),length-size]))


def image_tiles(image, tiled=True, size=640):
    if not tiled:
        return [(image,0,0)]
    return [(image[y:y+size,x:x+size],x,y) for y in tile_origins(image.shape[0],size)
            for x in tile_origins(image.shape[1],size)]


def suppress_duplicates(detections, confidence=.5):
    if not detections:
        return []
    boxes=[[a.bbox[0],a.bbox[1],a.bbox[2]-a.bbox[0],a.bbox[3]-a.bbox[1]] for a in detections]
    kept=cv2.dnn.NMSBoxes(boxes,[a.confidence for a in detections],confidence,.45)
    return sorted([detections[int(i)] for i in np.asarray(kept).reshape(-1)],key=lambda a:-a.confidence)


def clipped_at_tile_seam(box, ox, oy, tile_shape, image_shape, margin=2):
    """Ignore artificial-edge fragments; neighboring overlapping tiles see them whole."""
    x1,y1,x2,y2=box;h,w=tile_shape[:2];ih,iw=image_shape[:2]
    return ((ox>0 and x1<=margin) or (oy>0 and y1<=margin)
            or (ox+w<iw and x2>=w-margin) or (oy+h<ih and y2>=h-margin))


class EntranceDetector:
    def __init__(self, model_path: Path, confidence=.5, tiled=True):
        if not Path(model_path).is_file():
            raise FileNotFoundError(model_path)
        self.net=cv2.dnn.readNetFromONNX(str(model_path))
        self.confidence=float(confidence)
        self.tiled=tiled
        self.last_elapsed_ms=0.

    def detect(self, image, *, game_floor=None, cancel_callback=None):
        if game_floor is not None and game_floor not in (-1,-2,-3,-4):
            raise ValueError('Invalid game floor')
        if game_floor in (-2,-3,-4):
            self.last_elapsed_ms=0.
            return []  # User-confirmed semantic rule, not a learned shortcut.
        if image is None or image.ndim!=3:
            raise ValueError('Expected BGR ROI')
        started=time.perf_counter();detections=[]
        for tile,ox,oy in image_tiles(image,self.tiled):
            if cancel_callback is not None:
                cancel_callback()
            h,w=tile.shape[:2];ratio=min(640/w,640/h)
            nw,nh=round(w*ratio),round(h*ratio);px,py=(640-nw)//2,(640-nh)//2
            canvas=np.full((640,640,3),114,np.uint8)
            canvas[py:py+nh,px:px+nw]=cv2.resize(tile,(nw,nh))
            self.net.setInput(cv2.dnn.blobFromImage(canvas,1/255,(640,640),swapRB=True,crop=False))
            output=np.asarray(self.net.forward()).squeeze(0)
            if cancel_callback is not None:
                cancel_callback()
            if output.shape[0]!=5:
                raise ValueError(f'Expected one-class YOLO11 output [1,5,N], got {output.shape}')
            selected=output[:,output[4]>=self.confidence].T
            for cx,cy,bw,bh,score in selected:
                x1=max(0.,(float(cx-bw/2)-px)/ratio);y1=max(0.,(float(cy-bh/2)-py)/ratio)
                x2=min(float(w),(float(cx+bw/2)-px)/ratio);y2=min(float(h),(float(cy+bh/2)-py)/ratio)
                if self.tiled and clipped_at_tile_seam((x1,y1,x2,y2),ox,oy,tile.shape,image.shape):
                    continue
                if x2>x1 and y2>y1:
                    detections.append(EntranceDetection((x1+ox,y1+oy,x2+ox,y2+oy),float(score)))
        self.last_elapsed_ms=(time.perf_counter()-started)*1000
        return suppress_duplicates(detections,self.confidence)
