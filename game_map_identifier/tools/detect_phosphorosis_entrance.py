"""Run the application's NCC detector on an unmasked reference-resolution ROI."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.entrance_ncc import EntranceNCCDetector, GLYPH_FILENAME
from src.utils import imread_unicode,imwrite_unicode


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('image',type=Path)
    parser.add_argument('--glyph',type=Path,default=ROOT/'assets/modes/phosphorosis/entrance_detector'/GLYPH_FILENAME)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--floor',type=int,choices=(-1,-2,-3,-4))
    args=parser.parse_args()
    image=imread_unicode(args.image)
    if image is None:raise ValueError('Cannot read image')
    if args.output.resolve()==args.image.resolve():raise ValueError('Output must not overwrite source ROI')
    started=time.perf_counter()
    found=EntranceNCCDetector(args.glyph).detect(image) if args.floor in (None,-1) else []
    elapsed_ms=(time.perf_counter()-started)*1000
    for d in found:
        x1,y1,x2,y2=map(round,d.bbox);cv2.rectangle(image,(x1,y1),(x2,y2),(40,240,80),2)
        cv2.putText(image,f'entrance {d.confidence:.2f}',(max(0,x1-25),max(16,y1-8)),0,.5,(40,240,80),1)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    imwrite_unicode(args.output,image)
    report=dict(image=str(args.image.resolve()),game_floor=args.floor,detector='ncc',elapsed_ms=elapsed_ms,
                detections=[dict(**asdict(d),center=d.center) for d in found])
    args.output.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True))


if __name__=='__main__':main()
