from __future__ import annotations

import argparse
import base64
import json
import socketserver

import cv2
import numpy as np
from ultralytics import YOLO


class Handler(socketserver.StreamRequestHandler):
    model: YOLO
    imgsz: int
    confidence: float
    iou: float

    def handle(self) -> None:
        request = json.loads(self.rfile.readline().decode("utf-8"))
        image = cv2.imdecode(np.frombuffer(base64.b64decode(request["image"]), np.uint8), cv2.IMREAD_COLOR)
        result = self.model.predict(image, imgsz=self.imgsz, conf=self.confidence, iou=self.iou, device=0, verbose=False)[0]
        players = []
        for box in result.boxes or []:
            class_id = int(box.cls[0].item()) + 1
            if not 1 <= class_id <= 4:
                continue
            x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
            players.append({"id": str(class_id), "score": float(box.conf[0].item()), "xyxy": [x1, y1, x2, y2]})
        self.wfile.write((json.dumps({"players": players}) + "\n").encode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=49285)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()
    Handler.model = YOLO(args.model)
    Handler.imgsz, Handler.confidence, Handler.iou = args.imgsz, args.confidence, args.iou
    with socketserver.ThreadingTCPServer(("127.0.0.1", args.port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    raise SystemExit(main())
