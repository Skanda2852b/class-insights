#!/usr/bin/env python3
"""Persistent YOLO phone detector worker.

Protocol (stdin/stdout, one job per line):
  > {"jpeg": "<base64 JPEG>", "conf": 0.25}
  < {"boxes": [[x1,y1,x2,y2], ...], "infer_ms": float}

Frames arrive as raw JPEG bytes (no temp files) already downscaled by the
caller; returned boxes are in the coordinate space of the decoded image.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def main() -> int:
    weights = sys.argv[1] if len(sys.argv) > 1 else "yolov8n.pt"
    import cv2
    import numpy as np
    from ultralytics import YOLO

    model = YOLO(weights)
    # Warm-up so the first live frame is not cold-started
    model.predict(
        np.zeros((320, 320, 3), dtype=np.uint8),
        verbose=False,
        conf=0.5,
        device="cpu",
        imgsz=320,
        classes=[67],
    )

    sys.stdout.write(json.dumps({"ready": True}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            job = json.loads(line)
            if job.get("cmd") == "quit":
                break
            conf = float(job.get("conf", 0.25))
            imgsz = int(job.get("imgsz", 320))
            buf = np.frombuffer(base64.b64decode(job["jpeg"]), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            t0 = time.perf_counter()
            results = model.predict(
                img,
                verbose=False,
                conf=conf,
                device="cpu",
                imgsz=imgsz,
                classes=[67],
            )
            infer_ms = (time.perf_counter() - t0) * 1000.0
            boxes = []
            for r in results:
                if r.boxes is None:
                    continue
                for box in r.boxes.xyxy.cpu().numpy():
                    boxes.append([float(box[0]), float(box[1]), float(box[2]), float(box[3])])
            sys.stdout.write(json.dumps({"boxes": boxes, "infer_ms": round(infer_ms, 1)}) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"boxes": [], "error": str(e)}) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
