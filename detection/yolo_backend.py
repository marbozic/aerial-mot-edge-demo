from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np

@dataclass
class DetResult:
    xyxy: np.ndarray  # (N,4)
    score: np.ndarray # (N,)
    cls: np.ndarray   # (N,)

class DummyDetector:
    '''
    Dummy detector for the synthetic demo.
    It reads per-frame boxes from a JSON sidecar (demo_video.meta.json).
    '''
    def __init__(self) -> None:
        pass

    def __call__(self, frame_bgr, meta: Optional[dict] = None) -> DetResult:
        if meta and "objects" in meta:
            boxes, scores, clss = [], [], []
            for obj in meta["objects"]:
                boxes.append(obj["xyxy"])
                scores.append(obj.get("score", 0.9))
                clss.append(obj.get("cls", 0))
            if boxes:
                return DetResult(
                    xyxy=np.array(boxes, dtype=np.float32),
                    score=np.array(scores, dtype=np.float32),
                    cls=np.array(clss, dtype=np.int32),
                )
        return DetResult(
            xyxy=np.zeros((0,4), dtype=np.float32),
            score=np.zeros((0,), dtype=np.float32),
            cls=np.zeros((0,), dtype=np.int32),
        )

class YOLODetector:
    '''
    Ultralytics YOLO detector wrapper.
    Requires: pip install ultralytics
    '''
    def __init__(self, model_path: str = "yolov8n.pt", imgsz: int = 960, conf: float = 0.2) -> None:
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.imgsz = int(imgsz)
        self.conf = float(conf)

    def __call__(self, frame_bgr, meta: Optional[dict] = None) -> DetResult:
        res = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return DetResult(
                xyxy=np.zeros((0,4), dtype=np.float32),
                score=np.zeros((0,), dtype=np.float32),
                cls=np.zeros((0,), dtype=np.int32),
            )
        xyxy = res.boxes.xyxy.cpu().numpy().astype(np.float32)
        score = res.boxes.conf.cpu().numpy().astype(np.float32)
        cls = res.boxes.cls.cpu().numpy().astype(np.int32)
        return DetResult(xyxy=xyxy, score=score, cls=cls)
