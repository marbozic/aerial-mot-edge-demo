from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np

@dataclass
class FPSMeter:
    window: int = 30
    _times: list[float] = None

    def __post_init__(self) -> None:
        self._times = []

    def tick(self) -> float:
        now = time.time()
        self._times.append(now)
        if len(self._times) > self.window:
            self._times.pop(0)
        if len(self._times) < 2:
            return 0.0
        dt = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / dt if dt > 0 else 0.0

def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2]-a[0])) * max(0.0, float(a[3]-a[1]))
    area_b = max(0.0, float(b[2]-b[0])) * max(0.0, float(b[3]-b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0

def clip_xyxy(box: np.ndarray, w: int, h: int) -> np.ndarray:
    b = box.astype(np.float32).copy()
    b[0] = np.clip(b[0], 0, w-1)
    b[1] = np.clip(b[1], 0, h-1)
    b[2] = np.clip(b[2], 0, w-1)
    b[3] = np.clip(b[3], 0, h-1)
    if b[2] < b[0]:
        b[2] = b[0]
    if b[3] < b[1]:
        b[3] = b[1]
    return b
