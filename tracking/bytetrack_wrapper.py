from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np

from .utils import iou_xyxy

@dataclass
class Detection:
    xyxy: np.ndarray  # (4,)
    score: float
    cls: int = 0

@dataclass
class Track:
    track_id: int
    xyxy: np.ndarray
    score: float
    cls: int
    hits: int = 1
    age: int = 1
    lost: int = 0
    confirmed: bool = False

class ByteTrackLite:
    '''
    Lightweight, ByteTrack-inspired tracker:
    - Split detections into high/low score sets.
    - Associate high-score detections to existing tracks first.
    - Then associate low-score detections to remaining unmatched tracks to reduce fragmentation.
    - Tracks are kept "lost" for max_lost frames.
    '''

    def __init__(
        self,
        high_thresh: float = 0.6,
        low_thresh: float = 0.2,
        match_iou_thresh: float = 0.35,
        max_lost: int = 30,
        min_hits: int = 3,
    ) -> None:
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.match_iou_thresh = float(match_iou_thresh)
        self.max_lost = int(max_lost)
        self.min_hits = int(min_hits)

        self._next_id = 1
        self.tracks: List[Track] = []

    def _match(self, tracks_idx: List[int], dets: List[Detection]) -> Tuple[List[Tuple[int,int]], List[int], List[int]]:
        if not tracks_idx or not dets:
            return [], tracks_idx[:], list(range(len(dets)))

        iou_mat = np.zeros((len(tracks_idx), len(dets)), dtype=np.float32)
        for ti, t_idx in enumerate(tracks_idx):
            tbox = self.tracks[t_idx].xyxy
            for di, d in enumerate(dets):
                iou_mat[ti, di] = iou_xyxy(tbox, d.xyxy)

        matches: List[Tuple[int,int]] = []
        used_t = set()
        used_d = set()

        while True:
            ti, di = np.unravel_index(np.argmax(iou_mat), iou_mat.shape)
            best = float(iou_mat[ti, di])
            if best < self.match_iou_thresh:
                break
            if ti in used_t or di in used_d:
                iou_mat[ti, di] = -1.0
                continue
            used_t.add(ti)
            used_d.add(di)
            matches.append((tracks_idx[ti], di))
            iou_mat[ti, :] = -1.0
            iou_mat[:, di] = -1.0

        unmatched_tracks = [tracks_idx[i] for i in range(len(tracks_idx)) if i not in used_t]
        unmatched_dets = [i for i in range(len(dets)) if i not in used_d]
        return matches, unmatched_tracks, unmatched_dets

    def update(self, dets_xyxy: np.ndarray, dets_score: np.ndarray, dets_cls: Optional[np.ndarray] = None) -> List[Track]:
        if dets_cls is None:
            dets_cls = np.zeros((len(dets_score),), dtype=np.int32)

        detections = [Detection(xyxy=dets_xyxy[i].astype(np.float32), score=float(dets_score[i]), cls=int(dets_cls[i])) for i in range(len(dets_score))]
        high = [d for d in detections if d.score >= self.high_thresh]
        low  = [d for d in detections if self.low_thresh <= d.score < self.high_thresh]

        for t in self.tracks:
            t.age += 1
            t.lost += 1

        active_idx = [i for i, t in enumerate(self.tracks) if t.lost <= self.max_lost]

        # 1) Match high-score detections
        m1, um_tracks, um_high = self._match(active_idx, high)
        for t_idx, d_idx in m1:
            d = high[d_idx]
            t = self.tracks[t_idx]
            t.xyxy = d.xyxy
            t.score = d.score
            t.cls = d.cls
            t.hits += 1
            t.lost = 0
            if not t.confirmed and t.hits >= self.min_hits:
                t.confirmed = True

        # 2) Match low-score detections to remaining tracks (ByteTrack trick)
        remaining_tracks = um_tracks
        m2, um_tracks2, um_low = self._match(remaining_tracks, low)
        for t_idx, d_idx in m2:
            d = low[d_idx]
            t = self.tracks[t_idx]
            t.xyxy = d.xyxy
            t.score = d.score
            t.cls = d.cls
            t.hits += 1
            t.lost = 0
            if not t.confirmed and t.hits >= self.min_hits:
                t.confirmed = True

        # Create new tracks from unmatched high detections only
        for d_i in um_high:
            d = high[d_i]
            tr = Track(track_id=self._next_id, xyxy=d.xyxy, score=d.score, cls=d.cls)
            tr.confirmed = tr.hits >= self.min_hits
            self._next_id += 1
            self.tracks.append(tr)

        self.tracks = [t for t in self.tracks if t.lost <= self.max_lost]
        return self.tracks
