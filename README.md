# Real-Time Aerial Detection + Multi-Object Tracking (Edge-Oriented Demo)

This repo is a **minimal, end-to-end demo** of an aerial-style perception loop:

**Detector → Filtering → MOT (ByteTrack-inspired association) → ID-stable output video → (optional) MOT evaluation**

It is intentionally lightweight and easy to run locally, while still showing the knobs that matter in production (thresholds, association, lost-track handling, FPS profiling).

> Note: This is a demo scaffold. Replace the demo video with your own aerial/oblique footage for meaningful results.

---

## What’s Included

- `inference.py` — runs detection + tracking on a video and writes an annotated output video
- `tracking/bytetrack_wrapper.py` — ByteTrack-inspired tracker (high/low score association + IoU matching)
- `evaluate.py` — optional MOT evaluation if you have ground-truth in MOT format
- `scripts/make_synthetic_video.py` — generates a small synthetic "aerial-like" demo video
- `configs/tracker.yaml` — tracker knobs in one place

---

## Quickstart

### 1) Create environment
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Generate a small demo video
```bash
python scripts/make_synthetic_video.py --out demo_video.mp4 --seconds 8 --fps 30
```

### 3) Run tracking (dummy detector)
This uses the synthetic generator's internal objects (no ML required) just to show the tracking pipeline:
```bash
python inference.py --source demo_video.mp4 --detector dummy --out runs/out.mp4
```

### 4) Run detection + tracking (YOLO, optional)
If you have real footage, YOLO will work better:
```bash
python inference.py --source your_video.mp4 --detector yolo --yolo-model yolov8n.pt --out runs/out.mp4
```

---

## Tracker Configuration

Edit `configs/tracker.yaml`:
- `high_thresh`, `low_thresh`: score thresholds for 2-stage association
- `match_iou_thresh`: association IoU gate
- `max_lost`: frames to keep a track alive without match
- `min_hits`: detections required before a track is confirmed

---

## Optional: MOT Evaluation

If you have ground-truth labels in MOT format:

```
data/
  seq01/
    gt/gt.txt
```

Run:
```bash
python evaluate.py --gt data/seq01/gt/gt.txt --pred runs/pred.txt
```

It outputs a small summary including **ID switches** and **IDF1** (via `motmetrics`).

---

## Edge Notes (Jetson Orin)

See `EDGE_DEPLOYMENT.md` for the ONNX → TensorRT steps.

---

## License

MIT
