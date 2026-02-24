from __future__ import annotations
import argparse
import os
from pathlib import Path
import yaml
import cv2
from tqdm import tqdm

from detection.yolo_backend import DummyDetector, YOLODetector
from tracking.bytetrack_wrapper import ByteTrackLite
from tracking.utils import FPSMeter, clip_xyxy

def draw_tracks(frame, tracks):
    h, w = frame.shape[:2]
    for t in tracks:
        if not t.confirmed:
            continue
        box = clip_xyxy(t.xyxy, w, h).astype(int)
        x1,y1,x2,y2 = box.tolist()
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
        label = f"ID {t.track_id} s={t.score:.2f}"
        cv2.putText(frame, label, (x1, max(0,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)
    return frame

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="Input video path")
    ap.add_argument("--out", default="runs/out.mp4", help="Output annotated video path")
    ap.add_argument("--detector", choices=["dummy","yolo"], default="dummy")
    ap.add_argument("--yolo-model", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--tracker-config", default="configs/tracker.yaml")
    ap.add_argument("--save-pred", default="runs/pred.txt", help="Save predictions in MOT format")
    ap.add_argument("--export-onnx", action="store_true", help="Export YOLO to ONNX and exit (requires --detector yolo)")
    ap.add_argument("--onnx-out", default="yolo.onnx")
    args = ap.parse_args()

    Path(os.path.dirname(args.out) or ".").mkdir(parents=True, exist_ok=True)
    Path(os.path.dirname(args.save_pred) or ".").mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(open(args.tracker_config, "r", encoding="utf-8"))
    tracker = ByteTrackLite(**cfg)

    if args.detector == "dummy":
        detector = DummyDetector()
    else:
        detector = YOLODetector(model_path=args.yolo_model, imgsz=args.imgsz, conf=args.conf)

    if args.export_onnx:
        if args.detector != "yolo":
            raise SystemExit("--export-onnx requires --detector yolo")
        from ultralytics import YOLO
        m = YOLO(args.yolo_model)
        m.export(format="onnx", opset=12, dynamic=False, simplify=True)
        print("Export done. Ultralytics saves the .onnx next to the model/run folder.")
        return

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Failed to open video: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.out, fourcc, fps, (w,h))

    fpsm = FPSMeter(window=30)

    # Load synthetic metadata sidecar if present
    meta_cache = None
    sidecar = Path(args.source).with_suffix(".meta.json")
    if sidecar.exists():
        import json
        meta_cache = json.load(open(sidecar, "r", encoding="utf-8"))

    pred_lines = []
    frame_idx = 0
    pbar = tqdm(total=nframes if nframes > 0 else None, desc="Running inference")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        meta = meta_cache.get(str(frame_idx)) if meta_cache else None
        det = detector(frame, meta=meta)

        tracks = tracker.update(det.xyxy, det.score, det.cls)
        annotated = draw_tracks(frame.copy(), tracks)

        current_fps = fpsm.tick()
        cv2.putText(annotated, f"FPS: {current_fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
        writer.write(annotated)

        # Save confirmed tracks in MOT format: frame,id,x,y,w,h,score,-1,-1,-1
        for t in tracks:
            if not t.confirmed or t.lost != 0:
                continue
            x1,y1,x2,y2 = t.xyxy.tolist()
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            pred_lines.append([frame_idx, t.track_id, x1, y1, bw, bh, t.score, -1, -1, -1])

        pbar.update(1)

    pbar.close()
    cap.release()
    writer.release()

    with open(args.save_pred, "w", encoding="utf-8") as f:
        for row in pred_lines:
            f.write(",".join(str(x) for x in row) + "\n")

    print(f"Saved: {args.out}")
    print(f"Predictions (MOT): {args.save_pred}")

if __name__ == "__main__":
    main()
