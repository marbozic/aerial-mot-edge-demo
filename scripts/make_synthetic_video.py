from __future__ import annotations
import argparse, json, math, random
from pathlib import Path
import numpy as np
import cv2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="demo_video.mp4")
    ap.add_argument("--w", type=int, default=960)
    ap.add_argument("--h", type=int, default=540)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seconds", type=int, default=8)
    ap.add_argument("--objects", type=int, default=6)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    n = args.fps * args.seconds
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out), fourcc, args.fps, (args.w, args.h))

    rng = random.Random(7)
    objs = []
    for i in range(args.objects):
        x = rng.uniform(0.05, 0.85) * args.w
        y = rng.uniform(0.05, 0.85) * args.h
        size = rng.uniform(18, 45)
        vx = rng.uniform(-2.5, 2.5)
        vy = rng.uniform(-2.0, 2.0)
        objs.append([x,y,size,vx,vy,i+1])

    meta = {}
    for t in range(1, n+1):
        frame = np.zeros((args.h, args.w, 3), dtype=np.uint8)
        frame[:] = (18,18,18)
        for gx in range(0, args.w, 60):
            cv2.line(frame, (gx,0), (gx,args.h), (28,28,28), 1)
        for gy in range(0, args.h, 60):
            cv2.line(frame, (0,gy), (args.w,gy), (28,28,28), 1)

        drift_x = int(3.0*math.sin(t/30.0))
        drift_y = int(2.0*math.cos(t/35.0))

        frame_meta = {"objects":[]}
        for j in range(len(objs)):
            x,y,size,vx,vy,tid = objs[j]
            x += vx + 0.25*math.sin((t+j)/11.0)
            y += vy + 0.25*math.cos((t+j)/13.0)

            if x < 10 or x > args.w-10:
                vx *= -1
            if y < 10 or y > args.h-10:
                vy *= -1
            x = max(10, min(args.w-10, x))
            y = max(10, min(args.h-10, y))
            objs[j] = [x,y,size,vx,vy,tid]

            bw = size * (0.75 + 0.25*math.sin(t/40.0 + j))
            bh = size * (0.75 + 0.25*math.cos(t/45.0 + j))
            x1 = x - bw/2 + drift_x
            y1 = y - bh/2 + drift_y
            x2 = x + bw/2 + drift_x
            y2 = y + bh/2 + drift_y

            score = 0.85 - 0.35*(0.5 + 0.5*math.sin(t/17.0 + j))
            score = max(0.15, min(0.95, score))

            cx = int((x1+x2)/2); cy = int((y1+y2)/2)
            cv2.circle(frame, (cx,cy), max(2,int(size/6)), (200,200,200), -1)

            frame_meta["objects"].append({
                "track_id": int(tid),
                "xyxy": [float(x1), float(y1), float(x2), float(y2)],
                "score": float(score),
                "cls": 0
            })

        noise = np.random.normal(0, 6, frame.shape).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        if t % 4 == 0:
            frame = cv2.GaussianBlur(frame, (5,5), 0)

        vw.write(frame)
        meta[str(t)] = frame_meta

    vw.release()

    with open(out.with_suffix(".meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)

    print(f"Wrote {out} and {out.with_suffix('.meta.json')}")

if __name__ == "__main__":
    main()
