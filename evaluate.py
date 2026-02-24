from __future__ import annotations
import argparse
import motmetrics as mm
import numpy as np

def load_mot(path: str):
    data = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split(",")
            fr = int(float(parts[0]))
            tid = int(float(parts[1]))
            x = float(parts[2]); y = float(parts[3]); w = float(parts[4]); h = float(parts[5])
            bbox = np.array([x, y, x+w, y+h], dtype=np.float32)
            data.setdefault(fr, []).append((tid, bbox))
    return data

def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    union = area_a + area_b - inter
    return inter/union if union > 1e-9 else 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="Ground truth MOT file (gt.txt)")
    ap.add_argument("--pred", required=True, help="Predictions MOT file (pred.txt)")
    ap.add_argument("--iou-thresh", type=float, default=0.5)
    args = ap.parse_args()

    gt = load_mot(args.gt)
    pr = load_mot(args.pred)

    acc = mm.MOTAccumulator(auto_id=True)

    all_frames = sorted(set(gt.keys()) | set(pr.keys()))
    for fr in all_frames:
        gt_items = gt.get(fr, [])
        pr_items = pr.get(fr, [])

        gt_ids = [i for i,_ in gt_items]
        pr_ids = [i for i,_ in pr_items]
        gt_boxes = [b for _,b in gt_items]
        pr_boxes = [b for _,b in pr_items]

        dists = np.ones((len(gt_boxes), len(pr_boxes)), dtype=np.float32)
        for gi, g in enumerate(gt_boxes):
            for pi, p in enumerate(pr_boxes):
                val = iou(g, p)
                if val >= args.iou_thresh:
                    dists[gi, pi] = 1.0 - val
        acc.update(gt_ids, pr_ids, dists)

    mh = mm.metrics.create()
    summary = mh.compute(acc, metrics=["num_frames","mota","motp","idf1","idp","idr","num_switches","num_misses","num_false_positives"], name="seq")
    print(summary.to_string())

if __name__ == "__main__":
    main()
