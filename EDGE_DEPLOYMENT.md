# Edge Deployment Notes (Jetson Orin)

This file outlines the common path for taking a YOLO detector to Jetson Orin.

## 1) Export to ONNX
```bash
python inference.py --detector yolo --yolo-model yolov8n.pt --export-onnx --onnx-out yolov8n.onnx
```

## 2) Build TensorRT engine (FP16)
On Jetson:
```bash
/usr/src/tensorrt/bin/trtexec --onnx=yolov8n.onnx --saveEngine=yolov8n_fp16.engine --fp16
```

## 3) Profiling checklist
- Measure end-to-end latency (decode + infer + track + render)
- Confirm sustained FPS under thermal limits (10–20 minute soak)
- Track memory peaks and fragmentation

> In aerial MOT, missed detections create track fragmentation; raising recall (lower score threshold) can improve IDF1 even if precision dips.
