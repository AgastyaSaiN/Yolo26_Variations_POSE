Put the YOLO26 POSE .pt file(s) here (for example abcd123.pt, or yolo26n-pose.pt). Detect and OBB files also work.
Each file becomes: FP32 baseline, M1, M1h, M2 and M3, each per-channel and per-tensor (9 TFLite files).
Only Ultralytics YOLO26 files. The image size stored in the file is kept (override with: python run.py --imgsz 640).
YOLOv5 files belong to the other tool: "Base pt conversions and testing".
