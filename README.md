# YOLO26 pose quantization

Put a YOLO26 **pose** `.pt` file in (for example `yolo26n-pose.pt`, or your own model with its own keypoints), get TFLite variants out, with a benchmark against the model's own FP32 baseline.
Same idea and same folders as the OBB tool ("YOLO26 quantization"), with the pose head handled: keypoint scoring, keypoint output, skeleton drawing. Detect and OBB files also still work here.

```
abcd123.pt  -->  abcd123_fp32.tflite          baseline (same size, no quantization)
                 abcd123_m1_pc / _pt.tflite   M1: everything INT8
                 abcd123_m1h_pc / _pt.tflite  M1h: as M1, but the decoding after the last convolutions stays float (much more accurate)
                 abcd123_m2_pc / _pt.tflite   M2: backbone INT8, neck and head float
                 abcd123_m3_pc / _pt.tflite   M3: backbone and neck INT8, head float
                 + one .json model card next to every .tflite
```
`pc` = per-channel, `pt` = per-tensor.

## Quick start
1. Copy the `.pt` file into **`put_pt_files_here`**.
2. Optional, for accuracy numbers: labelled test pictures into **`put_test_pictures_here`** (see its README.txt for the keypoint label format).
3. Optional, better INT8 quality: pictures like the real ones into **`put_calibration_pictures_here`**.
4. Check, then run:

| | Windows | Linux |
|---|---|---|
| check | double-click `CHECK_SETUP.bat` | `./CHECK_SETUP.sh` |
| run | double-click `RUN.bat` | `./RUN.sh` |

5. Open `results/index.html`; each model has `results/<name>/report.html`, `results.csv`, `models/*.tflite` + `.json`, `ERROR.txt` if something failed.

Options: `python run.py --quick` (short trial), `--force` (redo), `--only abcd123`, `--skip-speed`, `--imgsz N`.

## What a pose model outputs (and why it has TWO outputs)
The raw pose head has, for every candidate position: box `x y w h`, the class score(s), and the keypoints (`x y visibility` for each of the K points, 51 numbers for 17 points).
A program that reads the whole thing as a plain detector would take the 51 keypoint numbers for 51 extra "classes" and draw garbage boxes. So the converted models have two outputs, in this fixed order:

| output | shape | content |
|---|---|---|
| 0 | `[1, 4 + nc, positions]` | `x y w h` (fractions 0-1 of the input size), then the class score(s) 0-1. Looks exactly like a detector. |
| 1 | `[1, K*3, positions]` | for each keypoint `x y` (fractions 0-1 of the input size) and a visibility score 0-1: `x1 y1 v1 x2 y2 v2 ...` |

A program that only reads output 0 gets clean boxes. A program that wants the keypoints reads output 1 as well. There is no NMS inside the model: remove duplicates afterwards.
`predict.py` (video, picture or folder; draws boxes, keypoints and the skeleton) and `lib/yolo_io.py` (`decode_pose`) are the reference for reading it. Every `.tflite` has a `.json` model card with the same information and the value ranges measured on real pictures.

```
python predict.py --model results/abcd123/models/abcd123_m3_pc.tflite --source video.mp4
```
Ship the `.json` next to the `.tflite`; `predict.py` reads it (otherwise give `--task pose --nc 1 --kpts 17`).

## If a conversion method fails

Each INT8 variant has several ways of being built. They are tried in this order, in the same run, each in its own process, until one passes the checks (really quantized, runs, agrees with FP32 where FP32 is confident):

| Variant | Order |
|---|---|
| M1 | `tflite`, `concrete`, `onnx2tf` |
| M1h | `denylist`, `join-tflite`, `join-concrete` |
| M2, M3 | `join-tflite`, `join-concrete`, `join-onnx2tf`, `denylist` |

The report says when a fallback was used, or when a file is SUSPECT (it was built and is quantized, but disagrees with FP32: check its accuracy before using it). Details of every attempt: `results/<name>/work/methods.log`. Commands to switch methods off and on: [METHODS.md](METHODS.md). `onnx2tf` methods are slow (several minutes per file).

## Scoring (how accuracy is measured)
- "Pose mAP50-95" is the standard keypoint score: a detection counts when its keypoints are close enough to the labelled ones (object keypoint similarity, thresholds 0.5 to 0.95, per-keypoint tolerances: the COCO values for 17 points, equal values otherwise, the same as the Ultralytics validation). "Box mAP50-95" scores the person box alone.
- `lib/yolo_io.py` reproduces the Ultralytics validation: on 500 COCO val pictures (1351 people) it gives pose mAP50-95 0.574 and box mAP50-95 0.682, Ultralytics itself 0.567 and 0.676 (the small difference is picture padding).
- Test labels: `class x y w h x1 y1 v1 x2 y2 v2 ...` per object (0-1 or pixel coordinates; also accepted: without visibility numbers, without the class number). Without keypoint labels the report compares every variant with the FP32 baseline (same detection, box error, keypoint error in pixels).
- Test pictures per model: `put_test_pictures_here/<model name>/...`. Pictures directly in `put_test_pictures_here` are used for every model.

## Things to know
- The box and keypoint coordinates are scaled to 0-1 inside the model, so the all-INT8 variant M1 can hold them in 8 bits.
- **Speed**: INT8 is not automatically faster. FP32 often scales better with threads; measure on the target device and try 1 to 4 threads.
- Interrupting is safe: start again and finished steps are skipped.
- For pose models calibrate with pictures like the real ones (same kind of subjects, distance and lighting).

## Three Python environments (one is enough if it has everything)
- export: torch, ultralytics, onnx (numpy 2.x is fine)
- tf: tensorflow 2.15.1, onnx2tf 1.28.8 (needs numpy 1.26.4)
- bench: numpy, opencv, pycocotools, psutil, pyyaml and LiteRT or TensorFlow
`CHECK_SETUP` finds a Python for each job (it also looks at `.venv*` folders here, in `../Day 2`, `../YOLO26 quantization` and `../Base pt conversions and testing`). To force one: set `YOLO26_PYTHON` (or `YOLO26_PYTHON_EXPORT`, `_TF`, `_BENCH`).

## Folders
```
put_pt_files_here/  put_test_pictures_here/  put_calibration_pictures_here/   inputs
results/                                                                     outputs
lib/                                                                         the four steps
models/pt/                                                                   sample weights (yolo26n-pose.pt)
```
