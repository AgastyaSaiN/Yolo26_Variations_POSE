"""Step 1 (Ultralytics environment): YOLO26 .pt -> ONNX with the box coordinates rescaled to 0-1 (so the all-INT8 model M1 works).

    python lib/step1_export.py --pt models/pt/yolo26n.pt --work work/yolo26n

Writes work/<name>/<name>_norm.onnx (0-1 boxes) and layout.json (cut points for the M2/M3 designs).
The raw head output is used (end2end=False): the NMS-free top-k step mixes box, score and class numbers on one scale and is not suited to INT8.
"""
import argparse, json
from pathlib import Path
import onnx
from ultralytics import YOLO
import pose_style

ap = argparse.ArgumentParser()
ap.add_argument("--pt", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--imgsz", type=int, default=0)
a = ap.parse_args()
pt, work = Path(a.pt), Path(a.work)
work.mkdir(parents=True, exist_ok=True)
y = YOLO(str(pt))
net = y.model.model
head = net[-1]
size = int(y.overrides.get("imgsz") or 640)
size = size[0] if isinstance(size, (list, tuple)) else size
size = a.imgsz or size
# the layers that feed the head are the neck outputs; the layers that feed the neck from the backbone (concat references to layers <= 10) are the backbone outputs
N = sorted(int(i) for i in head.f)
hi = len(net) - 1
neck_start = next(i for i, l in enumerate(net) if type(l).__name__ == "Upsample")      # first Upsample opens the neck
B = sorted({int(i) for l in net[neck_start:hi] for i in (l.f if isinstance(l.f, list) else [l.f]) if 0 <= int(i) < neck_start} | {neck_start - 1})
head.stride = head.stride.float() / size                                                # boxes become 0-1
# choose the raw head output on the model itself: the export option for it (end2end=...) differs between Ultralytics versions
try:
    head.end2end = False
except AttributeError:
    pass
if getattr(head, "end2end", False):                                                     # read-only in this version: drop the end-to-end branch
    for branch in ("one2one_cv2", "one2one_cv3", "one2one_cv4"):
        if hasattr(head, branch):
            delattr(head, branch)
tmp = y.export(format="onnx", imgsz=size, opset=13, simplify=False, device="cpu", verbose=False)
m = onnx.load(str(tmp)); m.ir_version = 9
split = False
if y.task in ("obb", "pose"):
    # The head ends in ONE Concat of (boxes, class scores, extra): the extra part is the angle (OBB, 1 row) or the keypoints (pose, 17 x 3 rows).
    # Split it off into its own output, so that
    #   output0 = boxes + class scores, shaped like an ordinary detector: [1, 4 + nc, positions]   (nothing in it can be mistaken for a class)
    #   output1 = the angle [1, 1, positions]  /  the keypoints [1, K*3, positions]
    # Each output also gets its own INT8 scale, so a wide-ranging extra part cannot coarsen the box coordinates.
    g = m.graph
    last = next(n for n in g.node if g.output[0].name in n.output)
    if last.op_type == "Concat" and len(last.input) == 3:
        old = [d.dim_value for d in g.output[0].type.tensor_type.shape.dim]
        extra_rows = 1 if y.task == "obb" else int(getattr(head, "nk", 0))
        extra_t = last.input[2]
        del last.input[2]
        g.node.append(onnx.helper.make_node("Identity", [extra_t], ["output1"], name="extra_output"))
        g.output.remove(g.output[0])
        g.output.extend([onnx.helper.make_tensor_value_info("output0", onnx.TensorProto.FLOAT, [old[0], old[1] - extra_rows, old[2]]),
                         onnx.helper.make_tensor_value_info("output1", onnx.TensorProto.FLOAT, [old[0], extra_rows, old[2]])])
        split = True
name = pt.stem
onx = work / f"{name}_norm.onnx"
onnx.save(m, str(onx))
try:
    Path(tmp).unlink()          # Ultralytics writes its export next to the .pt; remove it
except OSError:
    pass
names = [y.names[i] for i in sorted(y.names)]
shape = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
nk = int(getattr(head, "nk", 0)) if y.task == "pose" else 0          # pose: 17 keypoints x (x, y, visibility) = 51 rows after the class scores
rows = 4 + len(names) + (1 if y.task == "obb" else 0) + nk          # rows of the whole head output; after the split output 0 has fewer
if y.task in ("obb", "pose") and not split:
    print("NOTE: this graph does not end in the expected Concat of three parts; the angle / keypoints stay inside the single output.")
extra_rows = (1 if y.task == "obb" else nk) if split else 0
if len(shape) != 3 or shape[1] != rows - extra_rows or shape[2] <= rows:
    import sys, ultralytics
    onx.unlink()
    sys.exit(f"ERROR: the export has output shape {shape}, but the tool needs [1, {rows}, number of positions] (the raw head output). "
             f"Ultralytics version here: {ultralytics.__version__}. Do not continue with this export: every accuracy would be 0.")
lay = {"name": name, "task": y.task, "imgsz": size, "nc": len(names), "names": names, "B": B, "N": N, "head_layer": hi,
       "onnx_norm": onx.name, "box_scale": size, "output_shape": shape, "angle_output": split, "extra_rows": extra_rows,
       "kpt_shape": list(getattr(head, "kpt_shape", []) or [])}
if y.task == "pose" and lay["kpt_shape"]:
    lay["pose_style"], notes = pose_style.from_model(y, pt, int(lay["kpt_shape"][0]))
    for n in notes:
        print(f"keypoint drawing: {n}")
    if "skeleton" not in lay["pose_style"] and int(lay["kpt_shape"][0]) != 17:
        print(f"keypoint drawing: no skeleton is stored in this .pt. To draw one, put {pt.stem}.yaml next to the .pt (see lib/pose_style.py).")
(work / "layout.json").write_text(json.dumps(lay, indent=1))
print(json.dumps({k: v for k, v in lay.items() if k != "names"}))
