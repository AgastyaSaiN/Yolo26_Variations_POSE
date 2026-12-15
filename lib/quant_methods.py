"""Several independent ways to build every INT8 variant, tried in order until one passes the checks. Used by step2_tf_convert.py.

    python lib/quant_methods.py --work W --design m3 --method join-tflite --per-channel 1 --fp32 model_fp32.tflite --out candidate.tflite --calib-list calib.txt

ONE attempt per process, so that even a crash inside TensorFlow only ends that attempt. The last line printed is "RESULT {json}".

Methods
    tflite / concrete / onnx2tf            the whole network quantized (M1): TensorFlow converter from the SavedModel / from the graph function / onnx2tf's own
    join-tflite / join-concrete / join-onnx2tf
                                           the network is cut in two, the first half is quantized in one of those three ways, the second stays float, and the
                                           two halves are joined into ONE file
    denylist                               the TensorFlow quantization debugger is told which operations of the whole network stay float

Checks on every candidate
    1. really quantized: the number of convolutions with INT8 weights (and, for M2 / M3, with float weights) matches the cut
    2. it runs on calibration pictures with the same output shapes as FP32 and finite numbers
    3. it agrees with FP32 where FP32 is confident (scores, box and keypoint positions)
A candidate failing 1 or 2 is thrown away. One failing only 3 is kept aside and used, marked "suspect", if no method does better.

QUANT_FORCE_FAIL=join-tflite,denylist in the environment makes those methods fail: for testing the fallbacks.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import yolo_io  # noqa: E402

CHAINS = {"m1": ["tflite", "concrete", "onnx2tf"],
          "m1h": ["denylist", "join-tflite", "join-concrete"],
          "m2": ["join-tflite", "join-concrete", "join-onnx2tf", "denylist"],
          "m3": ["join-tflite", "join-concrete", "join-onnx2tf", "denylist"]}


def say(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- cutting the ONNX graph
def layer_output(model, layer):
    """Output tensor of the last node (in graph order) that belongs to layer N."""
    last = None
    for n in model.graph.node:
        if n.name.startswith(f"/model.{layer}/"):
            last = n
    if last is None:
        raise RuntimeError(f"layer {layer} not found in the ONNX graph")
    return last.output[0]


def last_conv_outputs(model):
    """Outputs of the convolutions that no other convolution comes after: everything behind them is only decoding."""
    consumers = {}
    for n in model.graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    reaches = {}                                                   # node output -> is there a Conv further on
    for n in reversed(model.graph.node):
        reaches[n.output[0]] = any(c.op_type == "Conv" or reaches.get(c.output[0], False) for o in n.output for c in consumers.get(o, []))
    return [n.output[0] for n in model.graph.node if n.op_type == "Conv" and not reaches[n.output[0]]]


def cut_files(work, layout, design):
    """body_<design>.onnx (picture -> tensors cut0, cut1, ...) and tail_<design>.onnx (cut0, cut1, ... -> the model outputs)."""
    import onnx
    from onnx.utils import extract_model
    parts = work / "onnx_parts"
    body, tail = parts / f"body_{design}.onnx", parts / f"tail_{design}.onnx"
    if body.exists() and tail.exists():
        return body, tail
    parts.mkdir(parents=True, exist_ok=True)
    m = onnx.load(str(work / layout["onnx_norm"]))
    if design == "m1h":
        points = last_conv_outputs(m)
    else:
        points = [layer_output(m, i) for i in layout["B" if design == "m2" else "N"]]
    names = [f"cut{k}" for k in range(len(points))]
    rename = dict(zip(points, names))
    nodes = []
    for n in m.graph.node:                                         # give the cut tensors fixed names: an Identity right behind each
        for k, i in enumerate(n.input):
            if i in rename:
                n.input[k] = rename[i]
        nodes.append(n)
        for o in n.output:
            if o in rename:
                nodes.append(onnx.helper.make_node("Identity", [o], [rename[o]], name=f"cut_point_{rename[o]}"))
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    marked = parts / f"cut_{design}.onnx"
    onnx.save(m, str(marked))
    outputs = [o.name for o in m.graph.output]
    extract_model(str(marked), str(body), ["images"], names)
    extract_model(str(marked), str(tail), names, outputs)
    return body, tail


# ---------------------------------------------------------------- ONNX -> TensorFlow
def run_onnx2tf(onnx_file, out_dir, cwd, extra=(), wanted="float32"):
    """Convert one ONNX file to a TensorFlow SavedModel + float TFLite files with onnx2tf (needs no internet: a local placeholder file is provided)."""
    exe = Path(sys.executable).parent / ("onnx2tf.exe" if os.name == "nt" else "onnx2tf")
    cmd = [str(exe)] if exe.exists() else [sys.executable, "-m", "onnx2tf"]
    cwd.mkdir(parents=True, exist_ok=True)
    np.save(cwd / "calibration_image_sample_data_20x128x128x3_float32.npy", np.random.RandomState(0).rand(20, 128, 128, 3).astype(np.float32))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""))   # onnx2tf starts onnxsim, which lives next to this Python
    r = subprocess.run(cmd + ["-i", str(onnx_file), "-o", str(out_dir), "-osd", *extra], cwd=cwd, capture_output=True, text=True, encoding="utf8", errors="replace", env=env)
    (cwd / f"onnx2tf_{onnx_file.stem}.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf8")
    # onnx2tf can end with an error AFTER writing the file that is needed (it goes on to other variants); the checks judge the file itself
    if not (out_dir / f"{onnx_file.stem}_{wanted}.tflite").exists() or (r.returncode and wanted == "float32"):
        raise RuntimeError(f"onnx2tf failed on {onnx_file.name} (see {cwd / f'onnx2tf_{onnx_file.stem}.log'}): {(r.stderr or r.stdout)[-600:]}")


def saved_model(work, onnx_file, part):
    d = work / "tf" / part
    if not (d / "saved" / f"{part}_float32.tflite").exists():
        run_onnx2tf(onnx_file, d / "saved", d)
    return d / "saved"


def float_tflite(work, onnx_file, part):
    return (saved_model(work, onnx_file, part) / f"{part}_float32.tflite").read_bytes()


# ---------------------------------------------------------------- the three ways to quantize a whole (half) network
def calibration_arrays(files, size):
    for f in files:
        img = yolo_io.read_image(f)
        if img is not None:
            x, _, _ = yolo_io.letterbox(img, size)
            yield yolo_io.to_input(x).transpose(0, 2, 3, 1).astype(np.float32)                  # NHWC


def representative_dataset(files, size):
    def gen():
        for x in calibration_arrays(files, size):
            yield [x]
    return gen


def configure(conv, calib, size, per_channel):
    import tensorflow as tf
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative_dataset(calib, size)
    if not per_channel:
        conv._experimental_disable_per_channel = True                       # one scale per tensor ("layer-wise")
    return conv


def quantize(how, work, onnx_file, part, calib, size, per_channel):
    """One whole ONNX file -> INT8 TFLite (float input / output)."""
    import tensorflow as tf
    if how == "onnx2tf":
        d = work / "tf" / f"{part}_o2t_{'pc' if per_channel else 'pt'}"
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "calib.npy", np.concatenate(list(calibration_arrays(calib, size))))
        run_onnx2tf(onnx_file, d / "saved", d, ["-oiqt", "-qt", "per-channel" if per_channel else "per-tensor",
                                                "-cind", "images", str(d / "calib.npy"), "[[[[0,0,0]]]]", "[[[[1,1,1]]]]"], wanted="integer_quant")
        return (d / "saved" / f"{onnx_file.stem}_integer_quant.tflite").read_bytes()
    saved = saved_model(work, onnx_file, part)
    if how == "concrete":
        loaded = tf.saved_model.load(str(saved))
        conv = tf.lite.TFLiteConverter.from_concrete_functions([loaded.signatures["serving_default"]], loaded)
    else:
        conv = tf.lite.TFLiteConverter.from_saved_model(str(saved))
    conv = configure(conv, calib, size, per_channel)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]      # strict: any non-INT8 operation fails loudly
    return conv.convert()


# ---------------------------------------------------------------- joining two halves into one file
def interpret(model_bytes, inputs, preserve=False):
    import tensorflow as tf
    it = tf.lite.Interpreter(model_content=model_bytes, experimental_preserve_all_tensors=preserve)
    it.allocate_tensors()
    for d, x in zip(it.get_input_details(), inputs):
        it.set_tensor(d["index"], x)
    it.invoke()
    return it


def match_cut_tensors(body_bytes, body_onnx, picture):
    """{cut name: position of the body's output that holds it}, found by comparing values with the ONNX body (the converters lose names and order)."""
    import onnxruntime as ort
    s = ort.InferenceSession(str(body_onnx), providers=["CPUExecutionProvider"])
    truth = dict(zip([o.name for o in s.get_outputs()], s.run(None, {s.get_inputs()[0].name: picture.transpose(0, 3, 1, 2)})))
    it = interpret(body_bytes, [picture])
    scores = []
    for k, d in enumerate(it.get_output_details()):
        got = it.get_tensor(d["index"])
        for name, v in truth.items():
            for view in (v, np.moveaxis(v, 1, -1)):
                if view.shape == got.shape:
                    scores.append((float(np.abs(view - got).mean() / (np.abs(view).mean() + 1e-9)), name, k))
                    break
    found, used = {}, set()
    for err, name, k in sorted(scores):
        if name not in found and k not in used:
            found[name] = k
            used.add(k)
    if len(found) != len(truth):
        raise RuntimeError(f"cannot match the outputs of the first half: {len(found)} of {len(truth)} cut tensors found")
    return found


def join_models(first_bytes, second_bytes, wiring):
    """One TFLite file that runs the first model and feeds its outputs into the second. wiring: {input name of the second: output position of the first}.
    No number in either model changes."""
    from tensorflow.lite.tools import flatbuffer_utils as fu
    a = fu.convert_bytearray_to_object(bytearray(first_bytes))
    b = fu.convert_bytearray_to_object(bytearray(second_bytes))
    ga, gb = a.subgraphs[0], b.subgraphs[0]
    new_index = {}
    for i in gb.inputs:
        name = gb.tensors[int(i)].name.decode()
        keys = [k for k in wiring if name == k or name.endswith(("_" + k, "/" + k)) or name.startswith(k + ":") or f"_{k}:" in name]
        if len(keys) != 1:
            raise RuntimeError(f"cannot join: the input '{name}' of the second half matches {len(keys)} cut tensors")
        j = int(ga.outputs[wiring[keys[0]]])
        have, want = [int(v) for v in ga.tensors[j].shape], [int(v) for v in gb.tensors[int(i)].shape]
        if have != want:
            raise RuntimeError(f"cannot join: '{keys[0]}' has shape {have} in the first half and {want} in the second")
        new_index[int(i)] = j
    n_codes, n_buffers = len(a.operatorCodes), len(a.buffers)
    a.operatorCodes = list(a.operatorCodes) + list(b.operatorCodes)
    a.buffers = list(a.buffers) + list(b.buffers)
    tensors = list(ga.tensors)
    for i, t in enumerate(gb.tensors):
        if i not in new_index:
            t.buffer += n_buffers
            t.name = b"float_part/" + (t.name or b"")
            new_index[i] = len(tensors)
            tensors.append(t)
    ga.tensors = tensors
    ops = list(ga.operators)
    for op in gb.operators:
        op.opcodeIndex += n_codes
        op.inputs = np.array([new_index[int(i)] if int(i) >= 0 else -1 for i in op.inputs], dtype=np.int32)
        op.outputs = np.array([new_index[int(i)] for i in op.outputs], dtype=np.int32)
        ops.append(op)
    ga.operators = ops
    ga.outputs = np.array([new_index[int(i)] for i in gb.outputs], dtype=np.int32)
    a.signatureDefs = None                                                                # it described the outputs of the first half only
    return bytes(fu.convert_object_to_bytearray(a))


# ---------------------------------------------------------------- the quantization debugger's denylist
def float_operation_names(work, layout, design, picture):
    """Output names of the operations that must stay float, found from the structure of the converted whole network."""
    saved = saved_model(work, work / "onnx_parts" / "full.onnx", "full")
    analysis = work / "float_analysis.tflite"
    if not analysis.exists():
        import tensorflow as tf
        analysis.write_bytes(tf.lite.TFLiteConverter.from_saved_model(str(saved)).convert())
    full = interpret(analysis.read_bytes(), [picture], preserve=True)
    details = {d["index"]: d for d in full.get_tensor_details()}
    ops = full._get_ops_details()
    producer = {t: op["index"] for op in ops for t in op["outputs"]}
    by_index = {op["index"]: op for op in ops}

    def ancestors(tensors):
        seen, stack = set(), list(tensors)
        while stack:
            t = stack.pop()
            if t in producer and producer[t] not in seen:
                seen.add(producer[t])
                stack.extend(by_index[producer[t]]["inputs"])
        return seen

    if design == "m1h":
        convs = [op for op in ops if "CONV" in op["op_name"]]
        inner = ancestors([op["inputs"][0] for op in convs])
        boundary = [op["outputs"][0] for op in convs if op["index"] not in inner]
    else:
        body, _ = cut_files(work, layout, design)
        sub = interpret(float_tflite(work, body, f"body_{design}"), [picture])
        boundary = []
        for o in sub.get_output_details():
            v = sub.get_tensor(o["index"])
            cand = [(float(np.abs(full.get_tensor(i) - v).max()), i) for i, d in details.items()
                    if tuple(d["shape"]) == v.shape and i in producer and d["dtype"] == np.float32]
            err, idx = min(cand)
            if err > 1e-2:
                raise RuntimeError(f"could not locate a boundary tensor in the converted graph (closest differs by {err:.3g})")
            boundary.append(idx)
    keep = ancestors(boundary)
    return sorted({details[t]["name"] for op in ops if op["index"] not in keep for t in op["outputs"]})


def build(method, design, work, layout, calib, per_channel):
    size = layout["imgsz"]
    full_onnx = work / "onnx_parts" / "full.onnx"
    picture = next(calibration_arrays(calib[:1], size))
    if method == "denylist":
        import tensorflow as tf
        deny = float_operation_names(work, layout, design, picture)
        saved = saved_model(work, full_onnx, "full")
        conv = configure(tf.lite.TFLiteConverter.from_saved_model(str(saved)), calib, size, per_channel)
        dbg = tf.lite.experimental.QuantizationDebugger(converter=conv, debug_dataset=representative_dataset(calib[:1], size),
                                                        debug_options=tf.lite.experimental.QuantizationDebugOptions(denylisted_nodes=deny))
        return dbg.get_nondebug_quantized_model()
    if not method.startswith("join-"):
        return quantize(method, work, full_onnx, "full", calib, size, per_channel)
    body, tail = cut_files(work, layout, design)
    first = quantize(method[5:], work, body, f"body_{design}", calib, size, per_channel)
    second = float_tflite(work, tail, f"tail_{design}")
    return join_models(first, second, match_cut_tensors(first, body, picture))


# ---------------------------------------------------------------- checks
def convolution_weights(model_bytes):
    """(number of convolutions with INT8 weights, number with float weights)."""
    from tensorflow.lite.tools import flatbuffer_utils as fu
    m = fu.convert_bytearray_to_object(bytearray(model_bytes))
    sg = m.subgraphs[0]
    int8 = flt = 0
    for op in sg.operators:
        code = m.operatorCodes[op.opcodeIndex]
        if max(code.builtinCode, code.deprecatedBuiltinCode) in (3, 4):          # CONV_2D, DEPTHWISE_CONV_2D
            kind = sg.tensors[int(op.inputs[1])].type                              # 9 = INT8, 0 = FLOAT32
            int8 += kind == 9
            flt += kind == 0
    return int(int8), int(flt)


def expected_convolutions(work, layout, design):
    import onnx
    def count(f):
        return sum(n.op_type == "Conv" for n in onnx.load(str(f)).graph.node)
    total = count(work / "onnx_parts" / "full.onnx")
    if design in ("m1", "m1h"):
        return total, 0
    body = count(cut_files(work, layout, design)[0])
    return body, total - body


def outputs_of(model_bytes, x, extra_rows):
    it = interpret(model_bytes, [x])
    ys = [it.get_tensor(d["index"]) for d in it.get_output_details()]
    return sorted(ys, key=lambda y: bool(extra_rows) and y.shape[1] == extra_rows)       # boxes + scores first


def agreement(candidate, fp32, pictures, extra_rows, nc):
    """"" if the candidate agrees with FP32 where FP32 is confident, else what differs. Raises if it does not run like FP32."""
    ratios, box, extra = [], [], []
    for x in pictures:
        a, b = outputs_of(candidate, x, extra_rows), outputs_of(fp32, x, extra_rows)
        if [y.shape for y in a] != [y.shape for y in b]:
            raise RuntimeError(f"output shapes {[y.shape for y in a]} instead of {[y.shape for y in b]}")
        if not all(np.isfinite(y).all() for y in a):
            raise RuntimeError("the outputs contain NaN or infinite numbers")
        score = b[0][0, 4:4 + nc].max(0)
        top = np.argsort(score)[::-1][:20]
        top = top[score[top] > 0.25]
        if len(top):
            ratios += list(a[0][0, 4:4 + nc].max(0)[top] / score[top])
            box += list(np.abs(a[0][0][:4][:, top] - b[0][0][:4][:, top]).max(0))
            if len(a) > 1:
                extra += list(np.median(np.abs(a[1][0][:, top] - b[1][0][:, top]), axis=0))
    if not ratios:
        return ""                                                           # FP32 finds nothing on these pictures: nothing to compare
    if np.median(ratios) < 0.4:
        return f"scores are {np.median(ratios):.2f} of the FP32 scores"
    if np.median(box) > 0.08:
        return f"boxes are off by {np.median(box):.2f} of the picture size"
    if extra and np.median(extra) > 0.1:
        return f"keypoints / angle are off by {np.median(extra):.2f}"
    return ""


def check(data, design, work, layout, calib, fp32_bytes):
    """Returns "" or a note that makes the candidate suspect; raises if it must be thrown away."""
    want_int8, want_float = expected_convolutions(work, layout, design)
    int8, flt = convolution_weights(data)
    if int8 < 0.95 * want_int8 or flt < 0.95 * want_float:
        raise RuntimeError(f"NOT QUANTIZED AS DESIGNED: {int8} convolutions INT8 and {flt} float, expected {want_int8} and {want_float}")
    pictures = list(calibration_arrays(calib[:: max(1, len(calib) // 6)][:6], layout["imgsz"]))
    return agreement(data, fp32_bytes, pictures, layout.get("extra_rows", 0), layout["nc"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for n in ("--work", "--design", "--method", "--out", "--calib-list", "--fp32"):
        ap.add_argument(n, required=True)
    ap.add_argument("--per-channel", type=int, required=True)
    ap.add_argument("--n-calib", type=int, default=300)
    a = ap.parse_args()
    result = {"method": a.method, "ok": False, "note": ""}
    try:
        if a.method in os.environ.get("QUANT_FORCE_FAIL", "").split(","):
            raise RuntimeError("made to fail by QUANT_FORCE_FAIL (test)")
        work = Path(a.work).resolve()
        layout = json.loads((work / "layout.json").read_text())
        calib = [Path(l.strip()) for l in Path(a.calib_list).read_text(encoding="utf8").splitlines() if l.strip()][:a.n_calib]
        data = build(a.method, a.design, work, layout, calib, bool(a.per_channel))
        result["note"] = check(data, a.design, work, layout, calib, Path(a.fp32).read_bytes())
        Path(a.out).write_bytes(data)
        result["ok"] = True
    except Exception as e:
        traceback.print_exc()
        result["note"] = f"{type(e).__name__}: {str(e)[:300]}"
    say("RESULT " + json.dumps(result))
