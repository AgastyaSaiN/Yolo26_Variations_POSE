"""Step 2 (the Python that has TensorFlow + onnx2tf): ONNX -> TFLite FP32 baseline and the six INT8 variants, one .tflite file each.

    python lib/step2_tf_convert.py --work results/abcd123/work --out results/abcd123/models --calib-list results/abcd123/work/calib_images.txt --n-calib 300

Designs (the Detect head's weights are never changed):
    m1  everything INT8                     m2  backbone INT8, neck + head float          m3  backbone + neck INT8, head float
    m1h M1 with only the decoding after the head's last convolutions in float (all weights and convolutions INT8; much closer to FP32 than M1)
each as  pc = per-channel weights ("channel-wise")   and   pt = per-tensor weights ("layer-wise").

How: the network is converted with onnx2tf, then quantized with the TensorFlow Lite converter (full integer, min-max calibration on the calibration
pictures). Every variant has SEVERAL ways of being built (see quant_methods.py); they are tried one after another, each in its own process, until the result
passes the checks. models.json records which way worked and why the others did not.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import quant_methods as qm  # noqa: E402
from quant_methods import say  # noqa: E402


def order_outputs(model_bytes, extra_rows=0):
    """Models with two outputs (OBB: output 0 = boxes + class scores, output 1 = the angle (1 row); pose: output 1 = the keypoints (K x 3 rows)): the converters put them in different orders for the FP32 and the
    INT8 files. Put the boxes + class scores FIRST in every file, so a program that reads 'output 0' always gets a detector-shaped output. Only the order
    of the output list changes; no number in the model changes."""
    from tensorflow.lite.tools import flatbuffer_utils as fu
    m = fu.convert_bytearray_to_object(bytearray(model_bytes))
    sg = m.subgraphs[0]
    outs = [int(i) for i in sg.outputs]
    if len(outs) != 2 or not extra_rows:
        return model_bytes
    is_extra = [int(sg.tensors[i].shape[1]) == extra_rows for i in outs]
    if is_extra.count(True) != 1:                                        # cannot tell the two apart by their row count: leave the order alone
        return model_bytes
    first = sorted(outs, key=lambda i: int(sg.tensors[i].shape[1]) == extra_rows)       # the part that is not the angle / keypoints first
    if first == outs:
        return model_bytes
    sg.outputs = np.array(first, dtype=sg.outputs.dtype)
    return bytes(fu.convert_object_to_bytearray(m))


def attempt(design, method, per_channel, work, fp32, calib_list, n_calib, out_file):
    """Run one method in its own process; returns its result dict."""
    cmd = [sys.executable, str(Path(__file__).resolve().parent / "quant_methods.py"), "--work", str(work), "--design", design, "--method", method,
           "--per-channel", str(int(per_channel)), "--fp32", str(fp32), "--out", str(out_file), "--calib-list", str(calib_list), "--n-calib", str(n_calib)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf8", errors="replace")
    with open(work / "methods.log", "a", encoding="utf8") as log:
        log.write(f"\n===== {out_file.name}: {method} (exit code {r.returncode})\n{r.stdout}\n{r.stderr}\n")
    for line in reversed(r.stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return {"method": method, "ok": False, "note": f"the process stopped (exit code {r.returncode}): {(r.stderr or r.stdout)[-200:]}"}


def build_variant(f, design, per_channel, work, fp32, calib_list, n_calib, extra_rows):
    """Try every method of the design. Returns {method, tried, suspect} or raises with all reasons."""
    tried, fallback = [], None
    for k, method in enumerate(qm.CHAINS[design]):
        cand = work / f"candidate_{f.stem}_{k}.tflite"
        cand.unlink(missing_ok=True)
        r = attempt(design, method, per_channel, work, fp32, calib_list, n_calib, cand)
        if r["ok"] and not r["note"]:
            break
        tried.append(f"{method}: {r['note']}")
        say(f"   {f.name}: method '{method}' {'is suspect' if r['ok'] else 'failed'}: {r['note'][:160]}")
        if r["ok"] and fallback is None:
            fallback = (method, cand, r["note"])
    else:
        if fallback is None:
            raise RuntimeError("every method failed: " + " | ".join(tried))
        method, cand, note = fallback
        r = {"note": note}
    f.write_bytes(order_outputs(cand.read_bytes(), extra_rows))
    for old in work.glob(f"candidate_{f.stem}_*.tflite"):
        old.unlink()
    return {"method": method, "tried": tried, "suspect": r["note"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-list", required=True, help="text file with one calibration picture path per line")
    ap.add_argument("--n-calib", type=int, default=300)
    a = ap.parse_args()
    work, out = Path(a.work).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    layout = json.loads((work / "layout.json").read_text())
    size, name = layout["imgsz"], layout["name"]
    calib = [Path(l.strip()) for l in Path(a.calib_list).read_text(encoding="utf8").splitlines() if l.strip()][:a.n_calib]
    if not calib:
        say("ERROR: no calibration pictures")
        sys.exit(2)
    t0 = time.time()
    tfdir = work / "tf"
    onnx_norm = work / layout["onnx_norm"]

    say("2a. preparing the network")
    parts = work / "onnx_parts"
    parts.mkdir(parents=True, exist_ok=True)
    shutil.copy(onnx_norm, parts / "full.onnx")
    say("2b. converting to TensorFlow with onnx2tf (a few minutes)")
    saved_full = qm.saved_model(work, parts / "full.onnx", "full")
    say(f"   done ({time.time() - t0:.0f} s)")

    say("2c. FP32 baseline")
    dst = out / f"{name}_fp32.tflite"
    if not dst.exists():
        dst.write_bytes(order_outputs((saved_full / "full_float32.tflite").read_bytes(), layout.get("extra_rows", 0)))
    entries = [{"file": dst.name, "design": "fp32", "granularity": "-", "label": "FP32 baseline"}]

    say(f"2d. INT8 variants with {len(calib)} calibration pictures (several minutes each)")
    LABEL = {"m1": "M1 all INT8", "m1h": "M1h INT8 network, float decoding", "m2": "M2 backbone INT8, neck and head float", "m3": "M3 backbone + neck INT8, head float"}
    known = {}
    if (out / "models.json").exists():
        known = {e["file"]: e for e in json.loads((out / "models.json").read_text())["models"]}
    (work / "methods.log").unlink(missing_ok=True)
    status, how = {}, {}
    for design in ("m1", "m1h", "m2", "m3"):
        for g, pc in (("pc", True), ("pt", False)):
            f = out / f"{name}_{design}_{g}.tflite"
            entries.append({"file": f.name, "design": design, "granularity": "per-channel" if pc else "per-tensor", "label": LABEL[design]})
            if f.exists():
                how[f.name] = {k: known.get(f.name, {}).get(k) for k in ("method", "tried", "suspect")}
                continue
            try:
                how[f.name] = build_variant(f, design, pc, work, dst, Path(a.calib_list).resolve(), a.n_calib, layout.get("extra_rows", 0))
                say(f"   {f.name}: {f.stat().st_size / 1e6:.2f} MB by method '{how[f.name]['method']}' ({time.time() - t0:.0f} s)")
            except Exception as e:
                status[f.name] = f"{type(e).__name__}: {str(e)[:1200]}"
                say(f"   {f.name}: FAILED ({status[f.name][:300]})")
    for f in out.glob("*.tflite"):                       # safety pass over every file (also models made by an earlier run)
        b = f.read_bytes()
        nb = order_outputs(b, layout.get("extra_rows", 0))
        if nb is not b:
            f.write_bytes(nb)
    for e in entries:
        e["exists"] = (out / e["file"]).exists()
        e["size_mb"] = (out / e["file"]).stat().st_size / 1e6 if e["exists"] else None
        e["error"] = status.get(e["file"])
        e.update(how.get(e["file"], {}))
    json.dump({"name": name, "n_calibration": len(calib), "models": entries}, open(out / "models.json", "w"), indent=1)
    say(f"step 2 done in {(time.time() - t0) / 60:.1f} min")
    sys.exit(0 if all(e["exists"] for e in entries) else 3)
