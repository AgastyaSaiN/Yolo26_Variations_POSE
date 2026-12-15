"""Step 3 (a Python with LiteRT or TensorFlow, OpenCV, pycocotools, psutil): accuracy, size, speed and memory of the FP32 baseline and the INT8 variants.

    python lib/step3_benchmark.py --work results/abcd123/work --models results/abcd123/models --data path/to/dataset --max-images 1000

Without --data only size, speed and memory are measured (accuracy needs pictures with labels).
"""
import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import yolo_io  # noqa: E402
from tflite_run import RUNTIME, Model  # noqa: E402


def cpu_plan(max_threads=4):
    """Threads and the logical CPUs to pin them to: one thread per physical core (skipping hyper-thread siblings) when that can be told."""
    import psutil
    phys, logical = psutil.cpu_count(logical=False) or 1, psutil.cpu_count(logical=True) or 1
    threads = max(1, min(max_threads, phys))
    step = 2 if logical >= 2 * phys else 1
    return threads, [i * step for i in range(threads)], phys, logical


def accuracy_obb(path, ds, nc, size, gt, shapes, preload, agnostic=False):
    m = Model(path, 4, nc + 1)
    dets = []
    for (x, r, pad) in preload:
        d = yolo_io.decode_obb(m(x), nc, size, 0.001, 0.6, r, pad, agnostic=agnostic)
        if agnostic:
            d[:, 6] = 0
        dets.append(d)
    out = yolo_io.score_obb(dets, gt, 1 if agnostic else nc)
    if agnostic:
        out["class_agnostic"] = True
    return out


def accuracy_pose(path, ds, nc, K, nd, size, gt, preload, agnostic=False):
    m = Model(path, 4, nc)
    dets = []
    for (x, r, pad) in preload:
        d = yolo_io.decode_pose(m(x), nc, K, nd, size, 0.001, 0.7, r, pad, agnostic=agnostic)
        if agnostic:
            d[:, 5] = 0
        dets.append(d)
    out = yolo_io.score_pose(dets, gt, 1 if agnostic else nc, K)
    if agnostic:
        out["class_agnostic"] = True
    return out


def accuracy(path, ds, nc, size, gt, shapes, preload):
    m = Model(path, 4, nc)
    dets = []
    for img_shape, (x, r, pad) in zip(shapes, preload):
        pred = m(x)
        dets.append(yolo_io.decode(pred, nc, size, 0.001, 0.6, r, pad, img_shape, multi_label=True))
    return yolo_io.score_detections(dets, gt, nc, len(ds))


def fidelity(path, base_out, preload, nc, nc_rows, size, K=0, nd=3):
    """Label-free comparison with the FP32 baseline: at every anchor where the baseline sees an object (score > 0.25) how well does this variant agree?"""
    m = Model(path, 4, nc_rows)
    sc, cls, box, ang, found, kpt = [], [], [], [], [], []
    for x, b in zip(preload, base_out):
        v = m(x)
        keep = b[:, 4:4 + nc].max(1) > 0.25
        if not keep.any():
            continue
        b, v = b[keep], v[keep]
        bs, vs = b[:, 4:4 + nc], v[:, 4:4 + nc]
        sc.append(np.abs(bs.max(1) - vs.max(1)))
        cls.append(bs.argmax(1) == vs.argmax(1))
        found.append(vs.max(1) > 0.25)
        box.append(np.abs(b[:, :4] - v[:, :4]).mean(1) * size)
        if K:                                                    # pose: the keypoints, compared where the baseline is sure the point is visible
            bk, vk = b[:, 4 + nc:].reshape(len(b), K, nd), v[:, 4 + nc:].reshape(len(v), K, nd)
            vis = bk[:, :, 2] > 0.5 if nd == 3 else np.ones(bk.shape[:2], bool)
            if vis.any():
                kpt.append(np.sqrt((bk[:, :, 0] - vk[:, :, 0]) ** 2 + (bk[:, :, 1] - vk[:, :, 1]) ** 2)[vis] * size)
        elif b.shape[1] > 4 + nc:                                # OBB: the last column is the angle
            ang.append(np.degrees(np.abs(b[:, -1] - v[:, -1])))
    cat = lambda l: float(np.concatenate(l).mean()) if l else None
    out = {"fid_score_mae": cat(sc), "fid_class_agree": cat(cls), "fid_found": cat(found), "fid_box_px": cat(box), "fid_n_anchors": int(sum(len(x) for x in cls))}
    if ang:
        out["fid_angle_deg"] = cat(ang)
    if kpt:
        out["fid_kpt_px"] = cat(kpt)
    return out


def write_model_cards(models_dir, layout, entries, size, nc_rows, picture_files):
    """Next to every .tflite: a .json 'model card' saying exactly what goes in and what comes out, with value ranges MEASURED on real pictures.
    Any program that uses the model should read it. A wrong output shape or impossible value range is reported loudly."""
    obb = layout.get("task") == "obb"
    pose = layout.get("task") == "pose"
    kshape = layout.get("kpt_shape") or [0, 3]
    K, nd = int(kshape[0]), int(kshape[1])
    nc = layout["nc"]
    rows = 4 + nc + (1 if obb else 0) + (K * nd if pose else 0)
    two_out = bool(layout.get("angle_output"))
    pre = []
    for f in picture_files[:3]:
        img = yolo_io.read_image(f)
        if img is not None:
            pre.append(yolo_io.to_input(yolo_io.letterbox(img, size)[0]))
    if not pre:
        pre = [np.random.RandomState(0).rand(1, 3, size, size).astype(np.float32)]
    problems = []
    for e in entries:
        path = models_dir / e["file"]
        card = {"file": e["file"], "design": e["design"], "granularity": e["granularity"], "task": layout["task"], "classes": layout["names"], "n_classes": nc,
                "input": {"shape": [1, size, size, 3], "colour": "RGB", "range": "0 to 1 (pixel / 255)", "preparation": "letterbox: keep the aspect ratio, pad with grey 114 to size x size"},
                "output": {"shape": [1, rows, "number of positions"], "layout": "one column per candidate box; the rows are listed below" + ("; " + (f"the keypoints are a SECOND output (its own tensor, shape [1, {K * nd}, positions]); output 0 holds the boxes and class scores only, output 1 the keypoints (this order is guaranteed)" if (two_out and pose) else "the angle is a SECOND output (its own tensor, shape [1, 1, positions]); output 0 holds the boxes and class scores only, output 1 the angle (this order is guaranteed)" if two_out else "")), "rows": [
                    "0-3: x_center, y_center, width, height as fractions of the input size (multiply by the input size to get pixels)",
                    (f"4-{3 + nc}" if nc > 1 else "4") + f": {nc} class score(s), 0 to 1, no separate objectness"] + ([f"{4 + nc}: ANGLE in radians (NOT a class score)"] if obb else [])
                    + ([f"{4 + nc}-{3 + nc + K * nd} (output 1 when read separately: rows 0-{K * nd - 1}): {K} keypoints, for each point x, y as fractions of the input size" + (", then a visibility score 0 to 1" if nd == 3 else "") + " (NOT class scores)"] if pose else []),
                    "nms": "NOT inside the model: remove duplicate boxes afterwards" + (" (rotated NMS)" if obb else "")},
                "reference_code": "predict.py and lib/yolo_io.py (decode_pose / decode_obb / decode)"}
        if pose:
            card["keypoints"] = {"count": K, "values_per_point": nd, "style": layout.get("pose_style", {}), "order": "x, y" + (", visibility" if nd == 3 else ""), "coordinates": "0 to 1 = fraction of the input size (multiply by the input size, then undo the letterbox)"}
        try:
            m = Model(path, 1, nc_rows)
            shp = [int(v) for v in m.out["shape"]]
            card["output"]["actual_shape"] = shp
            tot = shp[1] + (int(m.angle["shape"][1]) if m.angle is not None else 0)
            if two_out and shp[1] != 4 + nc:
                problems.append(f"{e['file']}: output 0 has {shp[1]} rows, expected {4 + nc} (boxes + class scores); the outputs are in the wrong order")
            if m.angle is not None:
                card["output"]["actual_shape_second_output"] = [int(v) for v in m.angle["shape"]]
            if len(shp) != 3 or tot != rows or shp[2] <= rows:
                problems.append(f"{e['file']}: output shape {shp}{' + extra output ' + str([int(v) for v in m.angle['shape']]) if m.angle is not None else ''}, expected {rows} rows in total")
            raws = [m(x) for x in pre]
            raw = np.concatenate(raws)
            mm = lambda a: [round(float(a.min()), 4), round(float(a.max()), 4)]
            card["measured_on_pictures"] = {"n_pictures": len(pre), "box_xywh": mm(raw[:, :4]), "class_scores": mm(raw[:, 4:4 + nc])}
            if obb:
                card["measured_on_pictures"]["angle_rad"] = mm(raw[:, -1])
            if pose:
                kk = raw[:, 4 + nc:].reshape(len(raw), K, nd)
                card["measured_on_pictures"]["keypoint_x_y"] = mm(kk[:, :, :2])
                if nd == 3:
                    card["measured_on_pictures"]["keypoint_visibility"] = mm(kk[:, :, 2])
            if raw[:, 4:4 + nc].min() < -0.05 or raw[:, 4:4 + nc].max() > 1.05:
                problems.append(f"{e['file']}: class scores outside 0-1 {mm(raw[:, 4:4 + nc])}")
        except Exception as ex:
            problems.append(f"{e['file']}: {type(ex).__name__}: {ex}")
            card["error"] = str(ex)
        (models_dir / (Path(e["file"]).stem + ".json")).write_text(json.dumps(card, indent=1), encoding="utf8")
    return problems


def child(kind, *args):
    r = subprocess.run([sys.executable, str(HERE / "measure.py"), kind, *map(str, args)], capture_output=True, text=True, encoding="utf8", errors="replace")
    if r.returncode or not r.stdout.strip():
        raise RuntimeError((r.stderr or "no output")[-400:])
    return json.loads(r.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--data", default="")
    ap.add_argument("--max-images", type=int, default=1000)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--pictures", default="", help="text file with pictures used for the speed test (default: the test pictures, else random noise)")
    ap.add_argument("--exclude", default="", help="text file with pictures to leave out of the accuracy test (they were used for calibration)")
    ap.add_argument("--fidelity-pictures", default="", help="text file with pictures for the label-free comparison with the FP32 baseline (used when there is no accuracy test)")
    ap.add_argument("--skip-speed", action="store_true")
    ap.add_argument("--skip-dirs", default="", help="comma-separated names of test sub-folders that belong to other models and are left out")
    a = ap.parse_args()
    work, models_dir = Path(a.work), Path(a.models)
    layout = json.loads((work / "layout.json").read_text())
    nc, size = layout["nc"], layout["imgsz"]
    task = layout.get("task")
    kshape = layout.get("kpt_shape") or [0, 3]
    K, nd = int(kshape[0]), int(kshape[1])
    nc_rows = nc + (1 if task == "obb" else 0) + (K * nd if task == "pose" else 0)         # OBB: one more row (the angle); pose: the keypoints
    info = json.loads((models_dir / "models.json").read_text())
    entries = [e for e in info["models"] if e.get("exists")]
    print(f"{len(entries)} models to measure; runtime: {RUNTIME}", flush=True)

    ds = gt = shapes = preload = None
    agnostic = False
    if a.data:
        obb = layout.get("task") == "obb"
        pose = task == "pose"
        ds = yolo_io.Dataset(a.data, names=layout["names"], cols=9 if obb else 5, kpts=K if pose else 0, skip_dirs=[d for d in a.skip_dirs.split(",") if d])
        if a.exclude and Path(a.exclude).exists():
            ex = {l.strip() for l in Path(a.exclude).read_text(encoding="utf8").splitlines() if l.strip()}
            keep = [k for k, im in enumerate(ds.images) if str(im) not in ex]
            if keep and len(keep) < len(ds.images):
                ds.images, ds.labels = [ds.images[k] for k in keep], [ds.labels[k] for k in keep]
        if ds.missing:
            print(f"WARNING: {len(ds.missing)} of {len(ds.images)} test pictures have no label file with the same name (they count as pictures without objects), for example {ds.missing[0].name}", flush=True)
        ds.subset(a.max_images)
        shapes, preload, good = [], [], []
        for k, p in enumerate(ds.images):
            img = yolo_io.read_image(p)
            if img is None:
                continue
            lb, r, pad = yolo_io.letterbox(img, size)
            shapes.append(img.shape[:2]); preload.append((yolo_io.to_input(lb), r, pad)); good.append(k)
        if len(good) != len(ds.images):
            print(f"WARNING: {len(ds.images) - len(good)} test pictures could not be read and were skipped", flush=True)
            ds.images, ds.labels = [ds.images[k] for k in good], [ds.labels[k] for k in good]
        labels_max = int(max((l[:, 0].max() for l in ds.labels if len(l)), default=-1))
        if labels_max >= nc:
            print(f"WARNING: the labels use class number {labels_max}, but the model has only {nc} classes (0 to {nc - 1}).", flush=True)
        if pose:
            gt = yolo_io.pose_ground_truth(ds.labels, shapes, K)
            n_obj = sum(len(g[0]) for g in gt)
            if not n_obj:
                sys.exit(f"ERROR: no labelled people / objects were found for the {len(ds)} test pictures. Each picture needs a .txt with the same name, next to it or in a 'labels' folder beside 'images'; "
                         f"each line: class, box (x y w h), then x y visibility for each of the {K} keypoints.")
            if any((g[0] < 0).any() for g in gt):
                agnostic = nc > 1
                gt = [(np.zeros_like(g[0]),) + tuple(g[1:]) for g in gt]
                if agnostic:
                    print(f"WARNING: the labels have no class number and the model has {nc} classes: objects are scored WITHOUT checking the class.", flush=True)
            print(f"test set: {len(ds)} pictures, {n_obj} labelled objects with {K} keypoints each", flush=True)
        elif obb:
            gt = yolo_io.obb_ground_truth(ds.labels, shapes)
            n_boxes = sum(len(g[0]) for g in gt)
            if not n_boxes:
                sys.exit(f"ERROR: no labelled boxes were found for the {len(ds)} test pictures. Each picture needs a .txt with the same name, next to it or in a 'labels' folder beside 'images'.")
            if any((g[0] < 0).any() for g in gt):
                if nc == 1:
                    gt = [(np.zeros_like(c), p) for c, p in gt]
                else:
                    agnostic = True
                    gt = [(np.zeros_like(c), p) for c, p in gt]
                    print(f"WARNING: the labels have no class number and the model has {nc} classes: boxes are scored WITHOUT checking the class.", flush=True)
            print(f"test set: {len(ds)} pictures, {sum(len(g[0]) for g in gt)} labelled rotated boxes", flush=True)
        else:
            gt = yolo_io.coco_ground_truth(ds.images, ds.labels, shapes, nc)
            print(f"test set: {len(ds)} pictures, {len(gt.dataset['annotations'])} labelled objects", flush=True)

    card_pics = [l.strip() for l in Path(a.fidelity_pictures).read_text(encoding="utf8").splitlines() if l.strip()] if a.fidelity_pictures and Path(a.fidelity_pictures).exists() else [str(p) for p in (ds.images[:3] if ds is not None else [])]
    try:
        bad = write_model_cards(models_dir, layout, entries, size, nc_rows, card_pics)
        print("model cards written next to every .tflite (what goes in, what comes out, measured value ranges)", flush=True)
        for b in bad:
            print(f"WARNING: model check: {b}", flush=True)
    except Exception as ex:
        print(f"WARNING: could not write the model cards: {type(ex).__name__}: {ex}", flush=True)
    res = {e["file"]: dict(e) for e in entries}
    threads, cpus, phys, logical = cpu_plan()
    if ds is not None:
        for e in entries:
            r, t0 = res[e["file"]], time.time()
            try:
                if task == "pose":
                    r.update(accuracy_pose(models_dir / e["file"], ds, nc, K, nd, size, gt, preload, agnostic))
                elif task == "obb":
                    r.update(accuracy_obb(models_dir / e["file"], ds, nc, size, gt, shapes, preload, agnostic))
                else:
                    r.update(accuracy(models_dir / e["file"], ds, nc, size, gt, shapes, preload))
                print(f"   accuracy {e['file']}: {'pose ' if task == 'pose' else ''}mAP50-95 {r['mAP50-95']:.4f}  mAP50 {r['mAP50']:.4f}  F1 {r['F1']:.3f}" + (f"  (box mAP50-95 {r['box_mAP50-95']:.4f})" if "box_mAP50-95" in r else "") + f"  ({time.time() - t0:.0f} s)", flush=True)
            except Exception as ex:
                r["error"] = f"accuracy: {type(ex).__name__}: {ex}"
                print(f"   accuracy {e['file']}: FAILED {r['error']}", flush=True)

    if ds is None and a.fidelity_pictures and Path(a.fidelity_pictures).exists():
        files = [l.strip() for l in Path(a.fidelity_pictures).read_text(encoding="utf8").splitlines() if l.strip()][:60]
        pre = []
        for f in files:
            img = yolo_io.read_image(f)
            if img is not None:
                pre.append(yolo_io.to_input(yolo_io.letterbox(img, size)[0]))
        base_e = next((e for e in entries if e["design"] == "fp32"), None)
        if pre and base_e:
            bm = Model(models_dir / base_e["file"], 4, nc_rows)
            base_out = [bm(x) for x in pre]
            for e in entries:
                if e is base_e:
                    continue
                try:
                    res[e["file"]].update(fidelity(models_dir / e["file"], base_out, pre, nc, nc_rows, size, K if task == "pose" else 0, nd))
                    r = res[e["file"]]
                    print(f"   fidelity {e['file']}: class agree {r['fid_class_agree']:.3f}  found {r['fid_found']:.3f}  box err {r['fid_box_px']:.2f}px" + (f"  angle err {r['fid_angle_deg']:.2f} deg" if "fid_angle_deg" in r else "") + (f"  keypoint err {r['fid_kpt_px']:.2f}px" if "fid_kpt_px" in r else ""), flush=True)
                except Exception as ex:
                    res[e["file"]]["error"] = f"fidelity: {type(ex).__name__}: {ex}"

    if not a.skip_speed:
        pics = Path(a.pictures) if a.pictures else work / "speed_pictures.txt"
        if not a.pictures:
            pics.write_text("\n".join(str(p) for p in (ds.images[:10] if ds is not None else [])), encoding="utf8")
        print(f"speed: {threads} threads pinned to logical CPUs {cpus} ({phys} physical, {logical} logical cores), {a.rounds} interleaved rounds", flush=True)
        rounds = {e["file"]: [] for e in entries}
        for k in range(a.rounds):
            order = [e["file"] for e in entries]
            random.Random(k).shuffle(order)
            for fn in order:
                try:
                    rounds[fn].append(child("latency", models_dir / fn, nc_rows, size, threads, ",".join(map(str, cpus)), pics))
                except Exception as ex:
                    res[fn]["error"] = f"speed: {ex}"
            print(f"   round {k + 1}/{a.rounds} done", flush=True)
        for fn, rs in rounds.items():
            if rs:
                med = [x["median"] for x in rs]
                res[fn].update({"ms_median": float(np.median(med)), "ms_p95": float(np.median([x["p95"] for x in rs])), "ms_round_medians": med,
                                "ms_spread_pct": float((max(med) - min(med)) / np.median(med) * 100)})
        print("memory (3 fresh processes per model, median)", flush=True)
        for e in entries:
            fn = e["file"]
            try:
                ms = [child("memory", models_dir / fn, nc_rows, size, threads) for _ in range(3)]
                res[fn].update({k: float(np.median([m[k] for m in ms])) for k in ("baseline_mb", "load_mb", "peak_mb")})
            except Exception as ex:
                res[fn]["error"] = f"memory: {ex}"
    base = res.get(next((e["file"] for e in entries if e["design"] == "fp32"), ""), {})
    for r in res.values():
        if base.get("size_mb") and r.get("size_mb"):
            r["compression"] = base["size_mb"] / r["size_mb"]
        if base.get("mAP50-95") and r.get("mAP50-95") is not None:
            r["retained_pct"] = r["mAP50-95"] / base["mAP50-95"] * 100
        if base.get("ms_median") and r.get("ms_median"):
            r["speedup"] = base["ms_median"] / r["ms_median"]
    out = {"name": layout["name"], "task": task, "nc": nc, "imgsz": size, "runtime": RUNTIME, "threads": threads, "cpus": cpus, "physical_cores": phys, "logical_cores": logical,
           "n_test_pictures": len(ds) if ds is not None else 0, "n_calibration": info.get("n_calibration"), "rounds": a.rounds, "results": list(res.values())}
    (models_dir.parent / "benchmark.json").write_text(json.dumps(out, indent=1))
    print("step 3 done")
