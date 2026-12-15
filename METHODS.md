# Switching conversion methods off and on

All methods are ON by default. You switch one off for **one run** with `QUANT_FORCE_FAIL`; the next variant method in line is used instead. There is nothing to switch back on: run without it and every method is available again.

Run these from inside the `YOLO POSE` folder, on Linux.

## The order per variant

| Variant | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|
| M1 | `tflite` | `concrete` | `onnx2tf` | |
| M1h | `denylist` | `join-tflite` | `join-concrete` | |
| M2, M3 | `join-tflite` | `join-concrete` | `join-onnx2tf` | `denylist` |

## Important: finished files are not rebuilt

A file that already exists is kept, whatever you switch off. **Delete the files you want rebuilt first.** Replace `best` with your model's name. Deleting overwrites nothing else, but copy the report first if you want to compare:

```bash
cp results/best/report.html report_before.html
```

```bash
rm results/best/models/best_m3_*.tflite
```

(`m3` can be `m1`, `m1h` or `m2`. `*` covers per-channel and per-tensor.)

## Switch methods off

M2 / M3: use the 2nd method (`join-concrete`):

```bash
QUANT_FORCE_FAIL=join-tflite bash RUN.sh
```

M2 / M3: use the 3rd method (`join-onnx2tf`, slow):

```bash
QUANT_FORCE_FAIL=join-tflite,join-concrete bash RUN.sh
```

M2 / M3: use the 4th method (`denylist`):

```bash
QUANT_FORCE_FAIL=join-tflite,join-concrete,join-onnx2tf bash RUN.sh
```

M1: use the 2nd method (`concrete`):

```bash
QUANT_FORCE_FAIL=tflite bash RUN.sh
```

M1: use the 3rd method (`onnx2tf`, slow):

```bash
QUANT_FORCE_FAIL=tflite,concrete bash RUN.sh
```

M1h: use the 2nd method (`join-tflite`):

```bash
QUANT_FORCE_FAIL=denylist bash RUN.sh
```

A name switched off is off for every variant in that run that uses it (for example `denylist` is both the 1st method of M1h and the 4th of M2 / M3). This only matters for files you deleted.

## Back to normal

```bash
bash RUN.sh
```

If you used `export QUANT_FORCE_FAIL=...` in your terminal, clear it with `unset QUANT_FORCE_FAIL`.

On Windows PowerShell: `$env:QUANT_FORCE_FAIL = "join-tflite"` before running, and `Remove-Item Env:QUANT_FORCE_FAIL` afterwards.

## Which method built each file

```bash
grep -E '"(file|method|suspect)"' results/best/models/models.json
```

Every attempt and its error is in `results/best/work/methods.log`.
