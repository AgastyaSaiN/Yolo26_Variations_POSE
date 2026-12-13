"""Builds a test set of COCO val2017 pictures WITH PERSON KEYPOINT labels (Ultralytics label files: class x y w h then 17 x (x y visibility)).
Downloads the label zip once (39 MB), picks N pictures that contain people (fixed random subset), downloads those pictures.

    python lib/make_coco_testset.py --out data/coco_pose500 --n 500
"""
import argparse, random, shutil, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--labels-zip", default="", help="coco2017labels-pose.zip if you already have it (else it is downloaded)")
a = ap.parse_args()
out = Path(a.out)
(out / "images/val").mkdir(parents=True, exist_ok=True); (out / "labels/val").mkdir(parents=True, exist_ok=True)
zp = Path(a.labels_zip) if a.labels_zip else out / "coco2017labels-pose.zip"
if not zp.exists():
    urllib.request.urlretrieve("https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels-pose.zip", zp)
z = zipfile.ZipFile(zp)
names = sorted(n for n in z.namelist() if "/labels/val2017/" in n and n.endswith(".txt"))
good = [n for n in names if z.read(n).strip()]                      # pictures with at least one person
random.Random(0).shuffle(good)
good = good[:a.n]

def get(n):
    stem = Path(n).stem
    f = out / "images/val" / f"{stem}.jpg"
    if not f.exists():
        urllib.request.urlretrieve(f"http://images.cocodataset.org/val2017/{stem}.jpg", f)
    (out / "labels/val" / f"{stem}.txt").write_bytes(z.read(n))

with ThreadPoolExecutor(8) as ex:
    list(ex.map(get, good))
print(len(list((out / "images/val").glob("*.jpg"))), "pictures with keypoint labels in", out)
