"""How a pose model is drawn: keypoint names, one colour per keypoint, and the skeleton. Nothing here is tied to a particular object.

The keypoint ORDER of the .pt is never changed: keypoint i of every converted model is keypoint i of the .pt.

Where the values come from (first one found wins, per item):
  1. a file next to the model with the same name, e.g. put_pt_files_here/best.yaml
  2. whatever is stored inside the .pt
  3. drawing defaults: the Ultralytics colours (a different one per keypoint); a skeleton only for the 17-keypoint person layout

Format of the .yaml file (all entries optional, keypoint numbers count from 0, colours are [red, green, blue]):
    kpt_names:  [first, second, third]
    skeleton:   [[0, 1], [1, 2]]
    kpt_colors: [[255, 0, 0], [0, 255, 0], [0, 0, 255]]
    limb_colors: [[255, 255, 0], [0, 255, 255]]
"""
import json
from pathlib import Path

KEYS = {"kpt_names": ("kpt_names", "keypoint_names"), "skeleton": ("skeleton",), "kpt_colors": ("kpt_colors", "kpt_color", "keypoint_colors"),
        "limb_colors": ("limb_colors", "limb_color", "skeleton_colors")}

# the Ultralytics palette (RGB): keypoint i gets colour i
PALETTE = ["042AFF", "0BDBEB", "F3F3F3", "00DFB7", "111F68", "FF6FDD", "FF444F", "CCED00", "00F344", "BD00FF",
           "00B4FF", "DD00BA", "00FFFF", "26C000", "01FFB3", "7D24FF", "7B0068", "FF1B6C", "FC6D2F", "A2FF0B"]

# 17-keypoint person layout, as Ultralytics draws it (colours RGB)
_G, _O, _B, _P = [0, 255, 0], [255, 128, 0], [51, 153, 255], [255, 51, 255]
PERSON_SKELETON = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7], [6, 8], [7, 9], [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]]
PERSON_KPT_COLORS = [_G] * 5 + [_B, _O] * 3 + [_B, _O] * 3
PERSON_LIMB_COLORS = [_B] * 4 + [_P] * 3 + [_B, _O, _B, _O, _B] + [_G] * 7


def _plain(v):
    """tensors / arrays / tuples -> plain lists."""
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _pick(source, names):
    for n in names:
        v = source.get(n) if isinstance(source, dict) else getattr(source, n, None)
        if v is not None and not callable(v):
            return _plain(v)
    return None


def clean(style, K):
    """Keep only entries that fit K keypoints. Returns (style, notes)."""
    out, notes = {}, []
    names = style.get("kpt_names")
    if isinstance(names, dict):                               # Ultralytics stores {class number: [names]}
        names = next(iter(names.values()), None)
    if names:
        if len(names) == K:
            out["kpt_names"] = [str(n) for n in names]
        else:
            notes.append(f"kpt_names has {len(names)} entries for {K} keypoints: ignored")
    sk = style.get("skeleton")
    if sk:
        try:
            pairs = [[int(a), int(b)] for a, b in sk]
            flat = [i for p in pairs for i in p]
            if min(flat) >= 1 and max(flat) == K:             # written counting from 1 (COCO style)
                pairs = [[a - 1, b - 1] for a, b in pairs]
                notes.append("skeleton counts from 1: converted to counting from 0")
            if all(0 <= i < K for p in pairs for i in p):
                out["skeleton"] = pairs
            else:
                notes.append(f"skeleton names a keypoint outside 0..{K - 1}: ignored")
        except (TypeError, ValueError):
            notes.append("skeleton is not a list of [a, b] pairs: ignored")
    for key, n in (("kpt_colors", K), ("limb_colors", len(out.get("skeleton", [])))):
        v = style.get(key)
        if v:
            if len(v) >= n and all(isinstance(c, list) and len(c) == 3 for c in v):
                out[key] = [[int(x) for x in c] for c in v]
            else:
                notes.append(f"{key} needs {n} colours of 3 numbers: ignored")
    return out, notes


def _simple_yaml(text):
    """For Python installations without a yaml module: 'key: [..]' on one line, or 'key:' followed by '- ...' lines."""
    def value(t):
        t = t.strip()
        try:
            return json.loads(t)
        except ValueError:
            if t.startswith("[") and t.endswith("]"):
                return [value(x) for x in t[1:-1].split(",") if x.strip()]
            return t.strip("'\"")
    out, key = {}, None
    for line in text.splitlines():
        line = line.split("#")[0].rstrip()
        if not line.strip():
            continue
        if line.lstrip().startswith("- ") and key:
            out.setdefault(key, []).append(value(line.lstrip()[2:]))
        elif ":" in line and not line[0].isspace():
            key, rest = line.split(":", 1)
            key = key.strip()
            if rest.strip():
                out[key] = value(rest)
                key = None
        else:
            raise ValueError(f"cannot read this line without the yaml module (write each list on one line, like  skeleton: [[0, 1], [1, 2]] ): {line.strip()}")
    return out


def read_yaml(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    try:
        import yaml
        d = yaml.safe_load(text) or {}
    except ImportError:
        d = _simple_yaml(text)
    return {k: _pick(d, names) for k, names in KEYS.items() if _pick(d, names) is not None}


def from_model(yolo, pt_path, K):
    """For step 1: collect the style from the .yaml next to the .pt and from the .pt itself. Returns (style, notes)."""
    found, notes = {}, []
    side = Path(pt_path).with_suffix(".yaml")
    if side.exists():
        found.update(read_yaml(side))
        notes.append(f"read {side.name}")
    net = yolo.model
    ckpt = getattr(yolo, "ckpt", None) or {}
    for source in (net, getattr(net, "yaml", {}), net.model[-1], ckpt, ckpt.get("train_args", {}) if isinstance(ckpt, dict) else {}):
        for key, names in KEYS.items():
            if key not in found:
                v = _pick(source, names)
                if v:
                    found[key] = v
                    notes.append(f"{key} found in the .pt")
    style, more = clean(found, K)
    return style, notes + more


def resolve(style, K):
    """For drawing: fill the gaps with the defaults. Colours come back as BGR (OpenCV)."""
    style = style or {}
    skeleton = style.get("skeleton")
    person = K == 17 and skeleton is None
    if skeleton is None:
        skeleton = PERSON_SKELETON if K == 17 else []
    hexrgb = [[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in PALETTE]
    kc = style.get("kpt_colors") or (PERSON_KPT_COLORS if K == 17 else [hexrgb[i % len(hexrgb)] for i in range(K)])
    lc = style.get("limb_colors") or (PERSON_LIMB_COLORS if person else [kc[b] for _, b in skeleton])
    return skeleton, [tuple(c[::-1]) for c in kc], [tuple(c[::-1]) for c in lc]
