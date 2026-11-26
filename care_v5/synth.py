"""Step 3-4: synthetic training data made from the reference icons.

    .venv-train\\Scripts\\python -m care_v5.synth          (build + contact sheet)

Real icons are never training images. Every symbol picture is a new drawing
made from one of the symbol's reference icons (care_v5/data/references),
in one of two ways:

  A  "edit the picture"   the reference ink is made thicker or thinner,
                          turned, stretched, sheared and gently warped;
  B  "trace and redraw"   the reference outline is traced into polygons,
                          the corners are moved a little, and the shape is
                          redrawn (different geometry, same symbol);

then printed badly on purpose: shrunk to real icon sizes and enlarged
again, blurred, hard-thresholded, grey ink on off-white paper, noise, JPEG,
sometimes a sliver of a neighbouring icon.

"Not a care icon" (_other) pictures, five kinds:
  letters      letters, digits, short words, Chinese characters (system fonts)
  pictogram    other label marks: arrows, recycling arrows, star, heart, ...
  broken       half of a reference icon, or two icons touching
  scribble     random strokes and blobs
  (near-miss symbols - 30 vs 40, 1 dot vs 2 dots - are other classes of
   the vocabulary, so they are learned as different symbols, not as _other)

Pictogram kinds in TEST_PICTOGRAMS are never used for training: they are
drawn only for the "unseen marks" rejection test (evaluate.py).
"""
from __future__ import annotations

import csv
import math
import random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine.care.preprocess import normalise
from care_v5.vocab import CLASSES, ICONS

DATA = Path(__file__).parent / "data"
REF = DATA / "references"
C = 256
PER_SYMBOL = 800
PER_OTHER = 4800
SEED = 2026
FONT_DIR = Path("C:/Windows/Fonts")
FONTS = ["arial.ttf", "arialbd.ttf", "calibri.ttf", "calibrib.ttf", "verdana.ttf", "verdanab.ttf", "tahoma.ttf",
         "segoeui.ttf", "segoeuib.ttf", "times.ttf", "timesbd.ttf", "georgia.ttf", "georgiab.ttf", "consola.ttf",
         "impact.ttf", "trebuc.ttf", "pala.ttf", "cambriab.ttf", "bahnschrift.ttf", "constan.ttf"]
CJK_FONTS = ["msyh.ttc", "msyhbd.ttc", "simsun.ttc"]
ROUND = "OoQCcGDd0eUuSs8B"
WORDS = ["PINK", "VS", "XS", "SM", "MD", "LG", "XL", "RN", "CA", "%", "#", "M", "L", "S", "NY", "USA", "100",
         "57", "&", "®", "©", "™", "No", "ID", "EU", "UK", "FR", "DE"]
CJK = "棉聚酯纤维氨纶尼龙中国制造洗涤手洗不可漂白熨烫"
TRAIN_PICTOGRAMS = ["arrow", "double_arrow", "recycle", "star", "check", "plus", "hash", "hanger", "asterisk",
                    "diamond", "ce", "flag", "house", "smiley"]
TEST_PICTOGRAMS = ["heart", "tshirt", "lightning", "hexagon", "barcode", "sun", "drop", "leaf"]


# ----------------------------------------------------------- references

def load_references() -> dict[str, list[np.ndarray]]:
    """name -> list of reference ink maps (float32 C x C, ink = 1)."""
    refs: dict[str, list[np.ndarray]] = {}
    with open(DATA / "references.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            g = cv2.imread(str(REF / r["file"]), cv2.IMREAD_GRAYSCALE)
            refs.setdefault(r["name"], []).append(ink_map(g))
    return refs


def ink_map(gray: np.ndarray, size: int = C, margin: float = 0.1) -> np.ndarray:
    """Reference picture -> ink map: cropped to the ink, centred, size x size, ink = 1."""
    g = gray.astype(np.float32)
    paper, dark = float(np.percentile(g, 95)), float(g.min())
    ink = np.clip((paper - g) / max(paper - dark, 1), 0, 1)
    ys, xs = np.nonzero(ink > 0.35)
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = ink.shape
    side = int(max(h, w) / (1 - 2 * margin)) + 1
    canvas = np.zeros((side, side), np.float32)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = ink
    out = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_CUBIC)
    return np.clip(out, 0, 1)


# ------------------------------------------------------------ way A / B

def _stroke(ink: np.ndarray, rng: random.Random) -> np.ndarray:
    r = rng.random()
    if r < 0.3:
        k = rng.choice([3, 5, 7])
        return cv2.dilate(ink, np.ones((k, k), np.uint8))           # bolder
    if r < 0.5:
        return cv2.erode(ink, np.ones((3, 3), np.uint8), iterations=rng.randint(1, 2))  # thinner
    return ink


def _affine(ink: np.ndarray, rng: random.Random, strength: float = 1.0) -> np.ndarray:
    ang = rng.uniform(-4, 4) * strength
    sx, sy = 1 + rng.uniform(-0.13, 0.13) * strength, 1 + rng.uniform(-0.13, 0.13) * strength
    sh = rng.uniform(-0.09, 0.09) * strength
    M = cv2.getRotationMatrix2D((C / 2, C / 2), ang, 1.0)
    A = np.array([[sx, sh], [0, sy]], np.float32)
    M2 = np.hstack([M[:, :2] @ A, M[:, 2:]]).astype(np.float32)
    M2[:, 2] += np.array([C / 2, C / 2]) - M2[:, :2] @ np.array([C / 2, C / 2])
    M2[:, 2] += [rng.uniform(-6, 6), rng.uniform(-6, 6)]
    return cv2.warpAffine(ink, M2, (C, C), flags=cv2.INTER_LINEAR, borderValue=0)


def _elastic(ink: np.ndarray, rng: random.Random, amp: float) -> np.ndarray:
    nr = np.random.default_rng(rng.randint(0, 2 ** 31))
    dx = cv2.GaussianBlur(nr.uniform(-1, 1, (C, C)).astype(np.float32), (0, 0), 22) * amp * 22
    dy = cv2.GaussianBlur(nr.uniform(-1, 1, (C, C)).astype(np.float32), (0, 0), 22) * amp * 22
    gx, gy = np.meshgrid(np.arange(C, dtype=np.float32), np.arange(C, dtype=np.float32))
    return cv2.remap(ink, gx + dx, gy + dy, cv2.INTER_LINEAR, borderValue=0)


def way_a(ref: np.ndarray, rng: random.Random) -> np.ndarray:
    ink = _stroke(ref, rng)
    ink = _affine(ink, rng)
    if rng.random() < 0.6:
        ink = _elastic(ink, rng, rng.uniform(0.3, 1.0))
    return ink


def way_b(ref: np.ndarray, rng: random.Random) -> np.ndarray:
    """Trace the outline into polygons, move the corners a little, redraw."""
    bw = (ref > 0.5).astype(np.uint8)
    contours, hier = cv2.findContours(bw, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return way_a(ref, rng)
    eps, jit = rng.uniform(0.4, 2.2), rng.uniform(0.0, 1.6)
    parent = hier[0][:, 3]

    def depth(i):
        d = 0
        while parent[i] >= 0:
            i, d = parent[i], d + 1
        return d

    out = np.zeros((C, C), np.uint8)
    # paint from the outside in: even depth = ink, odd depth = hole, so a
    # number inside a tub (ink inside a hole) is painted after the hole
    for i in sorted(range(len(contours)), key=depth):
        poly = cv2.approxPolyDP(contours[i], eps, True).reshape(-1, 2).astype(np.float32)
        poly += np.array([[rng.uniform(-jit, jit), rng.uniform(-jit, jit)] for _ in poly], np.float32)
        cv2.fillPoly(out, [poly.round().astype(np.int32)], 1 if depth(i) % 2 == 0 else 0, lineType=cv2.LINE_AA)
    ink = out.astype(np.float32)
    ink = _stroke(ink, rng)
    return _affine(ink, rng, 0.8)


# ------------------------------------------------------------ printing

def print_badly(ink: np.ndarray, rng: random.Random) -> np.ndarray:
    """Ink map -> grey picture (white paper, dark ink) like a small printed icon."""
    a = np.clip(ink, 0, 1)
    if rng.random() < 0.06:  # sliver of a neighbouring icon at one side
        x = rng.choice([rng.randint(0, 10), rng.randint(C - 11, C - 1)])
        cv2.line(a, (x, rng.randint(40, 110)), (x, rng.randint(150, 220)), 1.0, rng.randint(4, 10))
    tgt = rng.choice([28, 34, 40, 48, 56, 64, 80, 100, 128, 160])
    small = cv2.resize(a, (tgt, tgt), interpolation=rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR]))
    if rng.random() < 0.5:
        small = cv2.GaussianBlur(small, (0, 0), rng.uniform(0.3, 1.0))
    if tgt >= 40 and rng.random() < 0.25:
        small = (small > rng.uniform(0.3, 0.6)).astype(np.float32)
    ink_tone, paper = rng.randint(0, 80), rng.randint(215, 255)
    g = paper - small * (paper - ink_tone)
    g += np.random.default_rng(rng.randint(0, 2 ** 31)).normal(0, rng.uniform(0, 9), g.shape)
    g = np.clip(g, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        ok, buf = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 85)])
        g = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return g


def symbol_picture(refs: list[np.ndarray], rng: random.Random) -> np.ndarray:
    ref = rng.choice(refs)
    ink = way_a(ref, rng) if rng.random() < 0.5 else way_b(ref, rng)
    return print_badly(ink, rng)


# ------------------------------------------------------- not care icons

def _font(name: str, size: int):
    try:
        return ImageFont.truetype(str(FONT_DIR / name), size)
    except OSError:
        return ImageFont.load_default()


def _pil_ink(img: Image.Image) -> np.ndarray:
    a = 1 - np.array(img, np.float32) / 255
    ys, xs = np.nonzero(a > 0.3)
    if not len(xs):
        return np.zeros((C, C), np.float32)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape
    side = int(max(h, w) / 0.8) + 1
    canvas = np.zeros((side, side), np.float32)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = a
    return cv2.resize(canvas, (C, C), interpolation=cv2.INTER_AREA)


def letters(rng: random.Random) -> np.ndarray:
    img = Image.new("L", (C * 2, C), 255)
    d = ImageDraw.Draw(img)
    r = rng.random()
    if r < 0.45:
        txt, font = rng.choice(ROUND), _font(rng.choice(FONTS), rng.randint(150, 220))
    elif r < 0.8:
        txt, font = rng.choice(WORDS), _font(rng.choice(FONTS), rng.randint(90, 170))
    else:
        txt = "".join(rng.choice(CJK) for _ in range(rng.randint(1, 2)))
        font = _font(rng.choice(CJK_FONTS), rng.randint(110, 180))
    d.text((20, 10), txt, fill=0, font=font)
    return _pil_ink(img)


def pictogram(kind: str, rng: random.Random) -> np.ndarray:
    img = Image.new("L", (C, C), 255)
    d = ImageDraw.Draw(img)
    w = rng.randint(8, 20)
    cx, cy, R = C / 2, C / 2, rng.uniform(80, 110)
    j = lambda v: v + rng.uniform(-8, 8)

    def arrow(x0, y0, x1, y1):
        d.line([x0, y0, x1, y1], fill=0, width=w)
        a = math.atan2(y1 - y0, x1 - x0)
        for s in (2.6, -2.6):
            d.line([x1, y1, x1 + 45 * math.cos(a + s), y1 + 45 * math.sin(a + s)], fill=0, width=w)

    if kind == "arrow":
        a = rng.uniform(0, 2 * math.pi)
        arrow(cx - R * math.cos(a), cy - R * math.sin(a), cx + R * math.cos(a), cy + R * math.sin(a))
    elif kind == "double_arrow":
        arrow(cx, cy, cx + R, cy) if rng.random() < 0.5 else arrow(cx, cy, cx, cy - R)
        arrow(cx, cy, cx - R, cy) if rng.random() < 0.5 else arrow(cx, cy, cx, cy + R)
    elif kind == "recycle":
        for k in range(3):
            a0 = k * 2 * math.pi / 3 + rng.uniform(-0.1, 0.1)
            d.arc([cx - R, cy - R, cx + R, cy + R], math.degrees(a0) + 15, math.degrees(a0) + 100, fill=0, width=w)
            a1 = a0 + math.radians(100)
            x1, y1 = cx + R * math.cos(a1), cy + R * math.sin(a1)
            d.polygon([(x1, y1), (x1 + 30 * math.cos(a1 - 1.2), y1 + 30 * math.sin(a1 - 1.2)),
                       (x1 + 30 * math.cos(a1 + 2.2), y1 + 30 * math.sin(a1 + 2.2))], fill=0)
    elif kind == "star":
        pts = [(cx + (R if i % 2 == 0 else R * 0.42) * math.cos(-math.pi / 2 + i * math.pi / 5),
                cy + (R if i % 2 == 0 else R * 0.42) * math.sin(-math.pi / 2 + i * math.pi / 5)) for i in range(10)]
        d.polygon(pts, fill=0 if rng.random() < 0.5 else None, outline=0, width=w)
    elif kind == "check":
        d.line([j(cx - R), j(cy), j(cx - R * 0.3), j(cy + R * 0.7), j(cx + R), j(cy - R * 0.8)], fill=0, width=w + 6)
    elif kind == "plus":
        d.line([cx - R, cy, cx + R, cy], fill=0, width=w + 8)
        d.line([cx, cy - R, cx, cy + R], fill=0, width=w + 8)
    elif kind == "hash":
        for o in (-0.35, 0.35):
            d.line([cx + o * R + 15, cy - R, cx + o * R - 15, cy + R], fill=0, width=w)
            d.line([cx - R, cy + o * R, cx + R, cy + o * R], fill=0, width=w)
    elif kind == "hanger":
        d.arc([cx - 25, cy - R, cx + 25, cy - R + 50], 180, 90, fill=0, width=w)
        d.line([cx, cy - R + 50, cx - R, cy + R * 0.6, cx + R, cy + R * 0.6, cx, cy - R + 50], fill=0, width=w)
    elif kind == "asterisk":
        for k in range(rng.choice([3, 4])):
            a = k * math.pi / rng.choice([3, 4])
            d.line([cx - R * math.cos(a), cy - R * math.sin(a), cx + R * math.cos(a), cy + R * math.sin(a)], fill=0, width=w)
    elif kind == "diamond":
        d.polygon([(cx, cy - R), (cx + R * 0.8, cy), (cx, cy + R), (cx - R * 0.8, cy)], outline=0, width=w,
                  fill=0 if rng.random() < 0.3 else None)
    elif kind == "ce":
        d.text((10, 30), rng.choice(["CE", "UKCA", "FSC", "OEKO"]), fill=0, font=_font(rng.choice(FONTS), rng.randint(90, 150)))
    elif kind == "flag":
        d.line([cx - R * 0.7, cy + R, cx - R * 0.7, cy - R], fill=0, width=w)
        d.polygon([(cx - R * 0.7, cy - R), (cx + R, cy - R * 0.6), (cx - R * 0.7, cy - R * 0.1)], fill=0)
    elif kind == "house":
        d.line([cx - R, cy - 5, cx, cy - R, cx + R, cy - 5], fill=0, width=w)
        d.rectangle([cx - R * 0.7, cy - 5, cx + R * 0.7, cy + R], outline=0, width=w)
    elif kind == "smiley":
        d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=0, width=w)
        d.ellipse([cx - 40, cy - 40, cx - 18, cy - 18], fill=0)
        d.ellipse([cx + 18, cy - 40, cx + 40, cy - 18], fill=0)
        d.arc([cx - 55, cy - 30, cx + 55, cy + 60], 20, 160, fill=0, width=w)
    elif kind == "heart":
        d.ellipse([cx - R, cy - R * 0.7, cx, cy + R * 0.2], fill=0)
        d.ellipse([cx, cy - R * 0.7, cx + R, cy + R * 0.2], fill=0)
        d.polygon([(cx - R * 0.97, cy - R * 0.1), (cx + R * 0.97, cy - R * 0.1), (cx, cy + R)], fill=0)
    elif kind == "tshirt":
        d.polygon([(cx - R * 0.4, cy - R), (cx - R, cy - R * 0.6), (cx - R * 0.75, cy - R * 0.2), (cx - R * 0.5, cy - R * 0.4),
                   (cx - R * 0.5, cy + R), (cx + R * 0.5, cy + R), (cx + R * 0.5, cy - R * 0.4), (cx + R * 0.75, cy - R * 0.2),
                   (cx + R, cy - R * 0.6), (cx + R * 0.4, cy - R)], outline=0, width=w)
    elif kind == "lightning":
        d.polygon([(cx + 10, cy - R), (cx - R * 0.6, cy + 10), (cx - 5, cy + 10), (cx - 20, cy + R),
                   (cx + R * 0.6, cy - 15), (cx + 5, cy - 15)], fill=0)
    elif kind == "hexagon":
        d.polygon([(cx + R * math.cos(k * math.pi / 3), cy + R * math.sin(k * math.pi / 3)) for k in range(6)],
                  outline=0, width=w)
    elif kind == "barcode":
        x = cx - R
        while x < cx + R:
            bw = rng.choice([4, 6, 10, 14])
            d.rectangle([x, cy - R * 0.7, x + bw, cy + R * 0.7], fill=0)
            x += bw + rng.choice([5, 8, 12])
    elif kind == "sun":
        d.ellipse([cx - R * 0.4, cy - R * 0.4, cx + R * 0.4, cy + R * 0.4], fill=0)
        for k in range(8):
            a = k * math.pi / 4
            d.line([cx + R * 0.55 * math.cos(a), cy + R * 0.55 * math.sin(a), cx + R * math.cos(a), cy + R * math.sin(a)],
                   fill=0, width=w)
    elif kind == "drop":
        d.ellipse([cx - R * 0.6, cy - R * 0.1, cx + R * 0.6, cy + R], outline=0, width=w)
        d.line([cx - R * 0.55, cy + R * 0.2, cx, cy - R, cx + R * 0.55, cy + R * 0.2], fill=0, width=w)
    elif kind == "leaf":
        d.chord([cx - R, cy - R * 0.5, cx + R, cy + R * 1.2], 200, 340, outline=0, width=w)
        d.chord([cx - R, cy - R * 1.2, cx + R, cy + R * 0.5], 20, 160, outline=0, width=w)
        d.line([cx - R * 0.9, cy + R * 0.1, cx + R * 0.9, cy - R * 0.1], fill=0, width=max(4, w // 2))
    return _pil_ink(img)


def broken(refs: dict[str, list[np.ndarray]], rng: random.Random) -> np.ndarray:
    a = rng.choice(refs[rng.choice(ICONS)])
    if rng.random() < 0.55:  # keep a clear part (40-55 %) of the icon
        f = rng.uniform(0.4, 0.55)
        side = rng.choice("lrtb")
        m = np.zeros_like(a)
        k = int(C * f)
        if side == "l":
            m[:, :k] = 1
        elif side == "r":
            m[:, C - k:] = 1
        elif side == "t":
            m[:k] = 1
        else:
            m[C - k:] = 1
        return _pil_like(a * m)
    b = rng.choice(refs[rng.choice(ICONS)])  # two icons touching side by side
    both = np.hstack([a[:, 20:C - 20], b[:, 20:C - 20]])
    return _pil_like(both)


def _pil_like(ink: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(ink > 0.3)
    if not len(xs):
        return np.zeros((C, C), np.float32)
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = ink.shape
    side = int(max(h, w) / 0.8) + 1
    canvas = np.zeros((side, side), np.float32)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = ink
    return cv2.resize(canvas, (C, C), interpolation=cv2.INTER_AREA)


def scribble(rng: random.Random) -> np.ndarray:
    img = Image.new("L", (C, C), 255)
    d = ImageDraw.Draw(img)
    for _ in range(rng.randint(1, 4)):
        if rng.random() < 0.5:
            pts = [(rng.uniform(30, 226), rng.uniform(30, 226)) for _ in range(rng.randint(3, 7))]
            d.line(pts, fill=0, width=rng.randint(6, 18), joint="curve")
        else:
            x, y, r = rng.uniform(60, 196), rng.uniform(60, 196), rng.uniform(15, 60)
            d.ellipse([x - r, y - r * rng.uniform(0.5, 1.5), x + r, y + r], fill=0)
    return _pil_ink(img)


def other_picture(refs, rng: random.Random, kinds=TRAIN_PICTOGRAMS) -> tuple[np.ndarray, str]:
    r = rng.random()
    if r < 0.40:
        ink, kind = letters(rng), "letters"
    elif r < 0.70:
        kind = "pictogram"
        ink = pictogram(rng.choice(kinds), rng)
    elif r < 0.88:
        ink, kind = broken(refs, rng), "broken"
    else:
        ink, kind = scribble(rng), "scribble"
    ink = _affine(_stroke(ink, rng), rng, 0.7)
    return print_badly(ink, rng), kind


# ------------------------------------------------------------- dataset

def _job(args):
    cls, n, seed = args
    rng = random.Random(seed)
    refs = load_references()
    xs, kinds = [], []
    for _ in range(n):
        if cls == len(ICONS):
            g, kind = other_picture(refs, rng)
        else:
            g, kind = symbol_picture(refs[ICONS[cls]], rng), "symbol"
        xs.append((normalise(g) * 255).astype(np.uint8))
        kinds.append(kind)
    return cls, np.stack(xs), kinds


def build(regen: bool = False):
    """(x uint8 [n,64,64] ink=255, y, kind, split) with split 0=train 1=val 2=test (80/10/10 per class)."""
    f = DATA / "synthetic.npz"
    if f.exists() and not regen:
        z = np.load(f, allow_pickle=False)
        return z["x"], z["y"], z["kind"], z["split"]
    jobs = []
    for c in range(len(CLASSES)):
        n = PER_OTHER if c == len(ICONS) else PER_SYMBOL
        for part in range(4):
            jobs.append((c, n // 4, SEED * 1000 + c * 10 + part))
    with Pool(10) as pool:
        res = pool.map(_job, jobs)
    xs, ys, ks = [], [], []
    for c, x, k in res:
        xs.append(x)
        ys.append(np.full(len(x), c, np.int64))
        ks += k
    x, y, kind = np.concatenate(xs), np.concatenate(ys), np.array(ks)
    split = np.zeros(len(y), np.int64)
    rng = np.random.default_rng(SEED)
    for c in np.unique(y):
        idx = rng.permutation(np.nonzero(y == c)[0])
        n = len(idx)
        split[idx[int(0.8 * n):int(0.9 * n)]] = 1
        split[idx[int(0.9 * n):]] = 2
    np.savez_compressed(f, x=x, y=y, kind=kind, split=split)
    return x, y, kind, split


def unseen_marks(n: int = 1200, seed: int = 99) -> np.ndarray:
    """Pictograms of kinds never used in training (rejection test)."""
    rng = random.Random(seed)
    return np.stack([(normalise(print_badly(_affine(_stroke(pictogram(rng.choice(TEST_PICTOGRAMS), rng), rng), rng, 0.7),
                                            rng)) * 255).astype(np.uint8) for _ in range(n)])


def contact_sheet(x, y, out: Path, per: int = 10):
    rng = np.random.default_rng(1)
    rows = []
    for c, name in enumerate(CLASSES):
        idx = rng.choice(np.nonzero(y == c)[0], per, replace=False)
        tiles = [cv2.copyMakeBorder(255 - x[i], 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=170) for i in idx]
        lab = np.full((66, 230), 255, np.uint8)
        cv2.putText(lab, name[:30], (3, 38), cv2.FONT_HERSHEY_PLAIN, 0.95, 0, 1)
        rows.append(np.hstack([lab] + tiles))
    cv2.imwrite(str(out), np.vstack(rows))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--regen", action="store_true")
    a = ap.parse_args()
    x, y, kind, split = build(a.regen)
    print("images", x.shape, "classes", len(CLASSES), "train/val/test", [(split == s).sum() for s in range(3)])
    contact_sheet(x, y, DATA / "synthetic_sheet.png")
