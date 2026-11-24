"""Ground truth for drawn (outlined) label icons.

1. cut every icon-sized shape from the outlined artworks (no model filter,
   so letters and logos are included as `_other` test cases),
2. sort them by the model's first guess onto contact sheets,
3. a person checks each sheet and lists the tiles that are wrong in
   CORRECTIONS below; the result is written to data/real/drawn_labels.csv.

    .venv-train\\Scripts\\python -m care_icons.label_drawn sheets
    .venv-train\\Scripts\\python -m care_icons.label_drawn write
"""
from __future__ import annotations

import csv
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

from engine.care import classifier
from engine.care.extract import artwork_drawn_icons
from engine.care.names import NAMES, canon
from care_icons.dump_real import sheet

ROOT = Path(__file__).parent / "data" / "real"
OUT = ROOT / "art_drawn"

# tile corrections after looking at the sheets: {file name: true name}
# (written with the codes in use on 2026-11-23; canon() maps them to the current GINETEX codes)
CORRECTIONS: dict[str, str] = {
    # checked by eye on the sheets 2026-11-23: 52 letter O/o taken for an empty circle (prof_any);
    # 5 US-style oval do-not-dry-clean icons taken for non-icons
    "SW02132230W_b20_r0_c4_UNK_draw.png": "prof_dry_not",
    "SW02132230W_b25_r1_c0_UNK_draw.png": "_other",
    "SW02132230W_b25_r1_c3_UNK_draw.png": "_other",
    "SW02132230W_b26_r2_c0_UNK_draw.png": "_other",
    "SW02132230W_b26_r2_c3_UNK_draw.png": "_other",
    "SW02132230W_b40_r0_c4_UNK_draw.png": "prof_dry_not",
    "SW02132230W_b45_r2_c0_UNK_draw.png": "_other",
    "SW02132230W_b45_r2_c3_UNK_draw.png": "_other",
    "SW02132230W_b46_r1_c0_UNK_draw.png": "_other",
    "SW02132230W_b46_r1_c3_UNK_draw.png": "_other",
    "SW02132230W_b4_r1_c0_UNK_draw.png": "_other",
    "SW02132230W_b4_r1_c3_UNK_draw.png": "_other",
    "SW02132230W_b59_r0_c4_UNK_draw.png": "prof_dry_not",
    "SW02132230W_b5_r2_c0_UNK_draw.png": "_other",
    "SW02132230W_b5_r2_c3_UNK_draw.png": "_other",
    "SW02132230W_b60_r0_c4_UNK_draw.png": "prof_dry_not",
    "SW02132230W_b71_r1_c1_UNK_draw.png": "_other",
    "SW02182859W_b0_r0_c1_UNK_draw.png": "_other",
    "SW02182859W_b0_r0_c4_UNK_draw.png": "_other",
    "SW02182859W_b3_r1_c1_UNK_draw.png": "_other",
    "SW02182859W_b4_r0_c1_UNK_draw.png": "_other",
    "SW02185207W_b10_r0_c2_UNK_draw.png": "_other",
    "SW02185207W_b15_r0_c2_UNK_draw.png": "_other",
    "SW02185207W_b19_r0_c2_UNK_draw.png": "_other",
    "SW02185207W_b23_r0_c2_UNK_draw.png": "_other",
    "SW02185207W_b29_r0_c1_UNK_draw.png": "_other",
    "SW02185207W_b31_r0_c2_UNK_draw.png": "_other",
    "SW02185207W_b31_r0_c3_UNK_draw.png": "_other",
    "SW02185207W_b31_r0_c9_UNK_draw.png": "_other",
    "SW02185207W_b3_r0_c2_UNK_draw.png": "_other",
    "SW02185435W_b10_r0_c4_UNK_draw.png": "prof_dry_not",
    "SW02185435W_b7_r0_c2_UNK_draw.png": "_other",
    "SW02185459W_b0_r0_c1_UNK_draw.png": "_other",
    "SW02185459W_b0_r0_c4_UNK_draw.png": "_other",
    "SW02185459W_b1_r0_c4_UNK_draw.png": "_other",
    "SW02185459W_b1_r0_c8_UNK_draw.png": "_other",
    "SW02185459W_b3_r2_c1_UNK_draw.png": "_other",
    "SW02185459W_b6_r0_c1_UNK_draw.png": "_other",
    "SW02187580W_b0_r0_c1_UNK_draw.png": "_other",
    "SW02187580W_b0_r0_c4_UNK_draw.png": "_other",
    "SW02187580W_b24_r0_c4_UNK_draw.png": "_other",
    "SW02187580W_b24_r1_c1_UNK_draw.png": "_other",
    "SW02187580W_b2_r1_c1_UNK_draw.png": "_other",
    "SW02191004W_b0_r0_c1_UNK_draw.png": "_other",
    "SW02191004W_b0_r0_c4_UNK_draw.png": "_other",
    "SW02191004W_b2_r1_c1_UNK_draw.png": "_other",
    "SW02191172W_b11_r0_c1_UNK_draw.png": "_other",
    "SW02191172W_b1_r0_c1_UNK_draw.png": "_other",
    "SW02191172W_b1_r0_c4_UNK_draw.png": "_other",
    "SW02191273W_b27_r0_c1_UNK_draw.png": "_other",
    "SW02191273W_b28_r0_c2_UNK_draw.png": "_other",
    "SW02191273W_b28_r0_c3_UNK_draw.png": "_other",
    "SW02191273W_b28_r0_c9_UNK_draw.png": "_other",
    "SW02191274W_b30_r0_c1_UNK_draw.png": "_other",
    "SW02191274W_b31_r0_c2_UNK_draw.png": "_other",
    "SW02191274W_b31_r0_c3_UNK_draw.png": "_other",
    "SW02191274W_b31_r0_c9_UNK_draw.png": "_other",
}


def cut():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.png"):
        f.unlink()
    files = []
    for art in sorted(glob.glob("*/Artwork/*.pdf")):
        wo = Path(art).stem[:11]
        for bi, b in enumerate(artwork_drawn_icons(art)):
            for ic in b.icons:
                name = f"{wo}_b{bi}_r{ic.row}_c{ic.col}_UNK_draw.png"
                cv2.imwrite(str(OUT / name), ic.image)
                files.append(OUT / name)
    return files


def sheets():
    files = cut()
    probs, _, classes = classifier.predict([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in files])
    guess = [classes[i] for i in probs.argmax(1)]
    rows = []
    for name in sorted(set(guess)):
        ps = [p for p, g in zip(files, guess) if g == name]
        sheet(ps, ROOT / f"drawn_{name}.png", cols=20)
        print(f"{name:24s} {len(ps):4d} -> drawn_{name}.png")
        rows += [(p.name, name) for p in ps]
    with open(ROOT / "drawn_guesses.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "guess"])
        w.writerows(rows)


def write():
    with open(ROOT / "drawn_guesses.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    by_guess: dict[str, list[str]] = {}
    for r in rows:
        by_guess.setdefault(r["guess"], []).append(r["file"])
    out = []
    for r in rows:
        name = canon(CORRECTIONS.get(r["file"], r["guess"]))
        assert name in NAMES, name
        out.append({"file": r["file"], "name": name, "guess": canon(r["guess"])})
    with open(ROOT / "drawn_labels.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "name", "guess"])
        w.writeheader()
        w.writerows(out)
    print(f"wrote {len(out)} labels, {sum(1 for o in out if o['name'] != o['guess'])} corrected")


if __name__ == "__main__":
    {"sheets": sheets, "write": write}[sys.argv[1]]()
