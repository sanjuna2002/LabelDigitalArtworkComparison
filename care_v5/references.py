"""Step 1-2: build the named reference set (GINETEX + ITL).

    .venv-train\\Scripts\\python -m care_v5.references

GINETEX: the 38 icons of the symbol table (page 15 of the GINETEX booklet,
care_v5/data/ginetex/Textile_care_symbols_en.pdf) are cut out at 600 dpi.
The table is printed sideways, so each icon is turned upright. Names follow
the table position (vocab.GINETEX_ORDER).

ITL: a small selection of the real icons cut from the sample work orders and
artworks (care_icons/data/real, names from care_icons/real_gt.py: care set
code + symbol system + column, drawn icons checked by eye). One reference
per symbol, symbol system and source (work order picture / care-font
character), and up to two per symbol for drawn label icons, taken from as
few work orders as possible. The work orders used are listed so the
evaluation can also report a score on the other work orders only.

Writes care_v5/data/references/<name>/<source>_<n>.png, references.csv and
a contact sheet (references_sheet.png) for checking the names by eye.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from care_icons import real_gt
from care_v5.vocab import GINETEX_ORDER, ICONS

DATA = Path(__file__).parent / "data"
OUT = DATA / "references"
GINETEX_PDF = DATA / "ginetex" / "Textile_care_symbols_en.pdf"
PAT = re.compile(r"(SW\d+W)_[sb]\d+_r\d+_c\d+_([A-Z]+)")


def ginetex_icons(dpi: int = 600) -> list[tuple[str, np.ndarray]]:
    page = pymupdf.open(GINETEX_PDF)[14]
    boxes = [g["rect"] for g in page.get_drawings()
             if g.get("fill") and all(c > 0.95 for c in g["fill"]) and 12 < g["rect"].width < 40
             and 12 < g["rect"].height < 40]
    # the table is printed sideways: a category is one value of y, icons run along x
    rows = defaultdict(list)
    for r in boxes:
        rows[round(r.y0 / 10)].append(r)
    by_y = sorted(rows.values(), key=lambda rs: -rs[0].y0)  # wash is lowest on the page
    out = []
    for cat, rs in zip(("wash", "bleach", "dry", "iron", "professional"), by_y):
        rs.sort(key=lambda r: r.x0)
        names = GINETEX_ORDER[cat]
        assert len(rs) == len(names), (cat, len(rs))
        for name, r in zip(names, rs):
            clip = pymupdf.Rect(r.x0 + 1.6, r.y0 + 1.6, r.x1 - 1.6, r.y1 - 1.6)
            pix = page.get_pixmap(dpi=dpi, clip=clip)
            bgr = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3][:, :, ::-1].copy()
            colour = bgr.max(2).astype(int) - bgr.min(2).astype(int) > 60  # blue background at the corners
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            gray[colour] = 255
            gray[gray > 185] = 255  # light grey highlight behind some table icons
            out.append((name, cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)))
    return out


def itl_choices():
    """(name, source, system, wo, path) for the chosen ITL references."""
    cands = []  # (key, wo, path, name, source, system)
    for kind, source in (("wo", "itl_wo"), ("art_font", "itl_font")):
        for p, name in real_gt.items(kind):
            m = PAT.match(p.stem)
            cands.append(((name, source, m.group(2)), m.group(1), p, name, source, m.group(2)))
    drawn = [(p, n) for p, n in real_gt.items("art_drawn") if n in ICONS]
    # greedy: fewest work orders that give every (symbol, source, system) a reference
    need = {c[0] for c in cands}
    chosen_wos: list[str] = []
    while need:
        cover = defaultdict(set)
        for key, wo, *_ in cands:
            if key in need:
                cover[wo].add(key)
        wo = max(sorted(cover), key=lambda w: len(cover[w]))
        chosen_wos.append(wo)
        need -= cover[wo]
    out, seen = [], set()
    for key, wo, p, name, source, system in sorted(cands, key=lambda c: (chosen_wos.index(c[1]) if c[1] in chosen_wos else 99, c[2].name)):
        if key not in seen and wo in chosen_wos:
            seen.add(key)
            out.append((name, source, system, wo, p))
    # drawn label icons: up to 2 per symbol, from the chosen work orders first
    per = defaultdict(list)
    for p, n in sorted(drawn, key=lambda t: (PAT.match(t[0].stem).group(1) not in chosen_wos, t[0].name)):
        wo = PAT.match(p.stem).group(1)
        if len(per[n]) < 2 and wo not in [w for w, _ in per[n]]:
            per[n].append((wo, p))
    for n, lst in per.items():
        for wo, p in lst:
            out.append((n, "itl_drawn", "UNK", wo, p))
    return out


def crop_ink(gray: np.ndarray, pad: int = 4) -> np.ndarray:
    ys, xs = np.nonzero(gray < 160)
    if not len(xs):
        return gray
    g = gray[max(0, ys.min() - pad):ys.max() + pad + 1, max(0, xs.min() - pad):xs.max() + pad + 1]
    return g


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    counter = defaultdict(int)
    for name, img in ginetex_icons():
        rows.append((name, "ginetex", "ISO", "", "GINETEX table p.15", crop_ink(img)))
    for name, source, system, wo, p in itl_choices():
        rows.append((name, source, system, wo, p.name, crop_ink(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))))
    recs = []
    for name, source, system, wo, origin, img in rows:
        counter[(name, source)] += 1
        f = OUT / name / f"{source}_{system}_{counter[(name, source)]}.png"
        f.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(f), img)
        recs.append({"name": name, "source": source, "system": system, "work_order": wo, "origin": origin,
                     "file": str(f.relative_to(OUT)).replace("\\", "/")})
    with open(DATA / "references.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    sheet(recs)
    missing = [n for n in ICONS if n not in {r["name"] for r in recs}]
    print(len(recs), "references,", len({r["name"] for r in recs}), "symbols; missing:", missing)
    print("ITL work orders used for references:", sorted({r["work_order"] for r in recs if r["work_order"]}))


def sheet(recs, cols: int = 8):
    tiles = []
    for r in recs:
        img = cv2.imread(str(OUT / r["file"]), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        s = 110 / max(h, w)
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        t = np.full((150, 230), 255, np.uint8)
        y0, x0 = (120 - img.shape[0]) // 2, (230 - img.shape[1]) // 2
        t[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
        cv2.putText(t, r["name"][:28], (3, 134), cv2.FONT_HERSHEY_PLAIN, 0.85, 0, 1)
        cv2.putText(t, f'{r["source"]} {r["system"]} {r["work_order"]}', (3, 147), cv2.FONT_HERSHEY_PLAIN, 0.8, 90, 1)
        tiles.append(cv2.copyMakeBorder(t, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=180))
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    cv2.imwrite(str(DATA / "references_sheet.png"),
                np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))


if __name__ == "__main__":
    main()
