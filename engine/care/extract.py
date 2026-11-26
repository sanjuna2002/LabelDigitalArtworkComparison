"""Find care icons in a work order and in a label artwork.

Work order (ITL LabelVantage): each "Care Instruction Set N: <code>" holds a
grid of small images. Rows are symbol systems, columns are care categories
(wash, bleach, dry, iron, professional care). A set can start at the foot
of one page and continue on the next.

Artwork, two cases:
  * live text - icons are characters in the care fonts VSASTM / VSISO /
                VSCHINESE; each character's box gives the icon and the font
                name gives the system.
  * outlined  - icons are drawings only; found on a rendered image
                (segment.py).

A block is one care symbol group on the page: a list of rows, one row per
symbol system (normally 5 icons). On the label the rows are stacked
(double-side labels) or side by side on one line (small heat-seal labels);
both become the same row list.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import cv2
import numpy as np
import pymupdf

from . import segment

CARE_FONTS = {"VSASTM": "ASTM", "VSISO": "ISO", "VSCHINESE": "CHINA"}
CATEGORIES = ("wash", "bleach", "dry", "iron", "professional")
# Row order of the work order grid by number of rows, as seen in the samples:
# 3 rows = ASTM / ISO / Chinese; one row = ISO.
SYSTEMS_BY_ROWS = {1: ("ISO",), 2: ("ASTM", "ISO"), 3: ("ASTM", "ISO", "CHINA")}

SET_RE = re.compile(r"Care Instruction Set\s*\(?(\d+)\)?\s*(?:\(Symbols\))?\s*:\s*([A-Z]{2,5}\d{2,5})?")
PHRASE_RE = re.compile(r"^Care Phrases")


@dataclass
class Icon:
    image: np.ndarray            # grey crop
    system: str                  # ASTM | ISO | CHINA | UNK
    row: int                     # row index inside its block
    col: int                     # position in the row (0-based)
    page: int
    bbox: tuple                  # PDF points
    font_char: str = ""          # artwork live text, e.g. "VSISO:C"
    name: str = ""               # filled by the classifier
    confidence: float = 0.0
    second: str = ""             # runner-up name and score, e.g. "washing_normal_40 0.03"
    how: str = ""                # font | model
    embedding: object = None     # fingerprint (128 numbers) used for icon-to-icon comparison
    unknown: bool = False        # fingerprint far from every symbol the model knows (v5 open-set check)


@dataclass
class IconBlock:
    label: str                   # "Set 1 MWC007" | "Block 2"
    rows: list[list[Icon]] = field(default_factory=list)
    source: str = ""             # image | font | drawing
    code: str = ""               # care set code from the WO, e.g. MWC007

    @property
    def icons(self) -> list[Icon]:
        return [i for r in self.rows for i in r]

    @property
    def bbox(self) -> tuple:
        bs = [i.bbox for i in self.icons]
        return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))


# ---------------------------------------------------------------- helpers

def _image_from_xref(doc: pymupdf.Document, xref: int) -> np.ndarray | None:
    """Native pixels of an embedded image, composited on white, as grey."""
    try:
        pix = pymupdf.Pixmap(doc, xref)
        info = doc.extract_image(xref)
        smask = info.get("smask") if info else 0
        if smask:
            pix = pymupdf.Pixmap(pix, pymupdf.Pixmap(doc, smask))
        if pix.colorspace and pix.colorspace.n not in (1, 3):
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.alpha:
            a = arr[:, :, -1:].astype(np.float32) / 255
            arr = (arr[:, :, :-1].astype(np.float32) * a + 255 * (1 - a)).astype(np.uint8)
        if arr.shape[2] == 3:
            return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        return arr[:, :, 0].copy()
    except Exception:
        return None


def render_box(page: pymupdf.Page, bbox, dpi: int = 600, pad: float = 0.0, colour: bool = False) -> np.ndarray:
    r = pymupdf.Rect(bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad) & page.rect
    cs = pymupdf.csRGB if colour else pymupdf.csGRAY
    pix = page.get_pixmap(dpi=dpi, clip=r, alpha=False, colorspace=cs)
    arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    if colour:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return arr[:, :, 0]


def _rows_by_y(items, tol=4.0):
    rows: list[list] = []
    for it in sorted(items, key=lambda it: it[1]):
        if rows and abs(it[1] - rows[-1][0][1]) <= tol:
            rows[-1].append(it)
        else:
            rows.append([it])
    return rows


def _segment_area(page: pymupdf.Page, pno: int, rect, dpi: int, min_h_pt: float, max_h_pt: float,
                  min_run: int = 3, keep=None):
    """Icon groups inside `rect` of `page`: list of rows of (bbox_pt, crop)."""
    rect = pymupdf.Rect(rect) & page.rect
    if rect.is_empty:
        return []
    img = render_box(page, rect, dpi=dpi, colour=True)
    k = dpi / 72.0
    groups = segment.icon_groups(img, k, min_h_pt, max_h_pt, min_run=min_run, keep=keep)
    out = []
    for g in groups:
        row = []
        for b in g:
            bb = (rect.x0 + b.x0 / k, rect.y0 + b.y0 / k, rect.x0 + b.x1 / k, rect.y0 + b.y1 / k)
            crop = cv2.cvtColor(img[b.y0:b.y1, b.x0:b.x1], cv2.COLOR_BGR2GRAY)
            row.append((bb, crop))
        out.append(row)
    return out


# ------------------------------------------------------------ work order

def _set_regions(doc):
    """(set_no, code, [(page, rect)]) for each care set, following page breaks."""
    marks = []  # (page, y, kind, set_no, code, x0)
    for pno, page in enumerate(doc):
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                text = "".join(s["text"] for s in line["spans"]).strip()
                m = SET_RE.search(text)
                if m:
                    marks.append((pno, line["bbox"][3], "set", int(m.group(1)), m.group(2) or "", line["bbox"][0]))
                elif PHRASE_RE.match(text):
                    marks.append((pno, line["bbox"][1], "end", 0, "", line["bbox"][0]))
    marks.sort(key=lambda m: (m[0], m[1]))
    out = []
    for i, m in enumerate(marks):
        if m[2] != "set":
            continue
        end = next((e for e in marks[i + 1:] if e[2] in ("end", "set")), None)
        x0 = m[5] - 4
        parts = []
        if end and end[0] == m[0]:
            parts.append((m[0], (x0, m[1], doc[m[0]].rect.x1 - 20, end[1])))
        else:
            parts.append((m[0], (x0, m[1], doc[m[0]].rect.x1 - 20, doc[m[0]].rect.y1)))
            if end:
                parts.append((end[0], (x0, 0, doc[end[0]].rect.x1 - 20, end[1])))
        out.append((m[3], m[4], parts))
    return out


def work_order_icons(pdf_path) -> list[IconBlock]:
    """Care sets of a work order, each a grid of icons (rows = systems).

    Identical repeated sets (same code and layout, e.g. one per line item)
    are kept once.
    """
    doc = pymupdf.open(pdf_path)
    blocks: list[IconBlock] = []
    seen = set()
    for set_no, code, parts in _set_regions(doc):
        block = IconBlock(label=f"Set {set_no}" + (f" {code}" if code else ""), source="image", code=code)
        for pno, rect in parts:
            page = doc[pno]
            r = pymupdf.Rect(rect)
            found = [(*info["bbox"], info.get("xref", 0)) for info in page.get_image_info(xrefs=True)
                     if pymupdf.Rect(info["bbox"]).intersects(r)
                     and 3 < info["bbox"][2] - info["bbox"][0] < 45 and 3 < info["bbox"][3] - info["bbox"][1] < 45]
            # de-duplicate images drawn twice at the same spot
            uniq = {}
            for f in found:
                uniq.setdefault((round(f[0]), round(f[1])), f)
            found = list(uniq.values())
            if not found:
                continue  # icons are on the other page of this set, or the set is empty
            rows = _rows_by_y(found)
            complete = len({len(rw) for rw in rows}) == 1
            if complete:
                systems = SYSTEMS_BY_ROWS.get(len(rows), ("UNK",) * len(rows))
                for ri, row in enumerate(rows):
                    icons = []
                    for c, (x0, y0, x1, y1, xref) in enumerate(sorted(row)):
                        img = _image_from_xref(doc, xref) if xref else None
                        if img is None or min(img.shape[:2]) < 8:
                            img = render_box(page, (x0, y0, x1, y1))
                        icons.append(Icon(img, systems[ri], ri, c, pno, (x0, y0, x1, y1)))
                    block.rows.append(icons)
            else:
                # Some icons are missing from the page's image list: find them on the rendered set.
                groups = _segment_area(page, pno, r, dpi=400, min_h_pt=4.0, max_h_pt=45.0, min_run=1)
                groups = _columns_to_rows(groups)
                systems = SYSTEMS_BY_ROWS.get(len(groups), ("UNK",) * len(groups))
                for ri, g in enumerate(groups):
                    block.rows.append([Icon(crop, systems[ri], ri, c, pno, bb) for c, (bb, crop) in enumerate(g)])
                if block.rows:
                    block.source = "image (found on page)"
            if block.rows:
                break
        if not block.rows:
            continue
        key = (code, tuple(len(r) for r in block.rows))
        if key in seen:
            continue
        seen.add(key)
        blocks.append(block)
    return blocks


def _columns_to_rows(groups):
    """Work order grids are wide: icons of one row are far apart, so the
    segmenter returns single icons. Rebuild the rows from their y position."""
    items = [it for g in groups for it in g]
    if not items:
        return []
    hs = sorted(bb[3] - bb[1] for bb, _ in items)
    tol = 0.5 * hs[len(hs) // 2]
    rows: list[list] = []
    for it in sorted(items, key=lambda it: (it[0][1] + it[0][3]) / 2):
        cy = (it[0][1] + it[0][3]) / 2
        if rows and abs(cy - rows[-1][2]) <= tol:
            rows[-1][1].append(it)
        else:
            rows.append([None, [it], cy])
    return [sorted(r[1], key=lambda it: it[0][0]) for r in rows]


# ---------------------------------------------------------------- artwork

def _blocks_from_rows(rows: list[list[Icon]], source: str) -> list[IconBlock]:
    """Join rows into blocks: rows stacked closely under each other at the
    same x, or side by side on one line, belong to one block."""
    def box(r):
        return (min(i.bbox[0] for i in r), min(i.bbox[1] for i in r),
                max(i.bbox[2] for i in r), max(i.bbox[3] for i in r))

    rows = sorted(rows, key=lambda r: (r[0].page, round(box(r)[1]), box(r)[0]))
    blocks: list[list[list[Icon]]] = []
    for r in rows:
        b = box(r)
        h = b[3] - b[1]
        placed = False
        for blk in blocks:
            last = blk[-1]
            if last[0].page != r[0].page:
                continue
            lb = box(last)
            stacked = abs(lb[0] - b[0]) < 0.8 * h and -0.4 * h <= b[1] - lb[3] < 0.7 * h
            side = abs((lb[1] + lb[3]) / 2 - (b[1] + b[3]) / 2) < 0.35 * h and 0 <= b[0] - lb[2] < 4.0 * h
            if stacked or side:
                blk.append(r)
                placed = True
                break
        if not placed:
            blocks.append([r])
    out = []
    for n, blk in enumerate(blocks, 1):
        ib = IconBlock(label=f"Block {n}", source=source)
        for ri, r in enumerate(blk):
            for c, ic in enumerate(r):
                ic.row, ic.col = ri, c
            ib.rows.append(r)
        out.append(ib)
    return out


def _glyph_crop(page: pymupdf.Page, bb, dpi: int) -> np.ndarray:
    """Render one care-font character without the edges of its neighbours.

    Glyph boxes overlap slightly, so the box can catch a sliver of the next
    icon. Render a little wider, keep the ink pieces whose centre is inside
    the character's own box.
    """
    w = bb[2] - bb[0]
    pad = 0.25 * w
    img = render_box(page, (bb[0] - pad, bb[1], bb[2] + pad, bb[3]), dpi=dpi)
    k = dpi / 72.0
    mask = (img < 170).astype(np.uint8)
    pieces = segment.blobs(mask, merge_tol=0)
    lo, hi = pad * k, (pad + w) * k
    keep = [p for p in pieces if lo <= (p.x0 + p.x1) / 2 <= hi]
    if not keep:
        return img
    out = np.full_like(img, 255)
    for p in keep:
        out[p.y0:p.y1, p.x0:p.x1] = img[p.y0:p.y1, p.x0:p.x1]
    return out


def artwork_font_icons(pdf_path, dpi: int = 600) -> list[IconBlock]:
    """Icons typed with the care fonts. Empty list for outlined artworks."""
    doc = pymupdf.open(pdf_path)
    rows: list[list[Icon]] = []
    for pno, page in enumerate(doc):
        for b in page.get_text("rawdict")["blocks"]:
            for line in b.get("lines", []):
                for s in line["spans"]:
                    base = s["font"].split("+")[-1]
                    font = next((k for k in CARE_FONTS if base.upper().startswith(k)), None)
                    if not font:
                        continue
                    sy0, sy1 = s["bbox"][1], s["bbox"][3]
                    icons = []
                    for c in s["chars"]:
                        if not c["c"].strip():
                            continue
                        bb = (c["bbox"][0], sy0, c["bbox"][2], sy1)
                        icons.append(Icon(_glyph_crop(page, bb, dpi), CARE_FONTS[font], 0, 0, pno, bb,
                                          font_char=f"{font}:{c['c']}"))
                    if icons:
                        rows.append(icons)
    return _blocks_from_rows(rows, "font")


def artwork_drawn_icons(pdf_path, dpi: int = 600, skip_boxes=(), keep=None) -> list[IconBlock]:
    """Icons drawn as outlines: found on the rendered page.

    `skip_boxes`: areas already covered (font icons), left out.
    `keep`: classifier filter for icon-sized blobs (see segment.icon_groups).
    """
    doc = pymupdf.open(pdf_path)
    rows: list[list[Icon]] = []
    for pno, page in enumerate(doc):
        for g in _segment_area(page, pno, page.rect, dpi=dpi, min_h_pt=5.0, max_h_pt=14.0, keep=keep):
            icons = [Icon(crop, "UNK", 0, 0, pno, bb) for bb, crop in g if not _covered(bb, skip_boxes)]
            if icons:
                rows.append(icons)
    return _blocks_from_rows(rows, "drawing")


def _covered(bb, boxes) -> bool:
    """True when more than half of `bb` lies on one of `boxes` (care-font
    letters). Glyph boxes overlap their neighbours a little, so a mere touch
    does not count."""
    r = pymupdf.Rect(bb)
    area = max(r.width * r.height, 1e-6)
    for b in boxes:
        i = r & pymupdf.Rect(b)
        if not i.is_empty and i.width * i.height > 0.5 * area:
            return True
    return False


def artwork_icons(pdf_path, keep=None) -> list[IconBlock]:
    """All care icon blocks of an artwork: care-font text first, drawings elsewhere.

    A drawn icon on the same line as a care-font row (e.g. one icon pasted in
    as a picture) joins that row in x order, taking the row's system.
    """
    font_blocks = artwork_font_icons(pdf_path)
    covered = [i.bbox for b in font_blocks for i in b.icons]
    drawn = artwork_drawn_icons(pdf_path, skip_boxes=covered, keep=keep)
    font_rows = [r for b in font_blocks for r in b.rows]
    rest = []
    for b in drawn:
        for r in b.rows:
            left = []
            for ic in r:
                host = _host_row(ic, font_rows)
                if host is None:
                    left.append(ic)
                else:
                    ic.system = host[0].system
                    host.append(ic)
                    host.sort(key=lambda i: i.bbox[0])
            if left:
                rest.append(left)
    # Font rows and drawn rows stacked together form one block (e.g. one row
    # of a care-font block converted to outlines).
    blocks = _blocks_from_rows(font_rows + rest, "drawing") if (font_rows or rest) else []
    for b in blocks:
        kinds = {bool(i.font_char) for i in b.icons}
        b.source = "font" if kinds == {True} else "drawing" if kinds == {False} else "font+drawing"
    return blocks


def _host_row(ic: Icon, rows: list[list[Icon]]):
    """The care-font row that `ic` sits in (same line, inside or next to it)."""
    for r in rows:
        if r[0].page != ic.page:
            continue
        y0, y1 = min(i.bbox[1] for i in r), max(i.bbox[3] for i in r)
        x0, x1 = min(i.bbox[0] for i in r), max(i.bbox[2] for i in r)
        h = y1 - y0
        overlap = min(y1, ic.bbox[3]) - max(y0, ic.bbox[1])
        if overlap >= 0.5 * min(h, ic.bbox[3] - ic.bbox[1]) and x0 - 1.5 * h <= ic.bbox[0] <= x1 + 1.5 * h:
            return r
    return None
