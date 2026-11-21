"""Read an artwork PDF: find label regions, split them into sides, and pull
text from the PDF text layer.

Region detection, in order of preference:
  1. Vector outlines: stroked rectangles, closed line paths, or filled
     outline rings at least LABEL_MIN_MM in both directions.
  2. Raster fallback (imaging.find_ink_regions) when the artwork has no
     usable outlines.

Anything inside a box that holds proof/title-block wording (ANNOTATION_WORDS)
is not a label. Folds/sides are found from lines that cross a region from
edge to edge, and named from nearby "Side N" captions.
"""

from __future__ import annotations

import logging
import re

import pymupdf

from . import rules
from .cleaning import normalize, normalize_line
from .types import ArtworkData, BBox, LabelRegion, Panel, TextLine

logger = logging.getLogger(__name__)

MM = 72 / 25.4
LABEL_MIN_MM = 8
LABEL_MAX_MM = 300
SIDE_CAPTION_RE = re.compile(r"^side\s*(\d+)$", re.IGNORECASE)
DIMENSION_RE = re.compile(r"^\d+(\.\d+)?\s*mm$", re.IGNORECASE)

# Wording that only appears in the proof sheet furniture, never on a label.
ANNOTATION_WORDS = [
    "Sizes :", "Dist.Value", "Out By", "Style#", "Artwork By", "ARTWORK DONE BY", "Review By",
    "PROOF APPROVAL", "Reference & Revision", "Quality:", "Technique:", "MOQ:", "Lead Time",
    "Leadtime", "COMBO", "HEATSEAL", "Price:", "Signature", "Design Location", "LENGTH/WIDTH",
    "Roller", "WORK ORDER", "REFERENCE:", "CARE CODE", "PO NUMBER", "Len./Wi.", "Ref.",
    "ITL wants to ensure", "that the layout", "Approved", "New Proof Required", "Repeat length",
    "Reel width", "SYSTEM GENERATED", "W/O Number", "Number of positives", "Number of colours",
    "Orientation", "Req. Sizes",
]


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------

def _area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _contains(outer: BBox, inner: BBox, tol: float = 1.0) -> bool:
    return (inner[0] >= outer[0] - tol and inner[1] >= outer[1] - tol
            and inner[2] <= outer[2] + tol and inner[3] <= outer[3] + tol)


def _center(b: BBox) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _inside(b: BBox, region: BBox, tol: float = 0.5) -> bool:
    cx, cy = _center(b)
    return region[0] - tol <= cx <= region[2] + tol and region[1] - tol <= cy <= region[3] + tol


def _overlap_ratio(a: BBox, b: BBox) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min(_area(a), _area(b)) or 1.0
    return ix * iy / small


# --------------------------------------------------------------------------
# text layer
# --------------------------------------------------------------------------

def _text_lines(page: pymupdf.Page) -> list[TextLine]:
    """Every text-layer line on the page, in content (writing) order."""
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"]
                     if not any(f.lower() in s["font"].lower() for f in rules.CARE_SYMBOL_FONTS)]
            raw = "".join(s["text"] for s in spans)
            text = normalize_line(raw)
            if text:
                out.append(TextLine(text=text, raw=raw, bbox=tuple(line["bbox"]), source="text_layer"))
    return out


def _header(lines: list[TextLine]) -> tuple[str | None, dict[str, str]]:
    full = "\n".join(l.text for l in lines)
    wo = None
    for pattern in rules.ARTWORK_WO_PATTERNS:
        if m := re.search(pattern, full):
            wo = m.group(1)
            break
    header = {}
    for key, pattern in [("reference", r"REFERENCE\s*:\s*(.+)"), ("care_code", r"CARE CODE\s*:\s*(\S+)"),
                         ("po_number", r"PO NUMBER\s*:\s*(\d+)")]:
        if m := re.search(pattern, full):
            header[key] = m.group(1).strip()
    return wo, header


# --------------------------------------------------------------------------
# region detection
# --------------------------------------------------------------------------

def _is_closed_lines(items) -> bool:
    return len(items) >= 4 and all(i[0] == "l" for i in items)


def _outline_candidates(page: pymupdf.Page) -> list[BBox]:
    cands = []
    for d in page.get_drawings():
        r = d["rect"]
        w, h = r.width / MM, r.height / MM
        if not (LABEL_MIN_MM <= w <= LABEL_MAX_MM and LABEL_MIN_MM <= h <= LABEL_MAX_MM):
            continue
        items = d["items"]
        kinds = {i[0] for i in items}
        stroked = d.get("color") is not None and d.get("type") in ("s", "fs")
        filled = d.get("fill") is not None
        if stroked and (kinds == {"re"} and len(items) == 1 or _is_closed_lines(items)):
            cands.append(tuple(r))
        elif stroked and not filled and kinds <= {"l", "c"} and 6 <= len(items) <= 16 and "c" in kinds:
            cands.append(tuple(r))  # rounded-corner outline
        elif filled and not stroked and _is_closed_lines(items) and len(items) >= 8:
            # Thick outline drawn as a filled ring (outer + inner path).
            fill = d["fill"]
            if not (max(fill) < 0.2 or min(fill) > 0.95):  # not black/white glyph art
                cands.append(tuple(r))
    return cands


def _is_annotation_box(box: BBox, lines: list[TextLine]) -> bool:
    for l in lines:
        if _inside(l.bbox, box) and any(word.lower() in l.text.lower() for word in ANNOTATION_WORDS):
            return True
    return False


def _has_content(box: BBox, lines: list[TextLine], drawings) -> bool:
    if any(_inside(l.bbox, box) for l in lines):
        return True
    for d in drawings:
        r = tuple(d["rect"])
        if d.get("fill") is not None and _contains(box, r, tol=0.5) and _area(r) < 0.8 * _area(box):
            return True
    return False


def _keep_outermost(boxes: list[BBox]) -> list[BBox]:
    boxes = sorted(set(boxes), key=_area, reverse=True)
    kept: list[BBox] = []
    for b in boxes:
        if any(_contains(k, b, tol=2) for k in kept):
            continue
        if any(_overlap_ratio(k, b) > 0.9 for k in kept):
            continue
        kept.append(b)
    return kept


def find_regions(page: pymupdf.Page, lines: list[TextLine]) -> list[BBox]:
    drawings = page.get_drawings()
    cands = [b for b in _outline_candidates(page)
             if not _is_annotation_box(b, lines) and _has_content(b, lines, drawings)]
    regions = _keep_outermost(cands)
    if regions:
        return sorted(regions, key=lambda b: (round(b[1] / 5), b[0]))
    # Raster fallback. Mask every box that holds proof-sheet wording (title
    # block, colour table, size box) and every annotation text line.
    from .imaging import find_ink_regions
    masks = []
    for d in drawings:
        r = tuple(d["rect"])
        if (r[2] - r[0]) > 5 * MM and (r[3] - r[1]) > 3 * MM and _is_annotation_box(r, lines):
            masks.append(r)
    return find_ink_regions(page, mask_boxes=masks, annotation_lines=[l for l in lines if _is_annotation_line(l)])


def _is_annotation_line(l: TextLine) -> bool:
    t = l.text
    return bool(DIMENSION_RE.match(t) or SIDE_CAPTION_RE.match(t)
                or any(w.lower() in t.lower() for w in ANNOTATION_WORDS) or rules_wo_number(t))


def rules_wo_number(text: str) -> bool:
    return bool(re.fullmatch(r"SW\d{8}[A-Z]", text))


# --------------------------------------------------------------------------
# sides / panels
# --------------------------------------------------------------------------

def _fold_lines(page: pymupdf.Page, region: BBox) -> tuple[list[float], list[float]]:
    """x positions of vertical and y positions of horizontal lines crossing the region."""
    xs, ys = [], []
    w, h = region[2] - region[0], region[3] - region[1]
    for d in page.get_drawings():
        for item in d["items"]:
            if item[0] != "l":
                continue
            p1, p2 = item[1], item[2]
            if abs(p1.x - p2.x) < 0.5 and region[0] + 2 < p1.x < region[2] - 2:
                y0, y1 = sorted((p1.y, p2.y))
                if y1 - y0 >= 0.9 * h and y0 <= region[1] + 0.1 * h and y1 >= region[3] - 0.1 * h:
                    xs.append(p1.x)
            elif abs(p1.y - p2.y) < 0.5 and region[1] + 2 < p1.y < region[3] - 2:
                x0, x1 = sorted((p1.x, p2.x))
                if x1 - x0 >= 0.9 * w and x0 <= region[0] + 0.1 * w and x1 >= region[2] - 0.1 * w:
                    ys.append(p1.y)

    def dedupe(vals):
        out = []
        for v in sorted(vals):
            if not out or v - out[-1] > 1.5:
                out.append(v)
        return out

    return dedupe(xs), dedupe(ys)


def _split(region: BBox, xs: list[float], ys: list[float]) -> list[BBox]:
    xb = [region[0], *xs, region[2]]
    yb = [region[1], *ys, region[3]]
    return [(xb[i], yb[j], xb[i + 1], yb[j + 1]) for j in range(len(yb) - 1) for i in range(len(xb) - 1)]


def _name_panels(regions: list[LabelRegion], captions: list[TextLine]) -> None:
    """Name panels from "Side N" captions; copy names to aligned unlabelled panels."""
    named: list[Panel] = []
    for region in regions:
        for panel in region.panels:
            best, best_d = None, 30 * MM
            for cap in captions:
                cx, cy = _center(cap.bbox)
                px0, py0, px1, py1 = panel.bbox
                if py0 - 2 <= cy <= py1 + 2:      # caption left/right of the panel
                    d = min(abs(cx - px0), abs(cx - px1)) if not (px0 <= cx <= px1) else 0
                    # must be beyond the region edge on that side
                    if not (cx < region.bbox[0] and px0 - region.bbox[0] < 1) and \
                       not (cx > region.bbox[2] and region.bbox[2] - px1 < 1):
                        continue
                elif px0 - 2 <= cx <= px1 + 2:    # caption above/below the panel
                    d = min(abs(cy - py0), abs(cy - py1))
                    if not (cy < region.bbox[1] and py0 - region.bbox[1] < 1) and \
                       not (cy > region.bbox[3] and region.bbox[3] - py1 < 1):
                        continue
                else:
                    continue
                if d < best_d:
                    best, best_d = cap, d
            if best:
                n = int(SIDE_CAPTION_RE.match(best.text).group(1))
                panel.name, panel.number = f"Side {n}", n
                named.append(panel)

    for region in regions:
        for panel in region.panels:
            if panel.name:
                continue
            w, h = panel.bbox[2] - panel.bbox[0], panel.bbox[3] - panel.bbox[1]
            best, best_d = None, float("inf")
            pcx, pcy = _center(panel.bbox)
            for ref in named:
                rw, rh = ref.bbox[2] - ref.bbox[0], ref.bbox[3] - ref.bbox[1]
                same_size = abs(rw - w) < 2 and abs(rh - h) < 2
                col = abs(ref.bbox[0] - panel.bbox[0]) < 2
                row = abs(ref.bbox[1] - panel.bbox[1]) < 2
                if same_size and (col or row):
                    rcx, rcy = _center(ref.bbox)
                    d = abs(rcx - pcx) + abs(rcy - pcy)
                    if d < best_d:
                        best, best_d = ref, d
            if best:  # copy from the nearest captioned panel in the same row/column
                panel.name, panel.number = best.name, best.number

    for region in regions:
        k = 0
        for panel in region.panels:
            if not panel.name:
                k += 1
                small = min(panel.bbox[2] - panel.bbox[0], panel.bbox[3] - panel.bbox[1]) < 8 * MM
                if len(region.panels) == 1:
                    panel.name, panel.number = "Label", 0
                else:
                    panel.name = "Fold" if small else f"Panel {k}"
                    # read after the numbered sides; folds last so text flowing side to side stays together
                    panel.number = (2000 if small else 1000) + k


def outlined_rows(drawings, region: BBox, lines: list[TextLine]) -> int:
    """Count text-like rows drawn as vector glyphs (outlined text) in a region.

    Glyph art = small filled shapes (dark or coloured ink) lower than 8 mm.
    Rows already covered by the text layer don't count. A logo is one or two
    rows, so callers treat >= 3 rows as "this label has outlined text".
    """
    covered = [l.bbox for l in lines if _inside(l.bbox, region)]
    rows: list[tuple[float, float]] = []
    for d in drawings:
        r = tuple(d["rect"])
        if d.get("fill") is None or not _contains(region, r, tol=1):
            continue
        h, w = r[3] - r[1], r[2] - r[0]
        if h > 8 * MM or h < 0.8 or w < 0.8 or len(d["items"]) < 4:
            continue
        fill = d["fill"]
        if min(fill) > 0.85:  # white
            continue
        if any(_overlap_ratio(r, c) > 0.5 for c in covered):
            continue
        cy = (r[1] + r[3]) / 2
        for k, (y, hh) in enumerate(rows):
            if abs(cy - y) < max(hh, h) * 0.6:
                break
        else:
            rows.append((cy, h))
    return len(rows)


def _assign_lines(panel_boxes: list[BBox], lines: list[TextLine]) -> list[list[TextLine]]:
    out = [[] for _ in panel_boxes]
    for l in lines:
        for i, b in enumerate(panel_boxes):
            if _inside(l.bbox, b):
                out[i].append(l)
                break
    return out


# --------------------------------------------------------------------------
# public entry point
# --------------------------------------------------------------------------

def read_artwork(path, page_no: int = 0) -> ArtworkData:
    with pymupdf.open(path) as doc:
        page = doc[page_no]
        lines = _text_lines(page)
        wo, header = _header(lines)
        captions = [l for l in lines if SIDE_CAPTION_RE.match(l.text)]
        boxes = find_regions(page, lines)

        regions: list[LabelRegion] = []
        drawings = page.get_drawings()
        for box in boxes:
            xs, ys = _fold_lines(page, box)
            panel_boxes = _split(box, xs, ys)
            panel_lines = _assign_lines(panel_boxes, [l for l in lines if not _is_annotation_line(l)])
            panels = [Panel(name="", number=0, bbox=b, lines=pl) for b, pl in zip(panel_boxes, panel_lines)]
            regions.append(LabelRegion(bbox=box, page=page_no, panels=panels,
                                       outlined_rows=outlined_rows(drawings, box, lines)))
        _name_panels(regions, captions)

        warnings = []
        if not regions:
            warnings.append("No label regions could be found on the artwork.")
        return ArtworkData(wo_number=wo, header=header, page_size=(page.rect.width, page.rect.height),
                           regions=regions, warnings=warnings)


def region_text(region: LabelRegion) -> str:
    return normalize("\n".join(l.text for p in region.panels for l in p.lines))
