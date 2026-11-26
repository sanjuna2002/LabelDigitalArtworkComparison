"""Step 8: mistake-injection test on the real sample pairs, through the full
app care check (v5 model).

    .venv-train\\Scripts\\python -m care_v5.inject [--per-pair 8]

For every sample pair whose work order has a care set:
  * clean run    - the artwork as it is; any non-MATCHED icon or "check
                   visually" note is a false alarm
  * mutated runs - the artwork PDF is edited, then the full care check runs:
        swap     one label icon is blanked out and a DIFFERENT icon is put
                 in its place (mostly a look-alike: 30 -> 40, 1 dot -> 2 dots)
        delete   one label icon is blanked out
        extra    one icon is added at the end of a row
        reorder  two neighbouring icons change places

A care-font icon is removed with a redaction (its letter disappears from
the text layer); a drawn icon is painted over in white. Replacement icons
are real crops from other samples where one exists, else icons drawn by
render.py (the old v4 training renderer, kept only for this test so the
planted mistakes stay the same as in the recorded results).

Scores (positive = the label has a mistake):
    catch rate        mutated blocks flagged / mutated blocks
    located           the flag is at the changed position with the right status
    false alarm rate  clean blocks flagged / clean blocks
    precision         flagged blocks that really had a mistake / flagged blocks
Same random seed every run. Writes care_v5/results/inject_v5.json.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from engine.care.check import run_care_check
from engine.care.compare import MATCHED
from care_v5.real_gt import WO_CODE, items as real_items
from care_v5.render import draw

OUT = Path(__file__).parent / "results" / "inject_v5.json"

LOOKALIKE = {
    "washing_normal_30": ["washing_normal_40", "washing_normal_60", "washing_mild_30", "washing_not"],
    "washing_normal_30C_1dot": ["washing_normal_40C_2dot", "washing_mild_30C_1dot", "washing_normal_60C_4dot"],
    "washing_normal_40": ["washing_normal_30", "washing_normal_60", "washing_mild_40"],
    "washing_normal_40C_2dot": ["washing_normal_30C_1dot", "washing_mild_40C_2dot"],
    "bleaching_onlySome": ["bleaching_not", "bleaching_any"],
    "drying_tumble_lower_60": ["drying_tumble_normal_80", "drying_tumble_not", "drying_tumble_any"],
    "drying_line": ["drying_flat", "drying_line_drip", "drying_line_US"],
    "drying_line_US": ["drying_line", "drying_drip_US"],
    "ironing_plate_110": ["ironing_plate_150", "ironing_plate_200", "ironing_not"],
    "professional_dry_not": ["professional_dry_normal_P", "professional_dry_normal_F", "professional_wet_not"],
}


def pairs():
    out = []
    for wo, code in WO_CODE.items():
        wos = list(Path(".").glob(f"*/Work Order*/{wo}*.pdf"))
        arts = list(Path(".").glob(f"*/Artwork/{wo}*.pdf"))
        if wos and arts:
            out.append((wo, wos[0], arts[0]))
    return out


def _real_by_name():
    by = {}
    for kind in ("wo", "art_font", "art_drawn"):
        for p, n in real_items(kind):
            by.setdefault(n, []).append(p)
    return by


def icon_png(name: str, rng: random.Random, real: dict) -> tuple[bytes, str]:
    if real.get(name) and rng.random() < 0.7:
        img = cv2.imread(str(rng.choice(real[name])), cv2.IMREAD_GRAYSCALE)
        src = "real"
    else:
        img = np.array(draw(name, rng))
        src = "drawn"
    ys, xs = np.nonzero(img < 160)
    if len(xs):
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return _png(img), src


def _png(img) -> bytes:
    """Grey picture -> PNG whose paper is transparent, so a pasted icon never
    hides the edge of its neighbour."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rgba = np.dstack([np.zeros_like(g)] * 3 + [255 - g])
    return cv2.imencode(".png", rgba)[1].tobytes()


def _apply(page, row, place, extra=None):
    """Put the edited row on the page.

    `place[k]` is the picture for row position k (None = leave it out).
    Drawn row: only the changed positions are painted over and replaced.
    Care-font row: removing one letter makes the PDF slide the rest of the
    line, so the whole row is redacted and every icon is put back as a
    picture at its own place (these cases then test the model path).
    """
    font = any(ic.font_char for ic in row)
    if font:
        for ic in row:
            r = pymupdf.Rect(ic.bbox)
            page.add_redact_annot(pymupdf.Rect(r.x0 + 0.3 * r.width, r.y0 + 0.3 * r.height,
                                               r.x1 - 0.3 * r.width, r.y1 - 0.3 * r.height), fill=(1, 1, 1))
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
    for ic, pic in zip(row, place):
        changed = pic is not _SAME
        if font or changed:
            page.draw_rect(pymupdf.Rect(ic.bbox), color=(1, 1, 1), fill=(1, 1, 1), width=0)
    for ic, pic in zip(row, place):
        if pic is _SAME:
            if font:
                page.insert_image(pymupdf.Rect(ic.bbox), stream=_png(ic.image), keep_proportion=False)
        elif isinstance(pic, tuple):  # (png, rect): icon moved to a new place
            page.insert_image(pic[1], stream=pic[0], keep_proportion=False)
        elif pic is not None:
            page.insert_image(pymupdf.Rect(ic.bbox), stream=pic, keep_proportion=True)
    if extra:
        page.draw_rect(extra[0], color=(1, 1, 1), fill=(1, 1, 1), width=0)
        page.insert_image(extra[0], stream=extra[1], keep_proportion=True)


_SAME = object()


def mutate(art_pdf, block, kind, rng, real):
    """Return (pdf bytes, info) with one mistake put into `block`."""
    doc = pymupdf.open(art_pdf)
    rows = [r for r in block.rows if r]
    row = rng.choice(rows)
    k = rng.randrange(len(row))
    ic = row[k]
    page = doc[ic.page]
    info = {"kind": kind, "system": ic.system, "row": ic.row, "position": k + 1, "label_name": ic.name,
            "font_row": any(i.font_char for i in row)}
    place = [_SAME] * len(row)
    extra = None
    if kind == "swap":
        new = rng.choice(LOOKALIKE.get(ic.name, ["professional_dry_normal_P"]))
        png, src = icon_png(new, rng, real)
        place[k] = png
        info.update(new=new, src=src, expect="WRONG")
    elif kind == "delete":
        place[k] = None
        info.update(expect="MISSING")
    elif kind == "extra":
        last = row[-1]
        b = pymupdf.Rect(last.bbox)
        gap = max((b.x0 - row[-2].bbox[2]) if len(row) > 1 else 0.6, 0.4)
        nb = pymupdf.Rect(b.x1 + gap, b.y0, b.x1 + gap + b.width, b.y1)
        # only where the label is blank (an icon pasted over text is not a realistic mistake)
        probe = pymupdf.Rect(nb.x0 - 0.5, nb.y0 - 0.5, nb.x1 + 0.5, nb.y1 + 0.5)
        pix = page.get_pixmap(dpi=300, clip=probe, colorspace=pymupdf.csGRAY)
        if (np.frombuffer(pix.samples, np.uint8) < 160).mean() > 0.002:
            return None, None
        new = rng.choice(["washing_normal_40", "bleaching_not", "drying_tumble_not", "ironing_not",
                          "professional_wet_normal_W", "drying_flat"])
        png, src = icon_png(new, rng, real)
        extra = (nb, png)
        info.update(new=new, src=src, position=len(row) + 1, expect="ADDITIONAL")
    elif kind == "reorder":
        if len(row) < 2:
            return None, None
        k = rng.randrange(len(row) - 1)
        a, b = row[k], row[k + 1]
        if a.name == b.name:
            return None, None
        # swap places but keep each icon's own size and the gap between them,
        # as a designer moving two icons would
        ra, rb = pymupdf.Rect(a.bbox), pymupdf.Rect(b.bbox)
        gap = rb.x0 - ra.x1
        new_b = pymupdf.Rect(ra.x0, rb.y0, ra.x0 + rb.width, rb.y1)
        new_a = pymupdf.Rect(new_b.x1 + gap, ra.y0, new_b.x1 + gap + ra.width, ra.y1)
        place[k], place[k + 1] = (_png(b.image), new_b), (_png(a.image), new_a)
        info.update(position=k + 1, expect="WRONG")
    _apply(page, row, place, extra)
    return doc.tobytes(), info


def _block_rows(res, block_box):
    """Result rows of the label block(s) lying on block_box."""
    bx = pymupdf.Rect(block_box)
    out = []
    for r in res.rows:
        lab = next((b for b in res.label_blocks if b.label == r.block), None)
        if lab is not None and pymupdf.Rect(lab.bbox).intersects(bx):
            out.append(r)
    if not out and not res.label_blocks:  # nothing found on the label at all
        out = [r for r in res.rows if r.status != MATCHED]
    return out


def _flagged(res, block_box):
    """Error rows (WRONG / MISSING / ADDITIONAL) of that block. "check
    visually" notes are a review hint, not an error, and are counted apart."""
    return [r for r in _block_rows(res, block_box) if r.status != MATCHED]


def _notes(res, block_box):
    return [r for r in _block_rows(res, block_box) if r.note]


def main(per_pair: int):
    rng = random.Random(11)
    real = _real_by_name()
    log, clean_blocks, clean_flagged, clean_icons, clean_notes = [], 0, 0, 0, 0
    kinds = ["swap", "delete", "extra", "reorder"]
    tmp = Path(tempfile.mkdtemp())
    for wo, wo_pdf, art_pdf in pairs():
        base = run_care_check(wo_pdf, art_pdf)
        blocks = base.label_blocks
        if not blocks:
            log.append({"wo": wo, "clean": "no care block found on the label"})
            continue
        for b in blocks:
            clean_blocks += 1
            clean_icons += len(_block_rows(base, b.bbox))
            clean_notes += len(_notes(base, b.bbox))
            if _flagged(base, b.bbox):
                clean_flagged += 1
                log.append({"wo": wo, "clean_false_alarm": b.label,
                            "rows": [(r.system, r.position, r.status, r.expected, r.found, round(r.confidence, 2))
                                     for r in _flagged(base, b.bbox)]})
        n = 0
        tries = 0
        while n < per_pair and tries < per_pair * 4:
            kind = kinds[tries % len(kinds)]
            tries += 1
            block = rng.choice(blocks)
            pdf, info = mutate(art_pdf, block, kind, rng, real)
            if pdf is None:
                continue
            p = tmp / f"{wo}_{n}.pdf"
            p.write_bytes(pdf)
            res = run_care_check(wo_pdf, p)
            flags = _flagged(res, block.bbox)
            located = any(r.position == info["position"] and r.status == info["expect"]
                          and (r.system == info["system"] or info["system"] == "UNK") for r in flags)
            info.update(wo=wo, block=block.label, caught=bool(flags), located=located,
                        flags=[(r.system, r.position, r.status, r.expected, r.found, round(r.confidence, 2)) for r in flags])
            log.append(info)
            n += 1
        print(wo, "clean blocks", len(blocks), "mutations", n)
    muts = [x for x in log if "kind" in x]
    by_kind = {}
    for k in kinds:
        m = [x for x in muts if x["kind"] == k]
        if m:
            by_kind[k] = {"n": len(m), "caught": sum(x["caught"] for x in m) / len(m),
                          "located": sum(x["located"] for x in m) / len(m)}
    caught = sum(x["caught"] for x in muts)
    summary = {
        "mutations": len(muts),
        "catch_rate": caught / len(muts) if muts else 0,
        "missed": len(muts) - caught,
        "located_rate": sum(x["located"] for x in muts) / len(muts) if muts else 0,
        "clean_blocks": clean_blocks,
        "clean_icon_positions": clean_icons,
        "check_visually_rate": clean_notes / clean_icons if clean_icons else 0,
        "false_alarm_rate": clean_flagged / clean_blocks if clean_blocks else 0,
        "precision": caught / (caught + clean_flagged) if caught + clean_flagged else 0,
        "by_kind": by_kind,
    }
    rec, prec = summary["catch_rate"], summary["precision"]
    summary["f1"] = 2 * rec * prec / (rec + prec) if rec + prec else 0
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "log": log}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-pair", type=int, default=8)
    main(ap.parse_args().per_pair)
