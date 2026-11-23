"""Run one verification: work order PDF + artwork PDF -> match rows.

Pure Python. The Django task (verification.tasks) calls run_verification()
and stores the outcome; tests call it directly on the sample files.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from . import imaging
from .cleaning import clean_ocr_text, normalize_line
from .matcher import build_instances, match_all, summarize
from .fields import FieldConfig
from .ocr_client import OcrError, OcrSpaceClient
from .pdf_text import read_artwork
from .types import ArtworkData, LabelInstance, MatchRow, Panel, TextLine, WorkOrderData
from .wo_parser import parse_work_order

logger = logging.getLogger(__name__)

@dataclass
class OutputDirs:
    previews: Path
    crops: Path
    ocr: Path

    def make(self):
        for p in (self.previews, self.crops, self.ocr):
            p.mkdir(parents=True, exist_ok=True)


@dataclass
class OcrCallRecord:
    panel: str
    region_index: int
    image_path: str
    response_path: str | None
    elapsed_ms: int | None
    success: bool
    error: str = ""
    line_count: int = 0
    request: dict = field(default_factory=dict)


@dataclass
class VerificationOutcome:
    wo: WorkOrderData
    artwork: ArtworkData
    instances: list[LabelInstance]
    rows: list[MatchRow]
    summary: dict
    preview_path: str
    preview_size: tuple[int, int]
    ocr_calls: list[OcrCallRecord]
    warnings: list[str]
    label_type: str  # SINGLE | DOUBLE
    care: object = None          # engine.care.compare.CareResult, or None when skipped
    care_skipped: str = ""       # why the care symbol check did not run


class PairMismatchError(ValueError):
    """The artwork belongs to a different work order."""


def _wo_matches(artwork_wo: str, wo_number: str) -> bool:
    a = re.sub(r"^SW", "", artwork_wo or "")
    b = re.sub(r"^SW", "", wo_number or "")
    return bool(a) and a == b


def run_verification(wo_pdf, artwork_pdf, dirs: OutputDirs, ocr: OcrSpaceClient | None = None,
                     dpi: int = 400, enforce_pair: bool = True, progress=None,
                     config: FieldConfig | None = None, care_check: bool = True) -> VerificationOutcome:
    """Run one check. `progress(percent, message)` is called as each step starts (optional).

    `config` says which work order fields are compared with the label
    (engine.fields); without it the starting rules are used.
    """
    def report(pct, msg):
        if progress:
            progress(int(pct), msg)

    dirs.make()
    warnings: list[str] = []

    report(5, "Reading the artwork and finding the labels")
    artwork = read_artwork(artwork_pdf)
    report(12, "Reading the work order")
    wo = parse_work_order(wo_pdf, wo_number=_full_wo(artwork.wo_number), config=config)
    warnings += wo.warnings + artwork.warnings
    if wo.new_fields:
        names = ", ".join(f"“{n}”" for n in wo.new_fields)
        warnings.append(f"New work order field(s) not checked against the label: {names}. "
                        "An admin can choose whether to check them on the Label fields page.")
    report(18, f"Work order {wo.wo_number}: {len(wo.sizes) or 'no'} size(s), "
               f"{len(wo.requirements)} required line(s); {len(artwork.regions)} label(s) found on the artwork")

    # 1. pair check
    if artwork.wo_number:
        if not _wo_matches(artwork.wo_number, wo.wo_number):
            msg = f"Artwork is for work order {artwork.wo_number} but the work order is {wo.wo_number}."
            if enforce_pair:
                raise PairMismatchError(msg)
            warnings.append(msg)
    else:
        warnings.append("Work order number not found on the artwork (text may be outlined); pairing not checked.")

    with pymupdf.open(artwork_pdf) as doc:
        page = doc[0]

        # 2. preview of the whole artwork page
        preview_dpi = 110
        preview = imaging.render_page(page, preview_dpi)
        preview_path = imaging.save_png(preview, dirs.previews / "artwork_page1.png")

        # 3. crops + OCR. Label text comes only from OCR (the PDF text layer
        #    is used for the header, side captions and finding labels only).
        ocr_calls: list[OcrCallRecord] = []
        total = max(len(artwork.regions), 1)
        for ri, region in enumerate(artwork.regions):
            base = 20 + 60 * ri / total
            report(base, f"Reading label {ri + 1} of {total}")
            crop, _ = imaging.render_clip(page, region.bbox, dpi=300, pad_mm=1.0)
            region.crop_path = imaging.save_png(crop, dirs.crops / f"region_{ri + 1:02d}.png")
            for panel in region.panels:
                panel.lines = []
                panel.source = "ocr"
            if ocr is None:
                region.text_source = "none"
                continue
            report(base, f"Reading label {ri + 1} of {total} with OCR")
            records = _ocr_region(page, region, ri, dirs, ocr, dpi)
            ocr_calls.extend(records)
            region.text_source = "ocr" if any(r.success for r in records) else "none"

        if ocr is None and artwork.regions:
            warnings.append(
                f"{len(artwork.regions)} label(s) need OCR, but no OCR.space API key is configured. "
                "Label text is read only by OCR, so it could not be read and no score is given."
            )
        failed = [c for c in ocr_calls if not c.success]
        if failed:
            warnings.append(f"{len(failed)} OCR call(s) failed: {failed[0].error}")

    # 4. instances + matching
    report(82, "Grouping labels by size")
    instances = build_instances(artwork.regions, wo)
    rows = match_all(instances, wo,
                     progress=lambda i, n, key: report(84 + 6 * i / max(n, 1), f"Comparing text: label {i + 1} of {n} ({key})"))
    summary = summarize(rows)

    # 5. care symbols: work order icons vs label icons (engine.care)
    report(91, "Checking care symbols")
    care, care_skipped = None, ""
    if care_check:
        try:
            from .care.check import run_care_check
            care = run_care_check(wo_pdf, artwork_pdf, dirs.crops / "care")
            warnings += care.warnings
        except Exception as exc:  # the text check still stands without it
            logger.exception("Care symbol check failed")
            care_skipped = f"Care symbols were not checked: {exc}"
            warnings.append(care_skipped)
    else:
        care_skipped = "Care symbol check switched off."

    double = any(len(r.panels) > 1 for r in artwork.regions) or (
        not wo.sizes and len(artwork.regions) > 1)
    return VerificationOutcome(
        wo=wo, artwork=artwork, instances=instances, rows=rows, summary=summary,
        preview_path=preview_path, preview_size=(preview.shape[1], preview.shape[0]),
        ocr_calls=ocr_calls, warnings=warnings, label_type="DOUBLE" if double else "SINGLE",
        care=care, care_skipped=care_skipped,
    )


def _full_wo(number: str | None) -> str | None:
    if not number:
        return None
    return number if number.startswith("SW") else f"SW{number}"


def _looks_like_symbols(text: str) -> bool:
    """OCR output of a row of care symbols: few real letters, mostly punctuation."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return True
    real = sum(1 for c in chars if c.isalnum())
    if real < 2 or real / len(chars) < 0.5:
        return True
    # rows of care symbols read as fragments: "30 A O", "30C A | A | O", "30°C"
    tokens = [t for t in re.split(r"[\s|]+", text) if t]
    return bool(tokens) and all(SYMBOL_TOKEN.fullmatch(t) for t in tokens)


SYMBOL_TOKEN = re.compile(r"(?i)[AOXPFWI]|(30|40|50|60|70|95)(°?C)?|°C|\.{1,3}|•+")


def _ocr_units(region) -> list[list]:
    """Which panels are read together in one OCR call.

    Normal labels: the whole label in one call (fewest calls). Long strip
    labels (much wider or taller than deep, with several sides): OCR reads a
    whole strip poorly, so each side is its own call and neighbouring folds
    share one call.
    """
    w, h = region.bbox[2] - region.bbox[0], region.bbox[3] - region.bbox[1]
    long_strip = max(w, h) / max(min(w, h), 1) > 4
    sides = [p for p in region.panels if p.name != "Fold"]
    if not long_strip or len(sides) < 2:
        return [list(region.panels)]
    units, folds = [], []
    for p in region.panels:  # panels are in position order
        if p.name == "Fold":
            folds.append(p)
            continue
        if folds:
            units.append(folds)
            folds = []
        units.append([p])
    if folds:
        units.append(folds)
    return units


def _union(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _ocr_region(page, region, ri: int, dirs: OutputDirs, ocr: OcrSpaceClient, dpi: int) -> list[OcrCallRecord]:
    """OCR a label region (one call, or one per side for long strips) and give each line to its side."""
    per_panel: dict[int, list[TextLine]] = {id(p): [] for p in region.panels}
    positioned: dict[int, bool] = {id(p): True for p in region.panels}
    records = []
    for ui, unit in enumerate(_ocr_units(region)):
        bbox = region.bbox if len(unit) == len(region.panels) else _union([p.bbox for p in unit])
        suffix = "" if len(unit) == len(region.panels) else f"_part{ui + 1}"
        records.append(_ocr_unit(page, bbox, unit, ri, suffix, dirs, ocr, dpi, per_panel, positioned))

    added = 0
    for panel in region.panels:
        panel.lines = per_panel[id(panel)]
        panel.source = "ocr"
        added += len(panel.lines)
    if records:
        records[-1].line_count = added
    return records


def _ocr_unit(page, bbox, panels, ri, suffix, dirs, ocr, dpi, per_panel, positioned) -> OcrCallRecord:
    crop, clip = imaging.render_clip(page, bbox, dpi=dpi, pad_mm=0.5)
    pre, scale, pad = imaging.preprocess_for_ocr(crop)
    pre_path = imaging.save_png(pre, dirs.crops / f"region_{ri + 1:02d}{suffix}_ocr_input.png")
    data, enc_scale = imaging.encode_for_upload(pre)
    record = OcrCallRecord(panel=", ".join(dict.fromkeys(p.name for p in panels)), region_index=ri,
                           image_path=pre_path, response_path=None, elapsed_ms=None, success=False)
    try:
        result = ocr.recognize(data, filename=Path(pre_path).name)
    except OcrError as exc:
        record.error = str(exc)
        return record

    resp_path = dirs.ocr / f"region_{ri + 1:02d}{suffix}.json"
    resp_path.write_text(json.dumps(result.raw, ensure_ascii=False, indent=2), encoding="utf-8")
    record.response_path = str(resp_path)
    record.elapsed_ms = result.elapsed_ms
    record.request = {**result.request, "from_cache": result.from_cache}
    record.success = True

    pts_per_px = 72 / dpi

    def to_page(x, y):
        cx = (x / enc_scale - pad) / scale
        cy = (y / enc_scale - pad) / scale
        return clip[0] + cx * pts_per_px, clip[1] + cy * pts_per_px

    # rotated text, or text returned without positions: place lines at side level
    unplaced = result.orientation not in ("0", "0.0", "") or not result.has_positions
    biggest = max(panels, key=lambda p: (p.bbox[2] - p.bbox[0]) * (p.bbox[3] - p.bbox[1]))
    for ln in result.lines:
        text = clean_ocr_text(ln.text)
        if not text or _looks_like_symbols(text):
            continue  # care symbols read as stray characters/words are not label text
        if unplaced:
            line_bbox, target = biggest.bbox, biggest
            positioned[id(biggest)] = False
        else:
            x0, y0, x1, y1 = ln.bbox
            px0, py0 = to_page(x0, y0)
            px1, py1 = to_page(x1, y1)
            line_bbox = (px0, py0, px1, py1)
            cx, cy = (px0 + px1) / 2, (py0 + py1) / 2
            target = next((p for p in panels
                           if p.bbox[0] - 1 <= cx <= p.bbox[2] + 1 and p.bbox[1] - 1 <= cy <= p.bbox[3] + 1), biggest)
        per_panel[id(target)].append(TextLine(text=text, raw=ln.text, bbox=line_bbox, source="ocr"))
    record.line_count = sum(1 for _ in result.lines)
    return record
