"""Locate the sample work order / artwork pairs shipped in the project folder,
and a "perfect OCR" stand-in for tests."""

from contextlib import contextmanager
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent


def pair(wo_number: str) -> tuple[Path, Path]:
    for side in ("Single Side", "Double Side"):
        arts = sorted((ROOT / side / "Artwork").glob(f"{wo_number}*.pdf"))
        wos = [p for d in (ROOT / side).glob("Work Order*") for p in sorted(d.glob(f"{wo_number}*.pdf"))]
        if arts and wos:
            return wos[0], arts[0]
    raise FileNotFoundError(wo_number)


def available() -> bool:
    return (ROOT / "Single Side").is_dir() and (ROOT / "Double Side").is_dir()


class PerfectOcrClient:
    """Placeholder OCR client; the reading itself is done by _text_layer_unit."""


def _text_layer_unit(page, bbox, panels, ri, suffix, dirs, ocr, dpi, per_panel, positioned):
    """Stands in for one OCR call that reads the label without mistakes.

    Label text is only ever read by OCR. To test matching on artworks that
    have a PDF text layer, this "reads" each side by taking that text layer,
    marked as OCR text, so the rest of the pipeline runs unchanged.
    """
    from engine.pdf_text import _inside, _is_annotation_line, _text_lines
    from engine.pipeline import OcrCallRecord
    from engine.types import TextLine

    count = 0
    for line in _text_lines(page):
        if _is_annotation_line(line):
            continue
        for p in panels:
            if _inside(line.bbox, p.bbox):
                per_panel[id(p)].append(TextLine(text=line.text, raw=line.raw, bbox=line.bbox, source="ocr"))
                count += 1
                break
    return OcrCallRecord(panel=", ".join(dict.fromkeys(p.name for p in panels)), region_index=ri,
                         image_path="", response_path=None, elapsed_ms=0, success=True, line_count=count)


@contextmanager
def perfect_ocr(patch_service: bool = False):
    """Make every OCR call return the label's PDF text layer exactly.

    Yields the client to pass as `ocr=`. With `patch_service`, the web app's
    verification.services.ocr_client() returns it too.
    """
    client = PerfectOcrClient()
    with mock.patch("engine.pipeline._ocr_unit", _text_layer_unit):
        if patch_service:
            with mock.patch("verification.services.ocr_client", return_value=client):
                yield client
        else:
            yield client
