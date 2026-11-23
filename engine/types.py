"""Plain data structures passed between engine stages."""

from __future__ import annotations

from dataclasses import dataclass, field

BBox = tuple[float, float, float, float]  # x0, y0, x1, y1 in PDF points


@dataclass
class Requirement:
    """One piece of text the work order says must be on the label."""

    field: str            # machine key, e.g. "coo", "rn", "fibre"
    label: str            # human label, e.g. "Country of Origin"
    raw: str              # value as printed in the work order
    expected: str         # cleaned value that must appear on the label
    variants: list[str] = field(default_factory=list)  # accepted renderings (first = canonical)
    size_key: str | None = None  # None = applies to every label instance
    order: int = 0


@dataclass
class SizeLine:
    size: str
    quantity: int | None = None
    extras: dict[str, str] = field(default_factory=dict)  # other size-table columns, e.g. Pant Length


@dataclass
class WorkOrderData:
    wo_number: str
    fields: dict[str, str]           # every key/value found in the work order
    sizes: list[SizeLine]
    requirements: list[Requirement]  # common requirements (size_key=None) + one size row per size
    allowed: list[Requirement]       # text allowed on the label but not required (brand)
    pages: list[int]                 # page numbers in the source PDF (0-based)
    warnings: list[str] = field(default_factory=list)
    # Fields with a value that are not compared with the label (IGNORED, NEW or
    # unknown): name -> value. Used to explain ADDITIONAL label text.
    unchecked: dict[str, str] = field(default_factory=dict)
    # Fields with a value that no admin has classified yet (no rule, or NEW).
    new_fields: list[str] = field(default_factory=list)

    @property
    def customer(self):
        return self.fields.get("Customer", "")

    @property
    def product_code(self):
        return self.fields.get("Product Code", "")

    @property
    def po_number(self):
        """The PO number. The layout reader sometimes puts a neighbouring word in a field
        ("VS PO Number: FALL", "Customer Order No: 5825823 Printed By: ..."), so only a value
        with digits counts, and only its first token."""
        import re
        for key in ("VS PO Number", "Customer Order No"):
            m = re.match(r"\s*([A-Z]*\d[\w/-]*)", self.fields.get(key, ""))
            if m:
                return m.group(1)
        return ""


@dataclass
class TextLine:
    """One line of text found on the artwork (from the text layer or OCR)."""

    text: str          # cleaned line text
    raw: str           # text exactly as extracted
    bbox: BBox         # page coordinates (points)
    source: str        # "text_layer" | "ocr"
    confidence: float | None = None


@dataclass
class Panel:
    """One printable side (or the whole face) of a label."""

    name: str                 # "Side 1", "Front", ...
    number: int               # sort order for joining text across sides
    bbox: BBox
    lines: list[TextLine] = field(default_factory=list)
    source: str = "ocr"
    crop_path: str | None = None


@dataclass
class LabelRegion:
    bbox: BBox
    page: int
    panels: list[Panel]
    size_key: str | None = None  # size printed in this region, None = shared region
    crop_path: str | None = None
    outlined_rows: int = 0       # rows of vector glyphs not covered by the text layer
    text_source: str = "none"    # ocr | none (label text is read only by OCR)


@dataclass
class LabelInstance:
    """Everything that ends up on one physical label (one per size)."""

    key: str                 # size string, or "ALL" when the order has no sizes
    regions: list[LabelRegion]

    def panels(self) -> list[Panel]:
        ps = [p for r in self.regions for p in r.panels]
        return sorted(ps, key=lambda p: (p.number, p.bbox[1], p.bbox[0]))


@dataclass
class ArtworkData:
    wo_number: str | None
    header: dict[str, str]
    page_size: tuple[float, float]
    regions: list[LabelRegion]
    preview_path: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class MatchRow:
    status: str                    # MATCHED | WRONG | MISSING | ADDITIONAL
    field: str
    label: str
    expected: str                  # "" for ADDITIONAL
    found: str                     # "" for MISSING
    instance_key: str
    panel: str = ""
    bbox: BBox | None = None       # where it was found (page coords)
    similarity: float | None = None
    source: str = ""               # text_layer | ocr
    note: str = ""
    order: int = 0
