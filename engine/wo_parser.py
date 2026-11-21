"""Parse ITL LabelVantage work order PDFs.

The work order is a printed web form: bold field names in a left column,
values to the right on the same row (or on following rows for multi-line
values). The parser is layout based (positions + bold flag), so it works for
both the normal print and the large "job card" print.

One PDF may contain several work orders; each starts with "Works Order No:".
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import pymupdf

from . import fields as fieldrules
from . import rules
from .cleaning import join_layout_lines, normalize_line
from .fields import FieldConfig
from .types import Requirement, SizeLine, WorkOrderData

FOOTER_PATTERNS = [
    re.compile(r"^International Trimmings & Labels Plc - Order Form"),
    re.compile(r"^https?://"),
    re.compile(r"^\d+ of \d+$"),
    re.compile(r"^\d{2}/\d{2}/\d{4}, \d{2}:\d{2}$"),
]
WO_NUMBER_RE = re.compile(r"\bSW\d{8}[A-Z]\b")


@dataclass
class _Line:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    bold: bool
    size: float

    @property
    def key(self):
        return (self.page, round(self.y0 / 2), self.x0)


def _read_lines(doc: pymupdf.Document) -> list[_Line]:
    out = []
    for pno, page in enumerate(doc):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = normalize_line("".join(s["text"] for s in line["spans"]))
                if not text or any(p.search(text) for p in FOOTER_PATTERNS):
                    continue
                first = spans[0]
                bold = bool(first["flags"] & 16) or "bold" in first["font"].lower()
                x0, y0, x1, y1 = line["bbox"]
                out.append(_Line(pno, x0, y0, x1, y1, text, bold, first["size"]))
    out.sort(key=lambda l: l.key)
    return out


def _key_column(lines: list[_Line]) -> float | None:
    """x position of the field-name column, taken from the "Product Details:" header."""
    anchor = next((l for l in lines if l.bold and l.text.startswith("Product Details")), None)
    if anchor:
        return anchor.x0
    xs = Counter(round(l.x0) for l in lines if l.bold and l.text.endswith(":"))
    return float(xs.most_common(1)[0][0]) if xs else None


def _group_fields(lines: list[_Line]) -> list[tuple[str, list[_Line]]]:
    """Return [(field name, value lines)] in document order."""
    col = _key_column(lines)

    def is_key(line):
        return line.bold and col is not None and abs(line.x0 - col) < 4

    # Pass 1: field names (merging names that wrap onto a second line).
    keys: list[tuple[str, _Line]] = []  # (name, first line of the name)
    key_lines = [l for l in lines if is_key(l)]
    pending: tuple[str, _Line] | None = None
    for i, line in enumerate(key_lines):
        text = f"{pending[0]} {line.text}" if pending else line.text
        first = pending[1] if pending else line
        pending = None
        if not text.endswith(":"):
            # Without a colon the name either wraps onto the next line (next
            # name line is tightly below) or simply has no colon ("Country Of Origin").
            nxt = key_lines[i + 1] if i + 1 < len(key_lines) else None
            if nxt and nxt.page == line.page and 0 < nxt.y0 - line.y0 < 1.4 * line.size:
                pending = (text, first)
                continue
        keys.append((text.rstrip(":").strip(), first))
        if text.startswith("Technical Specifications"):
            break

    # Pass 2: each value line belongs to the last field name at or above its row.
    fields: list[tuple[str, list[_Line]]] = [(name, []) for name, _ in keys]
    starts = [(first.page, first.y0) for _, first in keys]
    key_set = {id(l) for l in key_lines}
    for line in lines:
        if id(line) in key_set:
            continue
        pos = (line.page, line.y0 + 0.6 * line.size)
        idx = None
        for k, start in enumerate(starts):
            if start <= pos:
                idx = k
            else:
                break
        if idx is not None and not fields[idx][0].startswith("Technical Specifications"):
            fields[idx][1].append(line)

    # Care sub-headers can sit above their field name (vertically centred
    # cell); move them from the previous field into the care field.
    for i, (key, vals) in enumerate(fields):
        if _is_care_key(key):
            continue
        moved = [v for v in vals if v.bold and CARE_SUBHEADER_RE.match(v.text)]
        if moved:
            target = next((f for f in fields[i + 1:] if _is_care_key(f[0])), None)
            if target:
                fields[i] = (key, [v for v in vals if v not in moved])
                target[1][:0] = moved
    return fields


CARE_SUBHEADER_RE = re.compile(r"^Care (Instruction|Phrases)")
CARE_CODE_RE = re.compile(r"^[A-Z]{2,5}\d{2,5}$")


def _is_care_key(key: str) -> bool:
    k = key.lower()
    return k.startswith("care") and "instruction" in k


def _fibre_key(keys) -> str | None:
    """Prefer the "(As Printed)" fibre block when the WO has both."""
    fibre = [k for k in keys if k.startswith(rules.FIBRE_KEY)]
    printed = [k for k in fibre if "as printed" in k.lower()]
    usable = printed or [k for k in fibre if "qc only" not in k.lower()]
    return usable[0] if usable else None


def _rows(lines: list[_Line], tol: float = 2.5) -> list[list[_Line]]:
    rows: list[list[_Line]] = []
    for line in sorted(lines, key=lambda l: (l.page, l.y0, l.x0)):
        if rows and rows[-1][0].page == line.page and abs(rows[-1][0].y0 - line.y0) <= tol:
            rows[-1].append(line)
        else:
            rows.append([line])
    return [sorted(r, key=lambda l: l.x0) for r in rows]


def _parse_sizes(value_lines: list[_Line]) -> list[SizeLine]:
    sizes = []
    headers: list[_Line] = []
    for row in _rows(value_lines):
        if row[0].bold:  # table header: Category | Pant Length | Line No | Order Quantity
            headers = row
            continue
        size = row[0].text
        qty = None
        extras = {}
        for cell in row[1:]:
            header = min(headers, key=lambda h: abs(h.x0 - cell.x0)).text if headers else ""
            digits = cell.text.replace(",", "")
            if digits.isdigit() and (not header or "quantity" in header.lower() or header == "Line No"):
                if "quantity" in header.lower() or not header:
                    qty = int(digits)
                continue
            extras[header or "Extra"] = cell.text
        sizes.append(SizeLine(size=size, quantity=qty, extras=extras))
    return sizes


def _parse_fibre(value_lines: list[_Line]) -> list[tuple[str, str]]:
    """Return [(kind, text)] where kind is 'component' or 'fibre'."""
    out = []
    skip = [re.compile(p) for p in rules.FIBRE_SKIP_PATTERNS]
    for line in value_lines:
        text = line.text
        if any(p.search(text) for p in skip):
            continue
        if re.match(r"^\d+(\.\d+)?%", text):
            out.append(("fibre", text))
        else:
            # "body/gusset/.../面料/内裆:" - the colon is WO table formatting, not label text
            out.append(("component", text.rstrip(":").rstrip() if rules.STRIP_COMPONENT_COLON else text))
    return out


def _parse_care(value_lines: list[_Line]) -> tuple[list[str], list[str]]:
    """Return (care codes, care phrases)."""
    codes, phrases = [], []
    current: list[str] | None = None
    for row in _rows(value_lines):
        text = " ".join(l.text for l in row)
        m = re.match(r"^Care Instruction Set[^:]*:\s*(.*)$", text)
        if m:
            if current:
                phrases.append(join_layout_lines(current))
            current = None
            if m.group(1).strip():
                codes.append(m.group(1).strip())
            continue
        m = re.match(r"^Care Phrases[^:]*:\s*(.*)$", text)
        if m:
            if current:
                phrases.append(join_layout_lines(current))
            rest = m.group(1).strip()
            if CARE_CODE_RE.match(rest):
                if rest not in codes:
                    codes.append(rest)
                rest = ""
            current = [rest] if rest else []
            continue
        if current is not None:
            current.append(text)
    if current:
        phrases.append(join_layout_lines(current))
    return codes, [p for p in phrases if p]


def _brand(lines: list[_Line]) -> str:
    anchor = next((l for l in lines if l.text.startswith("PO to ITL")), None)
    if not anchor:
        return ""
    above = [l for l in lines if l.page == anchor.page and l.bold and l.y1 <= anchor.y0 + 1
             and anchor.y0 - l.y1 < 6 * anchor.size]
    if not above:
        return ""
    best = max(above, key=lambda l: (l.size, l.y0))
    return best.text if not best.text.upper().startswith("WORKS ORDER") else ""


def _variants(templates: list[str], value: str) -> list[str]:
    return [t.format(v=value) for t in templates]


def _build(wo_number: str, lines: list[_Line], pages: list[int], config: FieldConfig | None = None) -> WorkOrderData:
    cfg = config or fieldrules.default_config()
    grouped = _group_fields(lines)
    fields: dict[str, str] = {}
    by_key: dict[str, list[_Line]] = {}
    for key, vals in grouped:
        by_key.setdefault(key, []).extend(vals)
        if key not in fields:
            block = key == rules.SIZE_TABLE_KEY or key.startswith(rules.FIBRE_KEY) or _is_care_key(key)
            fields[key] = "" if block else join_layout_lines([v.text for v in vals])

    reqs: list[Requirement] = []
    order = 0

    def add(field_id, label, raw, variants, size_key=None):
        nonlocal order
        order += 1
        reqs.append(Requirement(field=field_id, label=label, raw=raw, expected=variants[0],
                                variants=variants, size_key=size_key, order=order))

    sizes = _parse_sizes(by_key.get(rules.SIZE_TABLE_KEY, []))

    fkey = _fibre_key(by_key)
    fibre_lines = _parse_fibre(by_key.get(fkey, [])) if fkey else []
    care_lines = [v for k, vals in by_key.items() if _is_care_key(k) for v in vals]
    care_codes, care_phrases = _parse_care(care_lines)
    if care_codes:
        fields["Care Code"] = ", ".join(care_codes)

    allowed: list[Requirement] = []

    def use(mode, field_id, label, raw, variants, size_key=None):
        """Add a requirement or allowed text according to the field's mode."""
        if mode == fieldrules.REQUIRED:
            add(field_id, label, raw, variants, size_key)
        elif mode == fieldrules.ALLOWED:
            allowed.append(Requirement(field=field_id, label=label, raw=raw, expected=variants[0],
                                       variants=variants, size_key=size_key))

    # Simple fields, in the order of the rules (so result rows keep a stable order).
    values = {fieldrules.norm_key(k): (k, v) for k, v in fields.items() if not fieldrules.is_block_key(k)}
    for spec in cfg.fields:
        key, value = values.get(fieldrules.norm_key(spec.wo_key), (None, ""))
        if value:
            use(spec.mode, spec.field_id, spec.label, value, fieldrules.render_variants(spec.formats, value))

    unchecked: dict[str, str] = {}
    new_fields: list[str] = []
    for key, value in values.values():
        spec = cfg.lookup(key)
        if not value or (spec and spec.mode in (fieldrules.REQUIRED, fieldrules.ALLOWED)):
            continue
        unchecked[key] = value
        if spec is None or spec.mode == fieldrules.NEW:
            new_fields.append(key)

    fibre_mode = cfg.block_mode(fieldrules.BLOCK_FIBRE)
    for kind, text in fibre_lines:
        fid, label = rules.FIBRE_COMPONENT_FIELD if kind == "component" else rules.FIBRE_FIELD
        use(fibre_mode, fid, label, text, [text])

    care_mode = cfg.block_mode(fieldrules.BLOCK_CARE)
    for phrase in care_phrases:
        use(care_mode, rules.CARE_PHRASE_FIELD[0], rules.CARE_PHRASE_FIELD[1], phrase, [phrase])

    size_mode = cfg.block_mode(fieldrules.BLOCK_SIZE)
    sid, slabel, stemplates = rules.SIZE_FIELD
    for s in sizes:
        use(size_mode, sid, slabel, s.size, _variants(stemplates, s.size), size_key=s.size)
        for header, text in s.extras.items():
            fid = re.sub(r"[^a-z0-9]+", "_", header.lower()).strip("_") or "size_extra"
            use(size_mode, fid, header, text, [text], size_key=s.size)

    brand = _brand(lines)
    if brand:
        fields["Brand"] = brand
        use(cfg.block_mode(fieldrules.BLOCK_BRAND), rules.BRAND_FIELD[0], rules.BRAND_FIELD[1], brand,
            list(dict.fromkeys([brand, brand.upper()])))
    warnings = []
    if not reqs:
        warnings.append("No label requirements found in this work order.")
    return WorkOrderData(wo_number=wo_number, fields=fields, sizes=sizes, requirements=reqs,
                         allowed=allowed, pages=pages, warnings=warnings, unchecked=unchecked,
                         new_fields=new_fields)


def parse_work_orders(path, config: FieldConfig | None = None) -> list[WorkOrderData]:
    """Parse every work order contained in the PDF."""
    with pymupdf.open(path) as doc:
        lines = _read_lines(doc)

    # Split into work orders at each "Works Order No:" field.
    starts = []
    for i, line in enumerate(lines):
        if line.text.startswith("Works Order No"):
            near = [l for l in lines[max(0, i - 6):i + 6]
                    if l.page == line.page and abs(l.y0 - line.y0) < 3 * line.size]
            near.sort(key=lambda l: abs(l.y0 - line.y0))
            num = next((m.group(0) for l in near if (m := WO_NUMBER_RE.search(l.text))), None)
            if num:
                starts.append((line.page, num))
    if not starts:
        num = next((m.group(0) for l in lines if (m := WO_NUMBER_RE.search(l.text))), "UNKNOWN")
        starts = [(0, num)]

    result = []
    for idx, (page, num) in enumerate(starts):
        end_page = starts[idx + 1][0] if idx + 1 < len(starts) else 10**6
        seg = [l for l in lines if page <= l.page < end_page]
        result.append(_build(num, seg, sorted({l.page for l in seg}), config))
    return result


def parse_work_order(path, wo_number: str | None = None, config: FieldConfig | None = None) -> WorkOrderData:
    """Parse the work order with `wo_number` (or the first one) from the PDF.

    `config` says which fields are compared with the label (engine.fields);
    without it the starting rules are used.
    """
    orders = parse_work_orders(path, config)
    if wo_number:
        for wo in orders:
            if wo.wo_number == wo_number:
                if len(orders) > 1:
                    wo.warnings.append(
                        f"PDF contains {len(orders)} work orders "
                        f"({', '.join(o.wo_number for o in orders)}); using {wo_number}."
                    )
                return wo
    wo = orders[0]
    if wo_number and wo.wo_number != wo_number:
        wo.warnings.append(f"Work order {wo_number} not found in PDF; using {wo.wo_number}.")
    return wo
