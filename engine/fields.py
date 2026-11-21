"""Which work order fields are compared with the label.

Every field in the work order is read. A FieldConfig says what happens to
each one:

  REQUIRED  must appear on the label (MATCHED / WRONG / MISSING)
  ALLOWED   may appear on the label; matched if present, never scored
  IGNORED   not compared with the label
  NEW       seen in a work order but not yet classified by an admin;
            treated like IGNORED and reported so an admin can decide

The web app keeps the rules in the database (workorders.FieldRule, edited on
the "Label fields" admin page) and passes them in. Without a config the
starting rules below are used (tests, command line runs).

Besides simple "name: value" fields there are four blocks with their own
parsing: fibre content, care phrases, the size table and the brand heading.
Each block has a mode too (REQUIRED / ALLOWED / IGNORED).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from . import rules

REQUIRED, ALLOWED, IGNORED, NEW = "REQUIRED", "ALLOWED", "IGNORED", "NEW"
MODES = (REQUIRED, ALLOWED, IGNORED, NEW)

BLOCK_FIBRE, BLOCK_CARE, BLOCK_SIZE, BLOCK_BRAND = "fibre", "care", "size", "brand"
BLOCKS = (BLOCK_FIBRE, BLOCK_CARE, BLOCK_SIZE, BLOCK_BRAND)

# Block id -> (work order field name, display name, starting mode)
BLOCK_DEFAULTS: dict[str, tuple[str, str, str]] = {
    BLOCK_FIBRE: (rules.FIBRE_KEY, "Fibre content and garment components", REQUIRED),
    BLOCK_CARE: ("Care Instructions", "Care phrases", REQUIRED),
    BLOCK_SIZE: (rules.SIZE_TABLE_KEY, "Size (and text columns of the size table)", REQUIRED),
    BLOCK_BRAND: ("Brand", "Brand (work order heading)", ALLOWED),
}

# Field names found in the sample work orders that are order bookkeeping, not
# label text. They start as IGNORED so they are not reported as new. Some are
# table headings the layout reader picks up as fields (COLLECTION, REF, ...).
DEFAULT_IGNORED_KEYS = [
    "Works Order No", "Order Header Details", "Customer", "Customer Order No", "VS PO Number", "PO#",
    "PO to ITL", "PO Received Date", "Order Date", "Branch", "Contact", "To", "Customer Delivery Name",
    "Deliver To", "Delivery Account No", "Delivery Date (ex factory)", "Delivery Method",
    "Order Delivery Details", "Comments / Special Requirements / Delivery Instructions",
    "Product Details", "Product Code", "Product Description", "Product Type", "Product Image",
    "Product Image1", "Product Image2", "Item Code", "Line Item", "Quantity", "SO Number", "Season",
    "VS Stores", "Reg. No", "Size ID", "Care Code", "Technical Specifications", "Fabric Name",
    "Fold Type", "Ground Shade", "ITL Test Report", "Length", "Width", "Number of Size Changes",
    "Colour", "Colours Front 1", "Colours Front 2", "End of Works Order", "1st Entry",
    "COLLECTION", "COMBO COLOR", "DELIVERY DATE", "REF",
]


def norm_key(key: str) -> str:
    """Field names compare without case and extra spaces: 'Country of Origin' == 'Country Of  Origin'."""
    return re.sub(r"\s+", " ", (key or "").replace(":", " ")).strip().casefold()


def render_variants(formats: list[str], value: str) -> list[str]:
    """Fill each format's {v} with the value. Plain replace, so braces in values are safe."""
    out = []
    for f in formats or ["{v}"]:
        v = f.replace("{v}", value)
        if v and v not in out:
            out.append(v)
    return out or [value]


def format_errors(formats: list[str]) -> list[str]:
    """Problems with a list of accepted formats (empty list = valid)."""
    errors = []
    if not formats:
        errors.append("Give at least one accepted format, e.g. {v}.")
    for f in formats:
        if f.count("{v}") != 1:
            errors.append(f"“{f}” must contain {{v}} exactly once (it stands for the work order value).")
    return errors


def is_block_key(key: str) -> bool:
    """Field names handled by a block parser, never by a simple field rule."""
    k = norm_key(key)
    return (k == norm_key(rules.SIZE_TABLE_KEY) or k.startswith(norm_key(rules.FIBRE_KEY))
            or (k.startswith("care") and "instruction" in k) or k == "brand")


@dataclass
class FieldSpec:
    wo_key: str            # field name as printed in the work order (without the colon)
    field_id: str          # machine key stored on result rows, e.g. "rn"
    label: str             # display name, e.g. "RN Number"
    mode: str = REQUIRED
    formats: list[str] = field(default_factory=lambda: ["{v}"])


@dataclass
class FieldConfig:
    fields: list[FieldSpec] = field(default_factory=list)
    blocks: dict[str, str] = field(default_factory=dict)  # block id -> mode

    def __post_init__(self):
        self._by_key = {norm_key(f.wo_key): f for f in self.fields}

    def lookup(self, key: str) -> FieldSpec | None:
        return self._by_key.get(norm_key(key))

    def block_mode(self, block: str) -> str:
        return self.blocks.get(block, BLOCK_DEFAULTS[block][2])

    def to_dict(self) -> dict:
        return {"fields": [asdict(f) for f in self.fields], "blocks": dict(self.blocks)}

    @classmethod
    def from_dict(cls, data: dict) -> "FieldConfig":
        return cls(fields=[FieldSpec(**f) for f in data.get("fields", [])], blocks=dict(data.get("blocks", {})))


def default_config() -> FieldConfig:
    """The starting rules: rules.SIMPLE_FIELDS are checked, known bookkeeping fields are ignored."""
    specs = [FieldSpec(wo_key, fid, label, REQUIRED, list(formats))
             for wo_key, fid, label, formats in rules.SIMPLE_FIELDS]
    specs += [FieldSpec(k, slug(k), k, IGNORED, ["{v}"]) for k in DEFAULT_IGNORED_KEYS]
    return FieldConfig(fields=specs, blocks={b: d[2] for b, d in BLOCK_DEFAULTS.items()})


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:50] or "field"
