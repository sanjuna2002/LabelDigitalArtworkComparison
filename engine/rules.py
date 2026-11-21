"""Which work order fields must appear on the label, and how they are printed.

Exact matching is applied to the *rendered* value. Some fields are printed
with a prefix (the WO says `RN#: 54867`, the label says `RN54867` or
`RN# 54867`), so each field lists the accepted renderings. `{v}` is the
cleaned work order value. The first variant is shown as "expected" when
nothing matches.

Edit this file to add customers/fields; no other code needs to change.
"""

# Work order key (as printed, without the colon) -> (field id, display label, variants)
SIMPLE_FIELDS: list[tuple[str, str, str, list[str]]] = [
    ("Silhouette", "silhouette", "Silhouette", ["{v}"]),
    ("Country Of Origin", "coo", "Country of Origin", ["{v}"]),
    ("RN#", "rn", "RN Number", ["RN{v}", "RN# {v}", "RN#{v}", "RN {v}", "RN #{v}"]),
    ("CA#", "ca", "CA Number", ["CA{v}", "CA# {v}", "CA#{v}", "CA {v}", "CA #{v}"]),
    ("Factory ID", "factory_id", "Factory ID", ["ID{v}", "ID# {v}", "ID#{v}", "ID {v}", "ID #{v}"]),
    ("VSD#", "vsd", "VSD Style", ["{v}"]),
    ("VSS#", "vss", "VSS Style", ["{v}"]),
    ("Date of MFR#", "date_code", "Date of Manufacture", ["{v}"]),
    ("ITL Factory Code", "factory_code", "Factory Code", ["{v}"]),
    ("Additional Instructions", "additional", "Additional Instructions", ["{v}"]),
]

SIZE_FIELD = ("size", "Size", ["{v}"])
FIBRE_COMPONENT_FIELD = ("fibre_component", "Garment Component")
FIBRE_FIELD = ("fibre", "Fibre Content")
CARE_PHRASE_FIELD = ("care_phrase", "Care Phrase")
BRAND_FIELD = ("brand", "Brand")

# Work order keys that hold a size table / fibre list.
SIZE_TABLE_KEY = "Size/Age Breakdown"
FIBRE_KEY = "Garment Components & Fibre Contents"

# Lines in the fibre block that are WO bookkeeping, not label text.
FIBRE_SKIP_PATTERNS = [r"^100% \(Total\)$"]
# Combined component headings end with ":" in the WO table ("body/gusset/...:"),
# but the label prints them without it.
STRIP_COMPONENT_COLON = True

# Text on the artwork (outside label regions) that gives the work order number.
ARTWORK_WO_PATTERNS = [
    r"WORK ORDER\s*:\s*[“\"']?\s*((?:SW)?\d{7,8}[A-Z])",
    r"\b(SW\d{8}[A-Z])\b",
]

# OCR cannot measure spacing reliably: labels use tight fonts where "57% cotton"
# and "57%cotton" look almost the same, and OCR often drops or adds such spaces.
# True:  text read by OCR that differs from the work order ONLY in spaces is
#        MATCHED with a note asking for a visual check of the spacing.
# False: it is reported WRONG like any other difference (strictest).
# Text from the PDF text layer is always compared with exact spacing.
OCR_IGNORE_SPACING = True

# Fonts used to draw care symbols. Care symbols are out of scope for the
# textual check, so spans in these fonts are ignored (not reported as
# ADDITIONAL text).
CARE_SYMBOL_FONTS = ["VSASTM", "VSISO", "VSCHINESE"]

# Text that looks like a size (used to spot labels for sizes that are not in
# the work order).
SIZE_LIKE_PATTERNS = [r"\b\d{3}/\d{2,3}[A-Z]\b", r"\b[A-D]{1,2}\d{2}\s*\(\S"]
